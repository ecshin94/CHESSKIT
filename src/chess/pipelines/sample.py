"""Sample pipeline: load cache and run CHESS selection & reporting."""

from typing import List, Optional, Sequence
import os
import json
import time

# Reuse the multi-format reader from the build pipeline.
from .build import _json_dict_to_atoms, _read_frames

import numpy as np
import h5py

from ..config import parse_sample_moment, validate_gpu_config, validate_sample_config_keys
from ..core import (
    info,
    ensure_dir,
    abs_path,
    print_runtime_resources,
    format_elapsed_time,
)
from ..transforms import kaiser_pca
from ..metrics import (
    prepare_fisherrao_phi_np,
    prepare_hellinger_u_np,
    refine_hard_chess_fibers,
)
from ..selection import (
    chess_kcenter_fisherrao,
    chess_kcenter_hellinger,
    euclidean_fps,
)
from ..plotting import (
    plot_radius_history,
    plot_fiber_size_histogram,
    base_plot_scatter,
)
from ..chess_utils import fit_boe_codebook, build_frame_boe_hist

# this function implements much of the "sample" logic from earlier script,
# but it's kept concise for clarity and reuse in CLI/tests.

_FR_EPS = 1e-12

# Fisher--Rao, Hellinger, and KME sampling all use their corresponding FPS
# implementation. Fisher--Rao is the original CHESS k-centre path.
_SELECTOR_METRIC_POLICY = {
    ("fisherrao", "fps"),
    ("hellinger", "fps"),
    ("kme", "fps"),
}


def _size_matched_random_refinement(
    fiber_labels: Sequence[int],
    refinements: dict,
    hard_center_frame_ids: Sequence[int],
    *,
    seed: int,
) -> tuple[list[int], dict]:
    """Keep M0 centers and replace only the added M1 representatives at random."""
    labels = np.asarray(fiber_labels, dtype=np.int64).reshape(-1)
    hard_centers = np.asarray(hard_center_frame_ids, dtype=np.int64).reshape(-1)
    rng = np.random.default_rng(int(seed))
    selected: list[int] = []
    additional_counts_per_fiber = {}
    final_counts_per_fiber = {}
    selected_per_fiber = {}

    for fiber_id in sorted(int(value) for value in np.unique(labels) if int(value) >= 0):
        frame_ids = np.flatnonzero(labels == fiber_id).astype(np.int64, copy=False)
        if frame_ids.size == 0:
            continue
        if fiber_id >= hard_centers.size:
            raise RuntimeError(f"Fiber {fiber_id} has no corresponding M0 center")
        hard_center_id = int(hard_centers[fiber_id])
        if not np.any(frame_ids == hard_center_id):
            raise RuntimeError(f"M0 center {hard_center_id} is not in fiber {fiber_id}")

        refinement = refinements.get(fiber_id)
        if refinement is None:
            n_additional = 0
        else:
            moment_ids = np.asarray(refinement.medoid_frame_ids, dtype=np.int64).reshape(-1)
            n_additional = int(np.count_nonzero(moment_ids != hard_center_id))

        candidates = frame_ids[frame_ids != hard_center_id]
        if n_additional < 0 or n_additional > candidates.size:
            raise RuntimeError(
                f"Invalid random-refinement count {n_additional} for fiber {fiber_id} "
                f"with {candidates.size} non-center candidate(s)"
            )
        picked = rng.choice(candidates, size=n_additional, replace=False)
        random_additions = [int(value) for value in np.asarray(picked).reshape(-1)]
        fiber_selected = [hard_center_id, *random_additions]
        selected.extend(fiber_selected)
        additional_counts_per_fiber[str(fiber_id)] = n_additional
        final_counts_per_fiber[str(fiber_id)] = len(fiber_selected)
        selected_per_fiber[str(fiber_id)] = fiber_selected

    return selected, {
        "seed": int(seed),
        "sampling": "fixed_m0_center_plus_uniform_without_replacement_from_other_fiber_members",
        "n_selected": len(selected),
        "n_m0_centers": int(hard_centers.size),
        "n_random_additions": int(len(selected) - hard_centers.size),
        "additional_counts_per_fiber": additional_counts_per_fiber,
        "final_counts_per_fiber": final_counts_per_fiber,
        "selected_frames_per_fiber": selected_per_fiber,
    }


def _nearest_center_assignment(
    X: np.ndarray,
    center_frame_ids: List[int],
    metric: str,
    block_size: int,
    max_work_elements: int,
    fr_eps: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Assign each frame to the nearest selected center and return (label, distance)."""
    n_frames = int(X.shape[0])
    centers = np.asarray(center_frame_ids, dtype=np.int64)
    if centers.size == 0:
        return np.full((n_frames,), -1, dtype=np.int64), np.full((n_frames,), np.inf, dtype=np.float64)
    if np.any(centers < 0) or np.any(centers >= n_frames):
        raise ValueError("Center frame ids are out of range for assignment export")
    if np.unique(centers).size != centers.size:
        raise ValueError("Center frame ids must be unique for assignment export")
    if centers.size == n_frames and np.unique(centers).size == n_frames:
        labels = np.empty((n_frames,), dtype=np.int64)
        labels[centers] = np.arange(n_frames, dtype=np.int64)
        distances = np.zeros((n_frames,), dtype=np.float64)
        return labels, distances

    labels = np.empty((n_frames,), dtype=np.int64)
    distances = np.empty((n_frames,), dtype=np.float64)
    block_size = max(1, int(block_size))
    max_work_elements = max(1, int(max_work_elements))

    def _finalize_assignment() -> tuple[np.ndarray, np.ndarray]:
        # A selected center owns its own Voronoi fiber even when several
        # centers have identical representations.  Plain argmin tie-breaking
        # would otherwise assign every tied center to the first one and leave
        # later fibers empty, allowing moment refinement to drop hard centers.
        own_labels = np.arange(centers.size, dtype=np.int64)
        n_repairs = int(np.count_nonzero(labels[centers] != own_labels))
        if n_repairs:
            info(
                f"  - nearest-center tie handling: restored self-ownership for "
                f"{n_repairs:,} hard center(s)"
            )
        labels[centers] = own_labels
        distances[centers] = 0.0
        return labels, distances

    def _frame_chunks(dim_factor: int):
        frame_block = max(1, min(block_size, max_work_elements // max(1, dim_factor)))
        for lo_i in range(0, n_frames, frame_block):
            hi_i = min(lo_i + frame_block, n_frames)
            yield lo_i, hi_i

    def _center_chunks(n_rows: int, frame_rows: int, dim_factor: int):
        center_block = max(1, max_work_elements // max(1, frame_rows * dim_factor))
        for lo_i in range(0, n_rows, center_block):
            hi_i = min(lo_i + center_block, n_rows)
            yield lo_i, hi_i

    if metric == "kme":
        Xf = np.asarray(X, dtype=np.float64, order="C")
        C = Xf[centers]
        c_norm = np.sum(C * C, axis=1)
        for lo, hi in _frame_chunks(dim_factor=1):
            B = Xf[lo:hi]
            b_norm = np.sum(B * B, axis=1, keepdims=True)
            best_label = np.full((hi - lo,), -1, dtype=np.int64)
            best_dist_sq = np.full((hi - lo,), np.inf, dtype=np.float64)
            for clo, chi in _center_chunks(C.shape[0], hi - lo, dim_factor=1):
                dist_sq = b_norm - 2.0 * (B @ C[clo:chi].T) + c_norm[None, clo:chi]
                np.maximum(dist_sq, 0.0, out=dist_sq)
                local = np.argmin(dist_sq, axis=1)
                local_dist_sq = dist_sq[np.arange(hi - lo), local]
                update = local_dist_sq < best_dist_sq
                best_dist_sq[update] = local_dist_sq[update]
                best_label[update] = clo + local[update]
            labels[lo:hi] = best_label
            distances[lo:hi] = np.sqrt(best_dist_sq)
        return _finalize_assignment()

    if metric == "fisherrao":
        Phi = prepare_fisherrao_phi_np(X, fr_eps)
        C = Phi[centers]
        for lo, hi in _frame_chunks(dim_factor=1):
            best_label = np.full((hi - lo,), -1, dtype=np.int64)
            best_ang = np.full((hi - lo,), np.inf, dtype=np.float64)
            for clo, chi in _center_chunks(C.shape[0], hi - lo, dim_factor=1):
                cos = Phi[lo:hi] @ C[clo:chi].T
                np.clip(cos, 0.0, 1.0, out=cos)
                ang = np.arccos(cos)
                local = np.argmin(ang, axis=1)
                local_ang = ang[np.arange(hi - lo), local]
                update = local_ang < best_ang
                best_ang[update] = local_ang[update]
                best_label[update] = clo + local[update]
            labels[lo:hi] = best_label
            distances[lo:hi] = best_ang
        return _finalize_assignment()

    if metric == "hellinger":
        # Convert BoE histograms to U = sqrt(P) once and reuse for the whole
        # nearest-center pass.  Chord distance is the assignment metric here.
        U_all = prepare_hellinger_u_np(np.asarray(X, dtype=np.float64), fr_eps)
        C = U_all[centers]
        for lo, hi in _frame_chunks(dim_factor=1):
            B = U_all[lo:hi]
            best_label = np.full((hi - lo,), -1, dtype=np.int64)
            best_d = np.full((hi - lo,), np.inf, dtype=np.float64)
            for clo, chi in _center_chunks(C.shape[0], hi - lo, dim_factor=1):
                cos = B @ C[clo:chi].T
                np.clip(cos, -1.0, 1.0, out=cos)
                d = np.sqrt(np.clip(1.0 - cos, 0.0, 2.0))
                local = np.argmin(d, axis=1)
                local_d = d[np.arange(hi - lo), local]
                update = local_d < best_d
                best_d[update] = local_d[update]
                best_label[update] = clo + local[update]
            labels[lo:hi] = best_label
            distances[lo:hi] = best_d
        return _finalize_assignment()

    raise ValueError(f"Unsupported metric for assignment export: {metric!r}")


def _get_sample_cfg(cfg: dict) -> dict:
    sample_cfg = cfg.get("sample")
    if isinstance(sample_cfg, dict):
        return sample_cfg
    raise ValueError(
        "'sample' section is required in config for sample stage; the legacy 'chess' "
        "section is no longer supported. "
        "Generate a template with: python -m chesskit --preset chess-sample > config.yaml"
    )


def _run_selector(
    selector: str,
    X: np.ndarray,
    K_select: int,
    sample_cfg: dict,
    seed: int,
    radius_stop: float,
    fps_selector,
    fps_kwargs: dict,
):
    block_size = int(sample_cfg.get("block_size", 200000))
    if selector != "fps":
        raise ValueError(f"Unknown sample.selector={selector!r}. Supported: 'fps'.")
    selected_i, radius_hist_i = fps_selector(
        X,
        K_select,
        block_size=block_size,
        seed=seed,
        radius_stop=radius_stop,
        **fps_kwargs,
    )
    return selected_i, {"radius_history": radius_hist_i}


def _to_json_compatible(value):
    """Convert NumPy-heavy objects into JSON-serializable Python objects."""
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, dict):
        return {str(k): _to_json_compatible(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_to_json_compatible(v) for v in value]
    return value


def _build_result_json_payload(result: dict, save_dat_files: bool) -> dict:
    """Return a compact JSON payload that avoids duplicating saved artifacts."""
    payload = dict(result)
    if not save_dat_files:
        return payload

    # When DAT artifacts are written, keep the JSON as a pointer-heavy summary only.
    # The actual selected order and radius curve live in selected_indices.dat / kcenter_radius.dat.
    if payload.get("indices_path"):
        payload.pop("selected_frames", None)
        payload.pop("selected", None)

    if payload.get("radius_history"):
        payload.pop("radius_history", None)

    diag = payload.get("selection_diagnostics")
    if isinstance(diag, dict) and "radius_history" in diag:
        diag_copy = dict(diag)
        diag_copy.pop("radius_history", None)
        diag_copy.pop("pool_indices", None)
        payload["selection_diagnostics"] = diag_copy

    folds = payload.get("chess_folds")
    if isinstance(folds, dict) and "selected_frames_per_fold" in folds:
        folds_copy = dict(folds)
        folds_copy.pop("selected_frames_per_fold", None)
        payload["chess_folds"] = folds_copy

    return payload


def sample(cfg: dict) -> dict:
    """Run CHESS sampling based on configuration dictionary.

    Returns information about selected frames and coverage.
    """
    t0 = time.perf_counter()

    # Validate GPU configuration
    validate_gpu_config(cfg)
    validate_sample_config_keys(cfg)

    sample_cfg = _get_sample_cfg(cfg)
    # Extract multi-GPU settings from canonical featurizer.config path.
    _feat_cfg = cfg.get("featurizer", {}).get("config", {})
    gpu_cfg = _feat_cfg
    multi_gpu = bool(gpu_cfg.get("multi_gpu", False))

    paths = cfg.get("paths", {})
    # This is deliberately independent from the base featurizer device: sample
    # mode may be run later on a different host, while the HDF5 cache remains
    # portable.  It only changes the hard-BoE assignment backend.
    boe_compute_device = str(
        sample_cfg.get("boe_compute_device", gpu_cfg.get("device", "auto"))
    )

    metric_raw = str(sample_cfg.get("metric", "fisherrao")).strip().lower()
    cache_path = paths.get("cache")
    if cache_path is None:
        raise ValueError("paths.cache is required for sample stage")
    cache_path = abs_path(cache_path)
    if not os.path.exists(cache_path):
        raise FileNotFoundError(cache_path)

    info("Sample stage started")
    info(f"Loading cache: {cache_path}")
    info("Sample mode uses the existing cache and does not run a featurizer.")
    print_runtime_resources("sample")

    misc_cfg = cfg.get("misc", {})
    save_dat_files = bool(misc_cfg.get("save_dat_files", True))
    seed = int(sample_cfg.get("seed", misc_cfg.get("seed", 0)))
    moment, random_refinement = parse_sample_moment(sample_cfg.get("moment", 0))
    epsilon_R = float(sample_cfg.get("epsilon_R", 0.0))
    if moment not in {0, 1}:
        raise ValueError(
            "sample.moment must be 0 or 1 (use '1 random' for the random baseline), "
            f"got {sample_cfg.get('moment')!r}"
        )
    if epsilon_R < 0.0:
        raise ValueError(f"sample.epsilon_R must be non-negative, got {epsilon_R!r}")

    if metric_raw not in {"fisherrao", "hellinger", "kme"}:
        raise ValueError(
            f"Unknown sample.metric={metric_raw!r}. Supported canonical values: "
            "'fisherrao', 'hellinger', 'kme'."
        )
    metric = metric_raw

    selector = str(sample_cfg.get("selector", "fps")).strip().lower()
    if selector != "fps":
        raise ValueError(
            f"Unknown sample.selector={selector!r}. Supported: 'fps'."
        )
    if (metric, selector) not in _SELECTOR_METRIC_POLICY:
        raise ValueError(
            f"sample.selector={selector!r} is not supported for sample.metric={metric!r}. " +
            "Allowed combinations: fisherrao+fps, hellinger+fps, kme+fps."
        )

    radius_stop_raw = sample_cfg.get("radius_stop", None)
    if moment == 1 and (metric != "fisherrao" or bool(sample_cfg.get("soft_chess", False))):
        raise ValueError(
            "sample.moment=1 is supported only for Hard CHESS: "
            "sample.metric='fisherrao' with sample.soft_chess=false."
        )
    with h5py.File(cache_path, "r") as h5:
        if metric == "kme":
            if "X_frame" not in h5:
                raise ValueError(
                    "mode=sample with metric=kme requires cache dataset 'X_frame' from build stage. "
                    "Run the KME build featurizer first."
                )
            X_frame = h5["X_frame"][:]
            n_frames = int(X_frame.shape[0])
            E = frame_counts = None
        else:
            E = h5["E"][:]
            frame_counts = h5["frame_counts"][:].tolist()
            X_frame = None
            n_frames = len(frame_counts)
        try:
            cache_meta = json.loads(h5.attrs.get("meta", "{}"))
        except Exception:
            cache_meta = {}

    if cache_meta.get("source"):
        info(f"Cache source: {cache_meta.get('source')}")

    report_dir = abs_path(paths.get("report_dir", "./report"))
    ensure_dir(report_dir)
    k_select_raw = sample_cfg.get("k_select", "all")
    n_folds_chess = int(sample_cfg.get("n_folds", 1))
    if n_folds_chess < 1:
        raise ValueError(f"sample.n_folds must be >= 1, got {n_folds_chess}")
    Z_atoms = None
    if metric != "kme":
        # BoE codebook construction uses the Kaiser-reduced atomic embeddings.
        Z_atoms, _, _, _ = kaiser_pca(E)
        del E  # free raw embedding memory

    # K_select / radius_stop computed once (independent of BoE codebook)
    k_select_is_all = isinstance(k_select_raw, str) and k_select_raw.strip().lower() == "all"
    if k_select_is_all:
        K_select = n_frames
    else:
        K_select = int(k_select_raw)

    if K_select <= 0:
        raise ValueError(f"sample.k_select must be positive, got {k_select_raw!r}")

    fr_eps = _FR_EPS
    if radius_stop_raw is None:
        radius_stop_cfg = None
    else:
        radius_stop_cfg = float(radius_stop_raw)

    if k_select_is_all and selector == "fps":
        # When K_select is omitted (= 'all'), radius_stop determines FPS
        # termination. An explicit numeric K_select always takes priority.
        radius_stop = 0.0 if radius_stop_cfg is None else float(radius_stop_cfg)
    else:
        radius_stop = 0.0

    # Per-fold execution: each fold uses a different seed
    fold_seeds = [seed + i for i in range(n_folds_chess)]
    if metric == "kme":
        selection_label = "KME FPS"
    elif metric == "hellinger":
        selection_label = "Hellinger CHESS"
    elif bool(sample_cfg.get("soft_chess", False)):
        selection_label = "Soft CHESS"
    else:
        selection_label = "Hard CHESS"
    all_selected: List[List[int]] = []
    all_hard_selected: List[List[int]] = []
    all_radius_hist: List[List[float]] = []
    all_selector_diag: List[dict] = []
    all_fiber_labels: List[Optional[np.ndarray]] = []
    all_refinement_diag: List[dict] = []
    all_random_selected: List[List[int]] = []
    all_random_refinement_diag: List[dict] = []
    if metric == "kme":
        info("")
        info(f"KME frame-vector selection ({selector}):")
        info(f"  - X_frame shape: {tuple(X_frame.shape)}")
        info("  - Selection matrix: cache-only X_frame")

        for fold_i, fold_seed in enumerate(fold_seeds):
            info("")
            info(
                f"=== {selection_label} Selection Fold {fold_i + 1}/{n_folds_chess} "
                f"(seed={fold_seed}) ==="
            )

            selected_i, diag_i = _run_selector(
                selector,
                X_frame,
                K_select,
                sample_cfg=sample_cfg,
                seed=fold_seed,
                radius_stop=radius_stop,
                fps_selector=euclidean_fps,
                fps_kwargs={"multi_gpu": multi_gpu},
            )
            all_selected.append(selected_i)
            all_hard_selected.append(list(selected_i))
            all_radius_hist.append(list(diag_i.get("radius_history", [])))
            all_selector_diag.append(diag_i)
            all_fiber_labels.append(None)
            all_refinement_diag.append({})
            all_random_selected.append([])
            all_random_refinement_diag.append({})

    else:
    # --- BoE-histogram branch (fisherrao or hellinger) ---
        k_boe = int(sample_cfg.get("k_boe", 32))
        for fold_i, fold_seed in enumerate(fold_seeds):
            info("")
            info(
                f"=== {selection_label} Selection Fold {fold_i + 1}/{n_folds_chess} "
                f"(seed={fold_seed}) ==="
            )

            # Fit BoE codebook
            kmeans_i = fit_boe_codebook(
                Z_atoms,
                k_boe,
                batch_size=int(sample_cfg.get("boe_batch_size", 50000)),
                random_state=fold_seed,
            )

            # Build frame-level BoE histograms
            H_boe_i = build_frame_boe_hist(
                Z_atoms,
                frame_counts,
                kmeans_i,
                assign_batch=int(sample_cfg.get("assign_batch", 200000)),
                return_labels=False,
                soft_chess=bool(sample_cfg.get("soft_chess", False)),
                soft_keep_mass=float(sample_cfg.get("soft_keep_mass", 0.99)),
                soft_target_leakage=float(sample_cfg.get("soft_target_leakage", 0.05)),
                soft_top_m=int(sample_cfg.get("soft_top_m", 16)),
                soft_subsample_atoms=int(sample_cfg.get("soft_subsample_atoms", 100000)),
                soft_bisect_tol=float(sample_cfg.get("soft_bisect_tol", 1e-3)),
                compute_device=boe_compute_device,
                multi_gpu=multi_gpu,
            )

            if metric == "fisherrao":
                selected_i, diag_i = _run_selector(
                    "fps",
                    H_boe_i,
                    K_select,
                    sample_cfg=sample_cfg,
                    seed=fold_seed,
                    radius_stop=radius_stop,
                    fps_selector=chess_kcenter_fisherrao,
                    fps_kwargs={"fr_eps": fr_eps, "multi_gpu": multi_gpu},
                )
            elif metric == "hellinger":
                # Hellinger FPS consumes H_boe and builds U = sqrt(P) internally.
                selected_i, diag_i = _run_selector(
                    "fps",
                    H_boe_i,
                    K_select,
                    sample_cfg=sample_cfg,
                    seed=fold_seed,
                    radius_stop=radius_stop,
                    fps_selector=chess_kcenter_hellinger,
                    fps_kwargs={"fr_eps": fr_eps, "multi_gpu": multi_gpu},
                )
            else:
                raise ValueError(f"Unsupported metric branch: {metric!r}")

            hard_selected_i = [int(value) for value in selected_i]
            fiber_labels_i = None
            refinement_diag_i = {}
            random_selected_i: List[int] = []
            random_refinement_diag_i = {}
            if moment == 1:
                fiber_labels_i, _fiber_distances_i = _nearest_center_assignment(
                    H_boe_i,
                    center_frame_ids=hard_selected_i,
                    metric="fisherrao",
                    block_size=int(sample_cfg.get("block_size", 200000)),
                    max_work_elements=20_000_000,
                    fr_eps=fr_eps,
                )
                selected_i, refinements_i = refine_hard_chess_fibers(
                    Z_atoms,
                    frame_counts,
                    fiber_labels_i,
                    np.asarray(kmeans_i.cluster_centers_, dtype=np.float32),
                    hard_selected_i,
                    epsilon_R=epsilon_R,
                    assign_batch=int(sample_cfg.get("assign_batch", 200000)),
                )
                missing_hard_centers = set(hard_selected_i).difference(selected_i)
                if missing_hard_centers:
                    raise RuntimeError(
                        "moment=1 refinement violated hard-center retention: "
                        f"{len(missing_hard_centers)} center(s) are missing"
                    )
                refinement_diag_i = {
                    "n_hard_selected": len(hard_selected_i),
                    "n_refined_selected": len(selected_i),
                    "n_non_singleton_fibers": len(refinements_i),
                    "n_refinement_clusters": int(
                        sum(np.unique(item.labels).size for item in refinements_i.values())
                    ),
                    "fiber_sizes": [int(item.frame_ids.size) for item in refinements_i.values()],
                    "clusters_per_fiber": [
                        int(np.unique(item.labels).size) for item in refinements_i.values()
                    ],
                    "max_cluster_diameters": [
                        float(item.max_cluster_diameter) for item in refinements_i.values()
                    ],
                }
                info(
                    f"  - moment=1 refinement: {len(hard_selected_i):,} hard centers -> "
                    f"{len(selected_i):,} medoids across {len(refinements_i):,} non-singleton fibers"
                )
                if random_refinement:
                    random_selected_i, random_refinement_diag_i = _size_matched_random_refinement(
                        fiber_labels_i,
                        refinements_i,
                        hard_selected_i,
                        seed=fold_seed,
                    )
                    if len(random_selected_i) != len(selected_i):
                        raise RuntimeError(
                            "moment=1 random refinement did not match the moment-selected count"
                        )
                    info(
                        f"  - random baseline: {len(hard_selected_i):,} fixed M0 centers + "
                        f"{len(random_selected_i) - len(hard_selected_i):,} random refinements"
                    )

            all_selected.append(selected_i)
            all_hard_selected.append(hard_selected_i)
            all_radius_hist.append(list(diag_i.get("radius_history", [])))
            all_selector_diag.append(diag_i)
            all_fiber_labels.append(fiber_labels_i)
            all_refinement_diag.append(refinement_diag_i)
            all_random_selected.append(random_selected_i)
            all_random_refinement_diag.append(random_refinement_diag_i)

    # Primary fold (fold 0): used for file export and PCA plots
    selected = all_selected[0]
    hard_selected = all_hard_selected[0]
    radius_hist = all_radius_hist[0]
    selector_diag = all_selector_diag[0] if all_selector_diag else {}

    fiber_labels = all_fiber_labels[0]
    refinement_diag = all_refinement_diag[0]
    random_selected = all_random_selected[0]
    random_refinement_diag = all_random_refinement_diag[0]
    if moment == 1 and fiber_labels is not None and bool(misc_cfg.get("plot_graphs", True)):
        try:
            labels_for_plot = np.asarray(fiber_labels, dtype=np.int64)
            labels_for_plot = labels_for_plot[labels_for_plot >= 0]
            if labels_for_plot.size:
                fiber_sizes = np.bincount(labels_for_plot)
                plot_fiber_size_histogram(
                    fiber_sizes[fiber_sizes > 0].tolist(),
                    report_dir,
                    outfile="fiber_size_histogram.png",
                    dpi=int(misc_cfg.get("plot_dpi", 300)),
                )
        except Exception as exc:
            info(f"Warning: fiber-size histogram generation failed: {exc}")

    if n_folds_chess > 1:
        n_sel_per_fold = [len(s) for s in all_selected]
        info("")
        info(f"{selection_label} multi-fold summary:")
        for fi, (fs, ns) in enumerate(zip(fold_seeds, n_sel_per_fold)):
            info(f"  - Fold {fi + 1} (seed={fs}): {ns:,} frames selected")
        info(f"  - n_selected mean ± std : {np.mean(n_sel_per_fold):.1f} ± {np.std(n_sel_per_fold):.1f}")

    # Selected frame indices are included in result.json (no separate file needed)

    # --- Optionally write selected + remaining structures as extxyz ---
    input_path = paths.get("input")
    output_path = paths.get("output")
    if input_path:
        input_path = abs_path(input_path)

        # Derive output paths
        if output_path:
            output_path = abs_path(output_path)
            base, ext = os.path.splitext(output_path)
            if not ext:
                ext = ".extxyz"
            sel_out = base + ext
            rem_out = base + "_remaining" + ext
            random_out = base + "_random" + ext
        else:
            sel_out = os.path.join(report_dir, "selected.extxyz")
            rem_out = os.path.join(report_dir, "remaining.extxyz")
            random_out = os.path.join(report_dir, "selected_random.extxyz")

        ensure_dir(os.path.dirname(sel_out))
        ensure_dir(os.path.dirname(rem_out))
        if random_refinement:
            ensure_dir(os.path.dirname(random_out))

        try:
            from ase.io import read as ase_read, iread as ase_iread, write as ase_write
        except ImportError as exc:
            raise RuntimeError("ASE is required to write selected structures") from exc

        io_chunk_size = int(misc_cfg.get("io_chunk_size", 4096))
        if io_chunk_size <= 0:
            io_chunk_size = 4096

        info("")
        info("Structure export:")
        info(f"  - Input: {input_path}")
        info(f"  - Selected output: {sel_out}")
        info(f"  - Remaining output: {rem_out}")
        if random_refinement:
            info(f"  - Random baseline output: {random_out}")
        info(f"  - I/O chunk size: {io_chunk_size}")

        def _flush_chunk(file_obj, chunk: List) -> int:
            if not chunk:
                return 0
            n_chunk = len(chunk)
            # Remove "forces" from atoms.arrays when a calculator also stores forces,
            # to suppress ASE's write_xyz() overwrite warning. The calculator result
            # takes precedence and the data is identical.
            for atoms in chunk:
                if atoms.calc is not None and "forces" in atoms.arrays:
                    del atoms.arrays["forces"]
            ase_write(file_obj, chunk, format="extxyz")
            chunk.clear()
            return n_chunk

        selected_covers_all = len(selected) == n_frames
        sel_set = None if selected_covers_all else set(int(i) for i in selected)
        sel_count = 0
        rem_count = 0
        random_count = 0
        random_set = set(int(i) for i in random_selected) if random_refinement else set()

        input_ext = os.path.splitext(input_path)[1].lower()
        use_streaming = input_ext not in {".json", ".jsonl"}

        def _write_routed_atom(atoms, frame_index: int, sel_chunk: List, rem_chunk: List) -> tuple[int, int]:
            is_selected = selected_covers_all or (sel_set is not None and frame_index in sel_set)
            if is_selected:
                sel_chunk.append(atoms)
                return 1, 0
            rem_chunk.append(atoms)
            return 0, 1

        if use_streaming:
            sel_chunk: List = []
            rem_chunk: List = []
            random_chunk: List = []
            random_fh = open(random_out, "w", encoding="utf-8") if random_refinement else None
            # Keep file handles open and stream-write chunks.
            # This is more robust than repeated filename append calls on some network/FUSE mounts.
            with open(sel_out, "w", encoding="utf-8") as sel_fh, open(
                rem_out, "w", encoding="utf-8"
            ) as rem_fh:
                try:
                    for i, atoms in enumerate(ase_iread(input_path, index=":")):
                        if i in random_set:
                            # Reuse the original Atoms object: Atoms.copy() does not
                            # preserve an attached SinglePointCalculator, which would
                            # silently drop energy/forces/stress from random extxyz.
                            random_chunk.append(atoms)
                            random_count += 1
                        ds, dr = _write_routed_atom(atoms, i, sel_chunk, rem_chunk)
                        sel_count += ds
                        rem_count += dr

                        if len(sel_chunk) >= io_chunk_size:
                            _flush_chunk(sel_fh, sel_chunk)
                        if len(rem_chunk) >= io_chunk_size:
                            _flush_chunk(rem_fh, rem_chunk)
                        if random_fh is not None and len(random_chunk) >= io_chunk_size:
                            _flush_chunk(random_fh, random_chunk)

                    _flush_chunk(sel_fh, sel_chunk)
                    _flush_chunk(rem_fh, rem_chunk)
                    if random_fh is not None:
                        _flush_chunk(random_fh, random_chunk)
                    sel_fh.flush()
                    rem_fh.flush()
                    if random_fh is not None:
                        random_fh.flush()
                finally:
                    if random_fh is not None:
                        random_fh.close()

            # Defensive validation so logs cannot claim export success while files are missing.
            if sel_count > 0 and (not os.path.exists(sel_out) or os.path.getsize(sel_out) == 0):
                raise RuntimeError(
                    f"Selected export appears empty or missing despite {sel_count} selected frame(s): {sel_out}"
                )
            if rem_count > 0 and (not os.path.exists(rem_out) or os.path.getsize(rem_out) == 0):
                raise RuntimeError(
                    f"Remaining export appears empty or missing despite {rem_count} remaining frame(s): {rem_out}"
                )
            if random_refinement and random_count > 0 and (
                not os.path.exists(random_out) or os.path.getsize(random_out) == 0
            ):
                raise RuntimeError(
                    "Random baseline export appears empty or missing despite "
                    f"{random_count} selected frame(s): {random_out}"
                )
        elif input_ext == ".jsonl":
            info("Input format is .jsonl; streaming line-by-line structure export.")
            sel_chunk = []
            rem_chunk = []
            random_chunk = []
            random_fh = open(random_out, "w", encoding="utf-8") if random_refinement else None
            with open(sel_out, "w", encoding="utf-8") as sel_fh, open(
                rem_out, "w", encoding="utf-8"
            ) as rem_fh, open(input_path, "r", encoding="utf-8") as in_fh:
                try:
                    for i, raw_line in enumerate(in_fh):
                        line = raw_line.strip()
                        if not line:
                            continue
                        atoms = _json_dict_to_atoms(json.loads(line))
                        if i in random_set:
                            random_chunk.append(atoms)
                            random_count += 1
                        ds, dr = _write_routed_atom(atoms, i, sel_chunk, rem_chunk)
                        sel_count += ds
                        rem_count += dr

                        if len(sel_chunk) >= io_chunk_size:
                            _flush_chunk(sel_fh, sel_chunk)
                        if len(rem_chunk) >= io_chunk_size:
                            _flush_chunk(rem_fh, rem_chunk)
                        if random_fh is not None and len(random_chunk) >= io_chunk_size:
                            _flush_chunk(random_fh, random_chunk)

                    _flush_chunk(sel_fh, sel_chunk)
                    _flush_chunk(rem_fh, rem_chunk)
                    if random_fh is not None:
                        _flush_chunk(random_fh, random_chunk)
                    sel_fh.flush()
                    rem_fh.flush()
                    if random_fh is not None:
                        random_fh.flush()
                finally:
                    if random_fh is not None:
                        random_fh.close()
        else:
            info("Input format requires fallback in-memory export path (.json).")
            all_frames = _read_frames(input_path, ase_read)
            sel_frames = [
                all_frames[i]
                for i in range(len(all_frames))
                if selected_covers_all or (sel_set is not None and i in sel_set)
            ]
            rem_frames = [
                all_frames[i]
                for i in range(len(all_frames))
                if not selected_covers_all and sel_set is not None and i not in sel_set
            ]
            random_frames = [all_frames[i] for i in range(len(all_frames)) if i in random_set]
            sel_count = len(sel_frames)
            rem_count = len(rem_frames)
            random_count = len(random_frames)
            ase_write(sel_out, sel_frames, format="extxyz")
            ase_write(rem_out, rem_frames, format="extxyz")
            if random_refinement:
                ase_write(random_out, random_frames, format="extxyz")

        info(f"  - Selected : {sel_count:,} frame(s) -> {sel_out}")
        info(f"  - Remaining: {rem_count:,} frame(s) -> {rem_out}")
        if random_refinement:
            info(f"  - Random   : {random_count:,} frame(s) -> {random_out}")
        info("")
    elif output_path:
        info(
            "Warning: paths.output is set, but paths.input is missing. "
            "cannot write selected structures without the original file."
        )
    else:
        if save_dat_files:
            info(
                "paths.input is not set. Only selected_indices.dat will be written. "
                "Set paths.input to also save selected.extxyz and remaining.extxyz."
            )
        else:
            info(
                "paths.input is not set, and misc.save_dat_files=false. "
                "No DAT structure-selection artifacts will be written."
            )

    plot_graphs = bool(misc_cfg.get("plot_graphs", True))
    if plot_graphs:
        plot_dpi = int(misc_cfg.get("plot_dpi", 300))

        # 1) Radius trajectory (k-center)
        if len(radius_hist) > 0:
            plot_radius_history(radius_hist, report_dir, write_dat=save_dat_files)

        # 2) Atomic-environment PCA scatter with selected/remaining overlays.
        try:
            if Z_atoms is not None and Z_atoms.shape[1] >= 2:
                Z_plot = Z_atoms[:, :2]
            elif Z_atoms is not None and Z_atoms.shape[1] == 1:
                Z_plot = np.column_stack(
                    [Z_atoms[:, 0], np.zeros((Z_atoms.shape[0],), dtype=Z_atoms.dtype)]
                )
            else:
                Z_plot = None

            if Z_plot is not None:
                frame_id_per_atom = np.repeat(
                    np.arange(len(frame_counts), dtype=np.int64),
                    np.asarray(frame_counts, dtype=np.int64),
                )
                selected_frame_set = set(
                    int(i) for i in selected if 0 <= int(i) < len(frame_counts)
                )
                selected_atom_mask = np.fromiter(
                    (frame_id in selected_frame_set for frame_id in frame_id_per_atom),
                    dtype=bool,
                    count=frame_id_per_atom.shape[0],
                )
                remaining_atom_mask = ~selected_atom_mask

                sel_markers = Z_plot[selected_atom_mask]
                rem_markers = Z_plot[remaining_atom_mask]

                base_plot_scatter(
                    Z_plot,
                    markers_xy=sel_markers,
                    outfile=os.path.join(report_dir, "pca_selected_atoms.png"),
                    dpi=plot_dpi,
                )

                base_plot_scatter(
                    Z_plot,
                    markers_xy=rem_markers,
                    outfile=os.path.join(report_dir, "pca_remaining_atoms.png"),
                    dpi=plot_dpi,
                )
        except Exception as exc:
            info(f"Warning: PCA scatter plot generation failed: {exc}")

        # 3) Frame-level PCA scatter (Euclidean KME mode only)
        if metric == "kme":
            try:
                if X_frame is None:
                    raise RuntimeError("KME frame-level PCA requires cache dataset 'X_frame'.")
                _n_euc = int(X_frame.shape[0])
                _feat_dim = int(X_frame.shape[1])
                _pca_fit_max = 50000  # cap for PCA fit (sklearn internals avoid OOM)
                _pca_rng = np.random.default_rng(seed)
                if _n_euc > _pca_fit_max:
                    _sub_idx = np.sort(
                        _pca_rng.choice(_n_euc, size=_pca_fit_max, replace=False)
                    )
                    info(f"Frame-level PCA: using {_pca_fit_max:,}/{_n_euc:,} subsampled frames")
                else:
                    _sub_idx = np.arange(_n_euc, dtype=np.int64)
                _X_sub = np.asarray(X_frame[_sub_idx], dtype=np.float32)
                _, _fr_scaler, _fr_pca, _fr_keep = kaiser_pca(_X_sub)
                n_kept = int(len(_fr_keep))
                _proj_dim = min(2, n_kept)
                _X_frame_2d = _fr_pca.transform(
                    _fr_scaler.transform(_X_sub)
                )[:, _fr_keep[:_proj_dim]]
                del _X_sub
                _n_euc = len(_sub_idx)   # scatter plot over subsampled frames
                _n_total = int(X_frame.shape[0])
                info(
                    f"Frame-level Kaiser PCA: {_feat_dim} dims → {n_kept} component(s) kept "
                    f"(explained variance > 1.0)  [subset {len(_sub_idx):,}/{_n_total:,} frames]"
                )
                # Pad to 2D if only 1 component kept
                if _X_frame_2d.shape[1] < 2:
                    _X_frame_2d = np.column_stack(
                        [_X_frame_2d[:, 0], np.zeros(_n_euc, dtype=np.float32)]
                    )
                _sel_frame_set = set(int(i) for i in selected if 0 <= int(i) < n_frames)
                _sel_frame_mask = np.fromiter(
                    (i in _sel_frame_set for i in _sub_idx),
                    dtype=bool,
                    count=len(_sub_idx),
                )
                base_plot_scatter(
                    _X_frame_2d,
                    markers_xy=_X_frame_2d[_sel_frame_mask],
                    outfile=os.path.join(report_dir, "pca_selected_frames.png"),
                    dpi=plot_dpi,
                )
                base_plot_scatter(
                    _X_frame_2d,
                    markers_xy=_X_frame_2d[~_sel_frame_mask],
                    outfile=os.path.join(report_dir, "pca_remaining_frames.png"),
                    dpi=plot_dpi,
                )
                info("Frame-level PCA scatter plots saved: pca_selected_frames.png, pca_remaining_frames.png")
            except Exception as exc:
                info(f"Warning: Frame-level PCA scatter plot generation failed: {exc}")

    if Z_atoms is not None:
        del Z_atoms  # free PCA embeddings after optional plotting

    result = {
        "selected_frames": selected,
        "selected": selected,       # compatibility alias for existing callers
        "radius_history": radius_hist,
        "report_dir": report_dir,
        "metric": metric,
        "selector": selector,
        "moment": moment,
        "random_refinement": random_refinement,
        "epsilon_R": epsilon_R,
        "n_hard_selected": len(hard_selected),
        "selection_diagnostics": _to_json_compatible(selector_diag),
    }
    if moment == 1:
        result["hard_selected_frames"] = hard_selected
        result["fiber_refinement"] = _to_json_compatible(refinement_diag)
        if random_refinement:
            result["random_selected_frames"] = random_selected
            result["random_fiber_refinement"] = _to_json_compatible(random_refinement_diag)
    if n_folds_chess > 1:
        result["chess_folds"] = {
            "n_folds": n_folds_chess,
            "seeds": fold_seeds,
            "selected_frames_per_fold": all_selected,
            "hard_selected_frames_per_fold": all_hard_selected,
            "n_selected_per_fold": [len(s) for s in all_selected],
        }
        if random_refinement:
            result["chess_folds"]["random_selected_frames_per_fold"] = all_random_selected
    if input_path:
        result["selected_path"] = sel_out
        result["remaining_path"] = rem_out
        if random_refinement:
            result["random_selected_path"] = random_out

    result["stage"] = "sample"
    result["cache_path"] = cache_path
    result["n_selected"] = len(selected)
    result["elapsed_seconds"] = float(time.perf_counter() - t0)

    # Write selected_indices.dat for post-hoc RC analysis and other tools
    sel_txt_path = None
    if save_dat_files:
        sel_txt_path = os.path.join(report_dir, "selected_indices.dat")
        with open(sel_txt_path, "w", encoding="utf-8") as _f:
            for idx in selected:
                _f.write(f"{int(idx)}\n")
        result["indices_path"] = sel_txt_path

    result_json_name = misc_cfg.get("result_json", "result.json")
    if result_json_name is not None:
        result_json_name = str(result_json_name).strip()
        if result_json_name:
            result_json_path = os.path.join(report_dir, result_json_name)
            result_json_payload = _build_result_json_payload(result, save_dat_files=save_dat_files)
            with open(result_json_path, "w", encoding="utf-8") as f:
                json.dump(_to_json_compatible(result_json_payload), f, indent=2, ensure_ascii=False)
            result["result_json_path"] = result_json_path

    info("")
    info("Output files:")
    info(f"  - selected frames  : {len(selected):,}")
    if sel_txt_path:
        info(f"  - selected indices -> {sel_txt_path}")
    if result_json_name and str(result_json_name).strip():
        info(f"  - result JSON      -> {os.path.join(report_dir, result_json_name)}")
    info(f"Total elapsed time (sample): {format_elapsed_time(result['elapsed_seconds'])}")
    return result
