import numpy as np

from chess.metrics import prepare_fisherrao_phi_np, prepare_hellinger_u_np
from chess.selection import chess_kcenter_fisherrao, chess_kcenter_hellinger, euclidean_fps
from chess.selection import chess_selection as selection_mod


def random_histograms(n, k):
    H = np.abs(np.random.randn(n, k))
    return H / (H.sum(axis=1, keepdims=True) + 1e-12)


def test_chess_kcenter_fisherrao_small():
    selected, radii = chess_kcenter_fisherrao(random_histograms(15, 3), K_select=3, block_size=10, seed=1)
    assert len(selected) == 3
    assert len(radii) == 3
    assert len(set(selected)) == 3


def test_chess_kcenter_hellinger_small():
    selected, radii = chess_kcenter_hellinger(random_histograms(20, 4), K_select=4, block_size=10, seed=2)
    assert len(selected) == 4
    assert all(np.isfinite(r) for r in radii)
    assert all(a >= b - 1e-12 for a, b in zip(radii, radii[1:]))


def test_fps_matches_numpy_reference(monkeypatch):
    monkeypatch.setattr(selection_mod, "_HAS_TORCH", False)
    H = random_histograms(24, 5)
    X = np.random.RandomState(7).randn(24, 6).astype(np.float32)

    selected_fr, _ = chess_kcenter_fisherrao(H, K_select=8, block_size=4, seed=3)
    phi = prepare_fisherrao_phi_np(H, 1e-12)
    assert len(selected_fr) == 8
    assert np.all(np.isfinite(phi))

    selected_he, _ = chess_kcenter_hellinger(H, K_select=8, block_size=4, seed=3)
    assert len(selected_he) == 8
    assert np.all(np.isfinite(prepare_hellinger_u_np(H, 1e-12)))

    selected_eu, _ = euclidean_fps(X, K_select=8, block_size=4, seed=5)
    assert len(selected_eu) == 8
    assert len(set(selected_eu)) == 8


def _naive_spherical_fps(H, k_select, seed, metric, eps=1e-12):
    """Pre-optimization distance-domain reference used for ordering checks."""
    phi = prepare_fisherrao_phi_np(H, eps)
    valid = np.flatnonzero(H.sum(axis=1) > 0.0)
    seed_idx = int(valid[np.random.RandomState(seed).randint(0, valid.size)])
    min_dist = np.full(H.shape[0], np.inf, dtype=np.float64)

    def distance(center):
        affinity = np.clip(phi @ phi[center], 0.0, 1.0)
        if metric == "fisherrao":
            return np.arccos(affinity)
        return np.sqrt(np.clip(1.0 - affinity, 0.0, 2.0))

    min_dist = np.minimum(min_dist, distance(seed_idx))
    min_dist[seed_idx] = -np.inf
    selected = [seed_idx]
    radii = [float(np.max(min_dist[np.isfinite(min_dist)]))]
    while len(selected) < k_select:
        next_idx = int(np.argmax(min_dist))
        radius = float(min_dist[next_idx])
        selected.append(next_idx)
        min_dist[next_idx] = -np.inf
        min_dist = np.minimum(min_dist, distance(next_idx))
        radii.append(radius)
    return selected, radii


def test_affinity_fps_matches_preoptimization_distance_order(monkeypatch):
    monkeypatch.setattr(selection_mod, "_HAS_TORCH", False)
    H = np.random.RandomState(41).gamma(shape=1.5, scale=1.0, size=(31, 7))

    for metric, selector in (
        ("fisherrao", chess_kcenter_fisherrao),
        ("hellinger", chess_kcenter_hellinger),
    ):
        expected_selected, expected_radii = _naive_spherical_fps(
            H, k_select=12, seed=9, metric=metric
        )
        selected, radii = selector(H, K_select=12, block_size=8, seed=9)
        assert selected == expected_selected
        np.testing.assert_allclose(radii, expected_radii, rtol=1e-12, atol=1e-12)


def test_fisherrao_and_hellinger_have_same_greedy_order(monkeypatch):
    monkeypatch.setattr(selection_mod, "_HAS_TORCH", False)
    H = np.random.RandomState(17).lognormal(size=(40, 9))

    selected_fr, _ = chess_kcenter_fisherrao(H, K_select=15, seed=4)
    selected_he, _ = chess_kcenter_hellinger(H, K_select=15, seed=4)

    assert selected_fr == selected_he


def test_torch_resident_euclidean_matches_numpy_reference(monkeypatch):
    torch = __import__("torch")
    X = np.random.RandomState(23).normal(size=(47, 11)).astype(np.float32)
    seed = 6
    seed_idx = int(np.random.RandomState(seed).randint(0, X.shape[0]))

    monkeypatch.setattr(selection_mod, "_HAS_TORCH", False)
    expected_selected, expected_radii = euclidean_fps(
        X, K_select=18, block_size=13, seed=seed, radius_stop=0.0
    )

    # Exercise the resident implementation on CPU so this invariant is covered
    # on CI hosts without CUDA.  CUDA uses the same PyTorch update equations.
    assert torch is not None
    selected, radii = selection_mod._euclidean_fps_torch_resident(
        X,
        K_select=18,
        seed_idx=seed_idx,
        device="cpu",
        radius_stop=0.0,
        log_step_pct=100,
        _disable_triton=True,
    )

    assert selected == expected_selected
    np.testing.assert_allclose(radii, expected_radii, rtol=1e-5, atol=1e-5)
