"""Plotting utilities used across the package.

These functions were originally defined in the monolithic script and have
been extracted here for reuse by pipelines and analysis routines.
"""
from typing import List, Optional
import os

import numpy as np

from ..core import info, ensure_dir, _auto_linthresh, base_fig

_HAS_PLT = True
try:
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
except ImportError:  # pragma: no cover
    _HAS_PLT = False


def plot_radius_history(
    radius_hist: List[float],
    report_dir: str,
    outfile: str = "kcenter_radius.png",
    dpi: int = 150,
    write_dat: bool = True,
) -> None:
    """Draw and save the radius-vs-step curve for k-center.

    A companion .dat file is also dumped in the same directory when requested.
    """
    if not _HAS_PLT or not radius_hist:
        return
    ensure_dir(report_dir)
    fig, ax = plt.subplots(figsize=(6.0, 4.0), dpi=dpi)
    xs = np.arange(len(radius_hist), dtype=np.int32)
    ax.plot(xs, np.asarray(radius_hist, dtype=np.float64), linewidth=1.6)
    ax.set_xlabel("step")
    ax.set_ylabel("radius (max min-dist)")
    fig.tight_layout()
    png_path = os.path.join(report_dir, outfile)
    fig.savefig(png_path, dpi=300, transparent=True)
    plt.close(fig)

    if write_dat:
        base, _ = os.path.splitext(outfile)
        dat_path = os.path.join(report_dir, base + ".dat")
        try:
            with open(dat_path, "w", encoding="utf-8") as f:
                for i, r in enumerate(radius_hist):
                    f.write(f"{i}\t{r:.16g}\n")
        except Exception as e:  # pragma: no cover
            info(f"[warn] writing radius DAT failed: {e}")


def plot_fiber_size_histogram(
    fibers: List[int] | np.ndarray,
    report_dir: str,
    outfile: str = "fiber_size_histogram.png",
    dpi: int = 150,
) -> None:
    """Plot a histogram of FPS Voronoi fiber sizes."""
    if not _HAS_PLT:
        return
    sizes = np.asarray(list(fibers), dtype=np.int64).reshape(-1)
    if sizes.size == 0:
        return
    ensure_dir(report_dir)
    fig, ax = plt.subplots(figsize=(6.0, 4.0), dpi=dpi)
    sizes = sizes[sizes > 0]
    if sizes.size == 0:
        return
    bins = min(30, max(5, int(np.sqrt(float(sizes.size)))))
    lo = float(np.min(sizes))
    hi = float(np.max(sizes))
    if lo == hi:
        lo = max(1.0, lo - 0.5)
        hi = hi + 0.5
    if lo > 0.0 and hi > lo:
        bin_edges = np.logspace(np.log10(lo), np.log10(hi), bins + 1)
        ax.set_xscale("log")
    else:
        bin_edges = bins
    ax.hist(sizes, bins=bin_edges, color="#2a7fff", edgecolor="black", linewidth=0.5, alpha=0.85)
    ax.set_yscale("log")
    ax.set_ylim(bottom=1)
    ax.set_xlabel("fiber size (frames per selected center)")
    ax.set_ylabel("count")
    ax.set_title("FPS Voronoi fiber size distribution")
    ax.grid(True, which="both", axis="x", linestyle=":", linewidth=0.6, alpha=0.4)
    fig.tight_layout()
    png_path = os.path.join(report_dir, outfile)
    fig.savefig(png_path, dpi=300, transparent=True)
    plt.close(fig)
    info(f"Fiber size histogram saved: {png_path}")


def base_plot_scatter(
    Z2: np.ndarray,
    markers_xy: Optional[np.ndarray] = None,
    outfile: str = "pca_selected_atoms.png",
    dpi: int = 300,
) -> None:
    """Scatter plot with symlog scaling and optional highlights."""
    if not _HAS_PLT:
        return
    fig, ax = base_fig(dpi=dpi)
    Zp = np.asarray(Z2, dtype=float)
    linth = _auto_linthresh(Zp)
    ax.set_xscale('symlog', linthresh=linth)
    ax.set_yscale('symlog', linthresh=linth)
    ax.scatter(Zp[:, 0], Zp[:, 1], s=2.6, alpha=0.35, rasterized=True, linewidths=0, zorder=0)
    if markers_xy is not None and len(markers_xy) > 0:
        ax.scatter(markers_xy[:, 0], markers_xy[:, 1], s=24, alpha=0.95, edgecolors="none", zorder=5)

    outdir = os.path.dirname(outfile)
    if outdir:
        ensure_dir(outdir)
    fig.tight_layout()
    fig.savefig(outfile, dpi=dpi, transparent=True)
    plt.close(fig)

