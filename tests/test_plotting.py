import numpy as np

from chess.plotting import (
    plot_radius_history,
    base_plot_scatter,
)


def test_plot_radius_history(tmp_path, capsys):
    hist = [0.1, 0.5, 0.2]
    report = tmp_path / "report"
    plot_radius_history(hist, str(report), outfile="r.png", dpi=10)
    assert (report / "r.png").exists()
    assert (report / "r.dat").exists()


def test_plot_radius_history_without_dat(tmp_path):
    hist = [0.1, 0.5, 0.2]
    report = tmp_path / "report"
    plot_radius_history(hist, str(report), outfile="r.png", dpi=10, write_dat=False)
    assert (report / "r.png").exists()
    assert not (report / "r.dat").exists()


def test_base_plot_scatter(tmp_path):
    Z = np.random.randn(10, 2)
    markers = Z[:3]
    out = tmp_path / "scatter.png"
    base_plot_scatter(Z, markers_xy=markers, outfile=str(out), dpi=10)
    assert out.exists()


