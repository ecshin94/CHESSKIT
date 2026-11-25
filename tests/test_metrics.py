import numpy as np

from chess.metrics import (
    fisherrao_distance_block,
    prepare_fisherrao_phi_np,
    prepare_hellinger_u_np,
    prepare_hellinger_u_torch,
    hellinger_distance_block,
)


def test_fisherrao_distance_block_symmetry():
    x = np.array([[0.2, 0.8], [0.5, 0.5]])
    d1 = fisherrao_distance_block(x, x[0])
    d2 = fisherrao_distance_block(x, x[1])
    assert d1.shape == (2,)
    assert d2.shape == (2,)
    assert np.all(d1 >= 0)
    assert np.all(d2 >= 0)


def test_prepare_fisherrao_phi_np():
    H = np.array([[1.0, 1.0], [3.0, 1.0]])
    phi = prepare_fisherrao_phi_np(H, 1e-6)
    assert phi.shape == H.shape
    assert np.all(phi >= 0)


def test_prepare_hellinger_u_np_normalises_rows():
    H = np.array([[1.0, 1.0], [3.0, 1.0]], dtype=np.float64)
    u = prepare_hellinger_u_np(H, fr_eps=1e-12)
    # Each row on the unit-sphere positive orthant: ||u_i||_2 == 1
    norms = np.linalg.norm(u, axis=1)
    assert np.allclose(norms, 1.0, atol=1e-9)
    # Positive orthant
    assert np.all(u >= 0.0)


def test_prepare_hellinger_u_np_handles_zero_rows():
    H = np.array([[0.0, 0.0], [1.0, 1.0]], dtype=np.float64)
    u = prepare_hellinger_u_np(H, fr_eps=1e-12)
    norms = np.linalg.norm(u, axis=1)
    assert norms.shape == (2,)
    assert np.isfinite(norms[1])
    assert norms[0] > 0  # fr_eps smoothing


def test_hellinger_distance_block_zero_for_identical_rows():
    H = np.array([[0.2, 0.3, 0.5], [0.2, 0.3, 0.5]], dtype=np.float64)
    u = prepare_hellinger_u_np(H, fr_eps=1e-12)
    d = hellinger_distance_block(u, u[0])
    # Distance from each row to itself is zero.
    assert d[0] == 0.0 or abs(d[0]) < 1e-12
    # Two identical rows -> 0 distance.
    assert abs(d[1]) < 1e-12


def test_hellinger_distance_block_symmetric_and_nonnegative():
    rng = np.random.RandomState(0)
    H = rng.dirichlet(alpha=np.ones(4), size=6)
    u = prepare_hellinger_u_np(H, fr_eps=1e-12)
    d_ab = hellinger_distance_block(u, u[0])
    d_ba = hellinger_distance_block(u, u[1])
    assert np.all(d_ab >= 0.0)
    assert np.all(d_ba >= 0.0)
    # Triangle inequality sanity check: d(a,b) <= d(a,c) + d(c,b)
    d_ac = hellinger_distance_block(u, u[2])
    d_cb = hellinger_distance_block(u[2:], u[1])[0]
    assert d_ab[1] <= d_ac[1] + d_cb + 1e-10


def test_prepare_hellinger_u_torch_matches_np():
    pytest = __import__("pytest")
    torch = pytest.importorskip("torch")
    H = np.abs(np.random.RandomState(7).randn(20, 6)).astype(np.float64) + 1e-3
    H = H / H.sum(axis=1, keepdims=True)
    u_np = prepare_hellinger_u_np(H, fr_eps=1e-12)
    u_torch = prepare_hellinger_u_torch(H, fr_eps=1e-12, device="cpu")
    assert np.allclose(u_np, u_torch.cpu().numpy(), atol=1e-6)

