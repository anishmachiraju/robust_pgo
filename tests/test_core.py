"""Tests for Hannah's modules. Run: python -m tests.test_core  (or pytest)."""
import os
import tempfile
import numpy as np

from robust_pgo import se2, make_grid, read_g2o, write_g2o, solve, edge_residuals, PoseGraph
from robust_pgo.solver import _jacobians

RNG = np.random.default_rng(42)


def pose_close(a, b, atol):
    d = np.asarray(a) - np.asarray(b)
    d[..., 2] = se2.wrap(d[..., 2])
    return np.allclose(d, 0, atol=atol)


def rand_tau(k, scale=1.0):
    t = RNG.normal(size=(k, 3)) * scale
    t[:, 2] = RNG.uniform(-3.0, 3.0, k)
    return t


def test_exp_log_roundtrip():
    tau = np.vstack([rand_tau(200), rand_tau(50, 1e-5) * [1, 1, 1e-5]])
    assert np.allclose(se2.log(se2.exp(tau)), tau, atol=1e-9)


def test_group_identities():
    a, b = se2.exp(rand_tau(100)), se2.exp(rand_tau(100))
    assert pose_close(se2.compose(a, se2.inverse(a)), np.zeros(3), 1e-12)
    assert pose_close(se2.compose(a, se2.between(a, b)), b, 1e-9)


def test_right_jacobian_and_inverse():
    tau = np.vstack([rand_tau(50), rand_tau(20, 1e-4) * [1, 1, 1e-4]])
    J, Ji = se2.jr(tau), se2.jr_inv(tau)
    assert np.allclose(J @ Ji, np.eye(3), atol=1e-10)
    eps = 1e-6
    for k in range(3):
        d = np.zeros(3); d[k] = eps
        num = se2.log(se2.between(se2.exp(tau), se2.exp(tau + d))) / eps
        assert np.allclose(num, J[:, :, k], atol=1e-5)


def test_residual_jacobians_finite_difference():
    g = make_grid(60, seed=1)
    x = se2.compose(g.x_gt, se2.exp(RNG.normal(size=(g.n, 3)) * 0.3))
    r = edge_residuals(g, x)
    Ai, Aj = _jacobians(g, x, r)
    res = lambda xi, xj: se2.log(se2.compose(se2.inverse(g.z), se2.between(xi, xj)))
    xi, xj = x[g.ei], x[g.ej]
    eps = 1e-6
    for k in range(3):
        d = np.zeros(3); d[k] = eps
        num_i = (res(se2.compose(xi, se2.exp(d)), xj) - r) / eps
        num_j = (res(xi, se2.compose(xj, se2.exp(d))) - r) / eps
        assert np.allclose(num_i, Ai[:, :, k], atol=1e-4)
        assert np.allclose(num_j, Aj[:, :, k], atol=1e-4)


def test_g2o_roundtrip():
    g = make_grid(80, seed=2)
    with tempfile.TemporaryDirectory() as d:
        p = os.path.join(d, "g.g2o")
        write_g2o(g, p)
        h = read_g2o(p)
    assert (h.ei == g.ei).all() and (h.ej == g.ej).all()
    assert np.allclose(h.z, g.z) and np.allclose(h.info, g.info, rtol=1e-8)
    assert (h.is_odom == g.is_odom).all()


def test_toro_parse():
    with tempfile.TemporaryDirectory() as d:
        p = os.path.join(d, "g.graph")
        with open(p, "w") as f:
            f.write("VERTEX2 0 0 0 0\nVERTEX2 1 1 0 0\n")
            f.write("EDGE2 0 1 1 0 0 11 12 22 33 13 23\n")
        h = read_g2o(p)
    assert np.allclose(h.info[0], [[11, 12, 13], [12, 22, 23], [13, 23, 33]])


def test_noise_free_recovery():
    g = make_grid(300, sigma_t=0.0, sigma_theta=0.0, seed=3)
    x0 = g.x_gt.copy()
    x0[1:] = se2.compose(g.x_gt[1:], se2.exp(RNG.normal(size=(g.n - 1, 3)) * 0.05))
    res = solve(g, x0=x0)
    assert res.converged and pose_close(res.x, g.x_gt, 1e-7)


def test_noisy_beats_odometry_and_keeps_gauge():
    g = make_grid(500, seed=4)
    res = solve(g)
    err = lambda x: np.sqrt(np.mean(np.sum((x[:, :2] - g.x_gt[:, :2]) ** 2, 1)))
    assert err(res.x) < 0.5 * err(g.x_init)
    assert pose_close(res.x[0], g.x_init[0], 1e-12)
    assert all(b <= a + 1e-9 for a, b in zip(res.cost_history, res.cost_history[1:]))


def test_zero_weight_equals_edge_removal():
    g = make_grid(300, seed=5)
    k = g.loop_closures[0]
    w = np.ones(g.m); w[k] = 0.0
    keep = np.ones(g.m, bool); keep[k] = False
    a = solve(g, w=w).x
    b = solve(g.select_edges(keep)).x
    assert pose_close(a, b, 1e-8)


def test_npz_roundtrip_keeps_labels():
    g = make_grid(50, seed=6)
    g = g.with_extra_edges([0], [40], [[1.0, 2.0, 0.5]], g.info[0], is_outlier=True)
    with tempfile.TemporaryDirectory() as d:
        p = os.path.join(d, "g.npz")
        g.save_npz(p)
        h = PoseGraph.load_npz(p)
    assert h.is_outlier[-1] and not h.is_outlier[:-1].any()
    assert np.allclose(h.x_gt, g.x_gt)


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for t in tests:
        t()
        print(f"PASS {t.__name__}")
    print(f"{len(tests)} tests passed")
