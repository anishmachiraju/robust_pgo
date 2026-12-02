"""Weighted SE(2) pose-graph optimization (Gauss-Newton with backtracking line search).

Problem:  min_x  sum_e  w_e * r_e(x)^T Omega_e r_e(x),
          r_e(x) = Log( z_e^{-1} x_i^{-1} x_j ),   retraction x_k <- x_k Exp(delta_k).
w = 1 everywhere is conventional least squares PGO; GNC-TLS calls `solve` with
its weights as the variable update. Vertex 0 is fixed (gauge).
"""
from dataclasses import dataclass, field
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

from . import se2


@dataclass
class SolveResult:
    x: np.ndarray
    cost: float
    iterations: int
    converged: bool
    cost_history: list = field(default_factory=list)


def edge_residuals(graph, x):
    """r_e for every edge, shape (m, 3)."""
    E = se2.compose(se2.inverse(graph.z), se2.between(x[graph.ei], x[graph.ej]))
    return se2.log(E)


def edge_errors(graph, x):
    """Whitened error e_ij = sqrt(r^T Omega r), shape (m,). Input to the GNC weight update."""
    r = edge_residuals(graph, x)
    return np.sqrt(np.maximum(np.einsum("ma,mab,mb->m", r, graph.info, r), 0.0))


def cost(graph, x, w=None):
    e2 = edge_errors(graph, x) ** 2
    return float(np.sum(e2 if w is None else w * e2))


def _jacobians(graph, x, r, idx=slice(None)):
    Jinv = se2.jr_inv(r)
    Aj = Jinv
    Ai = -Jinv @ se2.adjoint(se2.between(x[graph.ej[idx]], x[graph.ei[idx]]))
    return Ai, Aj


def _assemble(graph, x, w):
    act = np.flatnonzero(w > 0)                  # zero-weight edges add nothing (and no fill-in)
    ei, ej, Om, wa = graph.ei[act], graph.ej[act], graph.info[act], w[act]
    r = se2.log(se2.compose(se2.inverse(graph.z[act]), se2.between(x[ei], x[ej])))
    Ai, Aj = _jacobians(graph, x, r, act)
    W = wa[:, None, None]
    AiT, AjT = np.swapaxes(Ai, 1, 2), np.swapaxes(Aj, 1, 2)
    Hii = W * (AiT @ Om @ Ai)
    Hij = W * (AiT @ Om @ Aj)
    Hjj = W * (AjT @ Om @ Aj)
    Or = np.einsum("mab,mb->ma", Om, r)
    gi = wa[:, None] * np.einsum("mba,mb->ma", Ai, Or)
    gj = wa[:, None] * np.einsum("mba,mb->ma", Aj, Or)
    c = float(np.sum(wa * np.einsum("ma,ma->m", r, Or)))

    nv = graph.n - 1
    bi, bj = ei - 1, ej - 1                      # block index; -1 means fixed vertex 0
    rows, cols, vals = [], [], []
    ar = np.arange(3)
    for B, rb, cb in ((Hii, bi, bi), (Hjj, bj, bj), (Hij, bi, bj), (np.swapaxes(Hij, 1, 2), bj, bi)):
        mk = (rb >= 0) & (cb >= 0)
        R = (3 * rb[mk])[:, None, None] + ar[None, :, None]
        C = (3 * cb[mk])[:, None, None] + ar[None, None, :]
        R, C = np.broadcast_arrays(R, C)
        rows.append(R.ravel()); cols.append(C.ravel()); vals.append(B[mk].ravel())
    H = sp.coo_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
                      shape=(3 * nv, 3 * nv)).tocsc()
    g = np.zeros((nv, 3))
    np.add.at(g, bi[bi >= 0], gi[bi >= 0])
    np.add.at(g, bj[bj >= 0], gj[bj >= 0])
    return H, g.ravel(), c


def _retract(x, delta):
    xn = x.copy()
    xn[1:] = se2.compose(x[1:], se2.exp(delta.reshape(-1, 3)))
    return xn


def _solve_spd(H, rhs):
    lu = spla.splu(H, permc_spec="MMD_AT_PLUS_A", options={"SymmetricMode": True})
    return lu.solve(rhs)


def solve(graph, w=None, x0=None, max_iters=100, rel_tol=1e-8, step_tol=1e-9):
    """Minimize the weighted PGO cost. Returns SolveResult.

    w  : (m,) nonnegative edge weights, default all ones (least squares).
    x0 : (n, 3) initial guess, default odometry composition. Warm-start this
         from the previous estimate when calling inside GNC.
    One sparse factorization per iteration; if the full Gauss-Newton step raises
    the cost, the step is halved (backtracking) until the cost decreases.
    """
    w = np.ones(graph.m) if w is None else np.asarray(w, float)
    if w.shape != (graph.m,) or np.any(w < 0):
        raise ValueError("w must be a nonnegative array of length graph.m")
    x = graph.odometry_init() if x0 is None else np.array(x0, float)
    H, g, c = _assemble(graph, x, w)
    hist, converged, it = [c], False, 0
    for it in range(1, max_iters + 1):
        delta = _solve_spd(H, -g)
        alpha, accepted = 1.0, False
        for _ in range(30):
            xn = _retract(x, alpha * delta)
            cn = cost(graph, xn, w)
            if np.isfinite(cn) and cn <= c:
                accepted = True
                break
            alpha *= 0.5
        if not accepted:                     # no descent left along the GN direction
            converged = True
            break
        rel = (c - cn) / max(c, 1e-300)
        step = alpha * (float(np.max(np.abs(delta))) if delta.size else 0.0)
        x = xn
        H, g, c = _assemble(graph, x, w)
        hist.append(c)
        if rel < rel_tol or step < step_tol:
            converged = True
            break
    return SolveResult(x=x, cost=c, iterations=it, converged=converged, cost_history=hist)


def reference_solution(graph, **kw):
    """Least squares solution of the graph with labeled outliers removed (reference x* for real datasets)."""
    return solve(graph.select_edges(~graph.is_outlier), **kw).x
