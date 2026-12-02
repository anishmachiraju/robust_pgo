"""Synthetic grid world with exact ground truth (counterpart of the grid in [1])."""
import numpy as np

from . import se2
from .graph import PoseGraph

_DIRS = np.array([[1, 0], [0, 1], [-1, 0], [0, -1]])   # heading h * pi/2


def make_grid(n_poses=500, grid_size=10, sigma_t=0.05, sigma_theta=np.deg2rad(1.0),
              p_lc=0.5, min_gap=10, p_turn=0.4, seed=0):
    """Random walk on a bounded integer grid with odometry and loop closures.

    Each step turns (left/right with prob p_turn) and moves one cell forward,
    staying inside [0, grid_size-1]^2. Odometry is z = u Exp(eps); a revisit of a
    cell last seen at least `min_gap` steps earlier yields a loop closure with
    probability p_lc. eps ~ N(0, Sigma), Sigma = diag(st^2, st^2, sth^2), and every
    edge carries information Sigma^{-1}.
    """
    rng = np.random.default_rng(seed)
    cell = np.array([grid_size // 2, grid_size // 2])
    h = 0
    cells, heads = [cell.copy()], [h]
    for _ in range(n_poses - 1):
        r = rng.random()
        order = [0, 1, -1] if r >= p_turn else ([1, -1, 0] if r < p_turn / 2 else [-1, 1, 0])
        for dh in order + [2]:
            hn = (h + dh) % 4
            nxt = cell + _DIRS[hn]
            if np.all((nxt >= 0) & (nxt < grid_size)):
                break
        cell, h = nxt, hn
        cells.append(cell.copy())
        heads.append(h)
    cells = np.array(cells, float)
    x_gt = np.column_stack([cells, se2.wrap(np.array(heads) * np.pi / 2)])

    Sigma = np.diag([sigma_t ** 2, sigma_t ** 2, sigma_theta ** 2])
    L = np.sqrt(Sigma)                                     # diagonal, so sqrt is the Cholesky factor
    st, sth = max(sigma_t, 1e-3), max(sigma_theta, 1e-5)   # keep Omega finite in the noise-free case
    Omega = np.diag([st ** -2, st ** -2, sth ** -2])

    def noisy(rel):
        return se2.compose(rel, se2.exp(rng.standard_normal((len(rel), 3)) @ L.T))

    ei = list(range(n_poses - 1))
    ej = list(range(1, n_poses))
    last_seen = {}
    for k in range(n_poses):
        key = tuple(cells[k].astype(int))
        if key in last_seen and k - last_seen[key] >= min_gap and rng.random() < p_lc:
            ei.append(last_seen[key])
            ej.append(k)
        last_seen[key] = k
    ei, ej = np.array(ei), np.array(ej)
    z = noisy(se2.between(x_gt[ei], x_gt[ej]))
    m = len(ei)
    g = PoseGraph(x_gt[:1].repeat(n_poses, 0), ei, ej, z,
                  np.broadcast_to(Omega, (m, 3, 3)).copy(),
                  np.abs(ei - ej) == 1, np.zeros(m, bool), x_gt=x_gt,
                  name=f"grid{n_poses}_s{seed}",
                  meta=dict(sigma_t=sigma_t, sigma_theta=sigma_theta, grid_size=grid_size))
    g.x_init = g.odometry_init()
    return g
