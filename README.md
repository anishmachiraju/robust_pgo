# robust_pgo: outlier-robust 2D pose-graph optimization (EECE 5550, Team 1)

Least squares PGO vs GNC-TLS under increasing ratios of incorrect loop closures.

## Ownership
| Module | Owner | Status |
|---|---|---|
| `se2.py` SE(2) Exp/Log/Jacobians | Hannah | done, tested |
| `graph.py` `PoseGraph` (shared data structure) | Hannah | done, tested |
| `io.py` g2o + TORO reader, g2o writer | Hannah | done, tested |
| `synthetic.py` grid world with ground truth | Hannah | done, tested |
| `solver.py` weighted SE(2) Gauss-Newton (LS baseline) | Hannah | done, tested |
| `outliers.py` incorrect loop closures | Haroon | stub with spec |
| `gnc.py` GNC-TLS | Haroon | stub with spec |
| `metrics.py` ATE, TPR/FPR, harness | Anish | stub with spec |

## Interfaces everyone codes against
```python
from robust_pgo import PoseGraph, read_g2o, make_grid, solve, edge_errors

g = read_g2o("data/CSAIL.g2o")        # or make_grid(n_poses, ..., seed=s)
g.ei, g.ej, g.z, g.info               # edges; g.is_odom, g.is_outlier are boolean masks
g.loop_closures                       # indices of non-odometry edges
g2 = g.with_extra_edges(ei, ej, z, info, is_outlier=True)   # outlier injection

res = solve(g)                        # least squares baseline (all weights 1)
res = solve(g, w=w, x0=x_prev)        # GNC variable update (warm start)
e = edge_errors(g, res.x)             # whitened sqrt(r^T Omega r) per edge, for the GNC weight update
g.save_npz(path); PoseGraph.load_npz(path)   # keeps outlier labels + ground truth
```
Conventions: poses are `(x, y, theta)`; tangent vectors are `(rho_x, rho_y, theta)`;
residual `r = Log(z^-1 x_i^-1 x_j)`; vertex 0 is fixed. Odometry weights must stay 1.
Because `edge_errors` is already whitened, the TLS threshold is `c_bar = sqrt(chi2.ppf(0.99, 3)) = 3.3682` ([1], Sec. VII-C).

## Data
Both graphs are in `data/` (from lucacarlone.mit.edu/datasets) and load with `read_g2o`:

| File | Format | Poses | Edges | Odometry | Loop closures | LS iters / time | LS cost / dof |
|---|---|---|---|---|---|---|---|
| `CSAIL_P_toro.graph` | TORO | 1045 | 1172 | 1044 | 128 | 5 / 0.1 s | 39 / 384 |
| `input_INTEL_g2o.g2o` | g2o | 1228 | 1483 | 1227 | 256 | 21 / 0.3 s | 216 / 768 |

* The vertex values in both files equal the odometry composition, so `x_init` is the odometry guess used in [1].
* Reference solution for a real dataset: `reference_solution(g)` (least squares on the outlier-free graph).
* The information matrices are conservative (final cost well below its degrees of freedom), and at the
  reference solution every correct loop closure has whitened error below `c_bar = 3.3682`
  (max 1.16 on CSAIL, 2.47 on INTEL). So the TLS threshold from [1] will not reject correct closures here.

## Run
```
python -m tests.test_core            # 10 tests (SE(2) identities, Jacobians vs finite differences, IO, solver)
python scripts/demo_baseline.py      # synthetic grid, writes baseline_<name>.png
python scripts/demo_baseline.py data/CSAIL_P_toro.graph
```

## Notes for the harness
* Least squares on graphs with thousands of random edges crawls (fill-in makes each factorization
  ~0.3 to 1 s). Cap it, e.g. `solve(g, max_iters=30)`, at high beta.
* Zero-weight edges are dropped from the linear system, so GNC's late iterations are fast.
