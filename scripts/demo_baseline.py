"""Baseline demo: least squares PGO on a synthetic grid or a g2o/TORO file.

  python scripts/demo_baseline.py                 # synthetic grid
  python scripts/demo_baseline.py data/CSAIL.g2o  # real dataset
"""
import sys
import time
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, ".")
from robust_pgo import make_grid, read_g2o, solve


def rms(x, ref):
    return float(np.sqrt(np.mean(np.sum((x[:, :2] - ref[:, :2]) ** 2, 1))))


def main():
    g = read_g2o(sys.argv[1]) if len(sys.argv) > 1 else make_grid(800, grid_size=12, seed=0)
    x0 = g.odometry_init()
    t = time.time()
    res = solve(g)
    dt = time.time() - t
    print(f"{g.name}: n={g.n}  m={g.m}  loop closures={g.loop_closures.size}")
    print(f"least squares: {res.iterations} iters, {dt:.2f}s, cost {res.cost_history[0]:.3g} -> {res.cost:.3g}")
    if g.x_gt is not None:   # vertex 0 is anchored at ground truth, so no alignment needed
        print(f"RMS position error: odometry {rms(x0, g.x_gt):.3f}, least squares {rms(res.x, g.x_gt):.3f}")

    fig, ax = plt.subplots(1, 2, figsize=(11, 5), sharex=True, sharey=True)
    lc = g.loop_closures
    for a, x, title in ((ax[0], x0, "Odometry initialization"), (ax[1], res.x, "Least squares PGO")):
        if g.x_gt is not None:
            a.plot(g.x_gt[:, 0], g.x_gt[:, 1], color="0.75", lw=3, label="ground truth")
        segs = np.stack([x[g.ei[lc], :2], x[g.ej[lc], :2]], 1)
        for s in segs:
            a.plot(s[:, 0], s[:, 1], color="#1D9E75", lw=0.4, alpha=0.5)
        a.plot(x[:, 0], x[:, 1], color="#534AB7", lw=1.0, label="estimate")
        a.set_title(title); a.set_aspect("equal"); a.grid(alpha=0.3)
    ax[0].legend(loc="upper left", fontsize=8)
    fig.suptitle(f"{g.name}: loop closures in green", fontsize=10)
    fig.tight_layout()
    out = f"baseline_{g.name}.png"
    fig.savefig(out, dpi=140)
    print("saved", out)


if __name__ == "__main__":
    main()
