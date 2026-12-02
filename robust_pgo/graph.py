"""Pose-graph data structure shared by every module (team interface)."""
from dataclasses import dataclass, field, replace
from typing import Optional
import numpy as np

from . import se2


@dataclass
class PoseGraph:
    """2D pose graph. Vertex 0 is held fixed by the solver (gauge).

    x_init     (n, 3)    initial vertex values from the file / generator
    ei, ej     (m,)      edge endpoints (0-based vertex indices)
    z          (m, 3)    relative-pose measurement (dx, dy, dtheta) of j in frame i
    info       (m, 3, 3) information matrix Omega_ij
    is_odom    (m,)      True when |i - j| == 1 (odometry, always trusted)
    is_outlier (m,)      ground-truth label; False for every original edge
    x_gt       (n, 3)    ground truth when known (synthetic), else None
    """
    x_init: np.ndarray
    ei: np.ndarray
    ej: np.ndarray
    z: np.ndarray
    info: np.ndarray
    is_odom: np.ndarray
    is_outlier: np.ndarray
    x_gt: Optional[np.ndarray] = None
    name: str = "graph"
    meta: dict = field(default_factory=dict)

    @property
    def n(self):
        return self.x_init.shape[0]

    @property
    def m(self):
        return self.ei.shape[0]

    @property
    def loop_closures(self):
        """Indices of loop-closure edges (everything that is not odometry)."""
        return np.flatnonzero(~self.is_odom)

    def copy(self):
        return replace(
            self,
            x_init=self.x_init.copy(), ei=self.ei.copy(), ej=self.ej.copy(),
            z=self.z.copy(), info=self.info.copy(), is_odom=self.is_odom.copy(),
            is_outlier=self.is_outlier.copy(),
            x_gt=None if self.x_gt is None else self.x_gt.copy(),
            meta=dict(self.meta))

    def with_extra_edges(self, ei, ej, z, info, is_outlier=True):
        """Return a new graph with extra edges appended (used for outlier injection)."""
        ei = np.asarray(ei, int)
        ej = np.asarray(ej, int)
        k = ei.shape[0]
        z = np.asarray(z, float).reshape(k, 3)
        info = np.asarray(info, float)
        if info.shape == (3, 3):
            info = np.broadcast_to(info, (k, 3, 3))
        g = self.copy()
        g.ei = np.concatenate([self.ei, ei])
        g.ej = np.concatenate([self.ej, ej])
        g.z = np.concatenate([self.z, z])
        g.info = np.concatenate([self.info, info])
        g.is_odom = np.concatenate([self.is_odom, np.abs(ei - ej) == 1])
        g.is_outlier = np.concatenate([self.is_outlier, np.full(k, bool(is_outlier))])
        return g

    def select_edges(self, mask):
        """Return a new graph keeping only edges where mask is True."""
        mask = np.asarray(mask, bool)
        g = self.copy()
        for attr in ("ei", "ej", "z", "info", "is_odom", "is_outlier"):
            setattr(g, attr, getattr(self, attr)[mask])
        return g

    def odometry_init(self):
        """Compose the odometry chain from x_init[0]. Raises if the chain is broken."""
        step = {}
        for k in np.flatnonzero(self.is_odom):
            a, b = int(self.ei[k]), int(self.ej[k])
            lo = min(a, b)
            if lo in step:
                continue
            step[lo] = self.z[k] if b == a + 1 else se2.inverse(self.z[k])
        x = np.zeros((self.n, 3))
        x[0] = self.x_init[0]
        for k in range(self.n - 1):
            if k not in step:
                raise ValueError(f"odometry chain broken between vertices {k} and {k + 1}")
            x[k + 1] = se2.compose(x[k], step[k])
        return x

    def save_npz(self, path):
        """Lossless save, including outlier labels and ground truth."""
        np.savez(path, x_init=self.x_init, ei=self.ei, ej=self.ej, z=self.z,
                 info=self.info, is_odom=self.is_odom, is_outlier=self.is_outlier,
                 x_gt=np.empty((0, 3)) if self.x_gt is None else self.x_gt,
                 name=np.array(self.name))

    @staticmethod
    def load_npz(path):
        d = np.load(path)
        x_gt = d["x_gt"] if d["x_gt"].shape[0] else None
        return PoseGraph(d["x_init"], d["ei"], d["ej"], d["z"], d["info"],
                         d["is_odom"], d["is_outlier"], x_gt, str(d["name"]))
