"""Read/write 2D pose graphs.

Supported input formats (one vertex/edge per line, other lines ignored):
  g2o : VERTEX_SE2 id x y th
        EDGE_SE2   i j dx dy dth I11 I12 I13 I22 I23 I33
  TORO: VERTEX2    id x y th
        EDGE2      i j dx dy dth I11 I12 I22 I33 I13 I23
Vertex ids are remapped to 0..n-1 in sorted order.
"""
import os
import numpy as np

from .graph import PoseGraph


def _info_g2o(v):
    I11, I12, I13, I22, I23, I33 = v
    return np.array([[I11, I12, I13], [I12, I22, I23], [I13, I23, I33]])


def _info_toro(v):
    I11, I12, I22, I33, I13, I23 = v
    return np.array([[I11, I12, I13], [I12, I22, I23], [I13, I23, I33]])


def read_g2o(path, name=None):
    verts, edges = {}, []
    with open(path) as f:
        for line in f:
            t = line.split()
            if not t:
                continue
            tag = t[0]
            if tag in ("VERTEX_SE2", "VERTEX2"):
                verts[int(t[1])] = [float(v) for v in t[2:5]]
            elif tag in ("EDGE_SE2", "EDGE2"):
                vals = [float(v) for v in t[3:12]]
                info = _info_g2o(vals[3:9]) if tag == "EDGE_SE2" else _info_toro(vals[3:9])
                edges.append((int(t[1]), int(t[2]), vals[0:3], info))
    if not edges:
        raise ValueError(f"no EDGE_SE2/EDGE2 lines found in {path}")
    ids = sorted(set(verts) | {e[0] for e in edges} | {e[1] for e in edges})
    idx = {v: k for k, v in enumerate(ids)}
    x_init = np.array([verts.get(v, [0.0, 0.0, 0.0]) for v in ids], float)
    ei = np.array([idx[e[0]] for e in edges], int)
    ej = np.array([idx[e[1]] for e in edges], int)
    z = np.array([e[2] for e in edges], float)
    info = np.array([e[3] for e in edges], float)
    is_odom = np.abs(ei - ej) == 1
    g = PoseGraph(x_init, ei, ej, z, info, is_odom, np.zeros(len(edges), bool),
                  name=name or os.path.splitext(os.path.basename(path))[0])
    if len(verts) < len(ids):          # missing vertex values: use odometry
        g.x_init = g.odometry_init()
    return g


def write_g2o(graph, path, x=None):
    """Write in g2o format. Outlier labels are not part of g2o; use save_npz to keep them."""
    x = graph.x_init if x is None else x
    with open(path, "w") as f:
        for k, (px, py, pt) in enumerate(x):
            f.write(f"VERTEX_SE2 {k} {px:.9g} {py:.9g} {pt:.9g}\n")
        for a, b, zz, I in zip(graph.ei, graph.ej, graph.z, graph.info):
            f.write(f"EDGE_SE2 {a} {b} {zz[0]:.9g} {zz[1]:.9g} {zz[2]:.9g} "
                    f"{I[0,0]:.9g} {I[0,1]:.9g} {I[0,2]:.9g} {I[1,1]:.9g} {I[1,2]:.9g} {I[2,2]:.9g}\n")
