"""Incorrect loop-closure generation. Owner: Haroon.

Interface (agreed):
    add_random_outliers(graph, beta, L=None, info=None, seed=None) -> PoseGraph

Spec ([1], [2]): with m_in = number of correct loop closures, add
m_out = ceil(beta * m_in / (1 - beta)) edges between random vertex pairs (i, j),
|i - j| > 1, with measurement z = (dx, dy, dtheta), dtheta ~ U(-pi, pi),
(dx, dy) ~ U([-L, L]^2). Use graph.with_extra_edges(..., is_outlier=True) so the
ground-truth labels travel with the graph.
"""


def add_random_outliers(graph, beta, L=None, info=None, seed=None):
    raise NotImplementedError("Haroon: incorrect loop-closure generation")
