"""Outlier-robust 2D pose-graph optimization (EECE 5550, Team 1).

Owners
  se2, graph, io, synthetic, solver : Hannah
  outliers, gnc                      : Haroon
  metrics, harness                   : Anish
"""
from . import se2
from .graph import PoseGraph
from .io import read_g2o, write_g2o
from .synthetic import make_grid
from .solver import solve, edge_errors, edge_residuals, cost, reference_solution, SolveResult
