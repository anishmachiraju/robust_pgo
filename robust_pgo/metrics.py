"""Evaluation metrics and experiment harness. Owner: Anish.

Interfaces (agreed):
    ate(x_hat, x_ref) -> float          # RMSE of positions after best SE(2) alignment
    tpr_fpr(graph, w) -> (tpr, fpr)     # over loop closures; rejected = w == 0 ([1], App. 8)
    run_experiment(graph, betas, seeds, methods) -> results table
"""


def ate(x_hat, x_ref):
    raise NotImplementedError("Anish: ATE with SE(2) alignment")


def tpr_fpr(graph, w):
    raise NotImplementedError("Anish: TPR/FPR")
