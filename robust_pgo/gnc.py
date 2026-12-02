"""GNC-TLS for robust PGO. Owner: Haroon.

Interface (agreed):
    gnc_tls(graph, c_bar=3.3682, mu_factor=1.4, max_iters=1000, x0=None)
        -> (x, w, info_dict)

Spec ([1] Alg. 2, [2] Prop. 4 and Rem. 5):
  * odometry edges keep w = 1; loop closures start at w = 1
  * variable update : solver.solve(graph, w=w, x0=x_prev)
  * errors          : solver.edge_errors(graph, x)   (already whitened)
  * weight update   : closed form in mu, c_bar
  * mu_0 = c^2 / (2 max e^2 - c^2), mu <- mu_factor * mu, stop when w is binary
c_bar = sqrt(chi2.ppf(0.99, 3)) = 3.3682 for 2D PGO ([1], Sec. VII-C).
"""


def gnc_tls(graph, c_bar=3.3682, mu_factor=1.4, max_iters=1000, x0=None):
    raise NotImplementedError("Haroon: GNC-TLS")
