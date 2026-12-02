"""SE(2) Lie group utilities, vectorized over leading axes.

Poses are stored as (x, y, theta). Tangent vectors are (rho_x, rho_y, theta),
with Exp/Log as in Sola, Deray, Atchuthan, "A micro Lie theory for state
estimation in robotics" (2018), Sec. on SE(2).
"""
import numpy as np

_SMALL = 1e-3  # below this |theta|, use Taylor series


def wrap(theta):
    """Wrap angle(s) to [-pi, pi)."""
    return (np.asarray(theta) + np.pi) % (2.0 * np.pi) - np.pi


def compose(a, b):
    """a (+) b for poses of shape (..., 3)."""
    a = np.asarray(a, float)
    b = np.asarray(b, float)
    c, s = np.cos(a[..., 2]), np.sin(a[..., 2])
    x = a[..., 0] + c * b[..., 0] - s * b[..., 1]
    y = a[..., 1] + s * b[..., 0] + c * b[..., 1]
    return np.stack([x, y, wrap(a[..., 2] + b[..., 2])], axis=-1)


def inverse(a):
    """a^{-1} for poses of shape (..., 3)."""
    a = np.asarray(a, float)
    c, s = np.cos(a[..., 2]), np.sin(a[..., 2])
    x = -(c * a[..., 0] + s * a[..., 1])
    y = -(-s * a[..., 0] + c * a[..., 1])
    return np.stack([x, y, wrap(-a[..., 2])], axis=-1)


def between(a, b):
    """a^{-1} (+) b: pose of b expressed in the frame of a."""
    return compose(inverse(a), b)


def _AB(th):
    """A = sin(th)/th, B = (1 - cos(th))/th, with series near 0."""
    th = np.asarray(th, float)
    small = np.abs(th) < _SMALL
    ts = np.where(small, 1.0, th)
    t2 = th * th
    A = np.where(small, 1.0 - t2 / 6.0 + t2 * t2 / 120.0, np.sin(ts) / ts)
    B = np.where(small, th / 2.0 - th * t2 / 24.0 + th * t2 * t2 / 720.0,
                 (1.0 - np.cos(ts)) / ts)
    return A, B


def exp(tau):
    """Exp: tangent (..., 3) -> pose (..., 3)."""
    tau = np.asarray(tau, float)
    r1, r2, th = tau[..., 0], tau[..., 1], tau[..., 2]
    A, B = _AB(th)
    return np.stack([A * r1 - B * r2, B * r1 + A * r2, wrap(th)], axis=-1)


def log(p):
    """Log: pose (..., 3) -> tangent (..., 3), theta in [-pi, pi)."""
    p = np.asarray(p, float)
    th = wrap(p[..., 2])
    A, B = _AB(th)
    d = A * A + B * B
    r1 = (A * p[..., 0] + B * p[..., 1]) / d
    r2 = (-B * p[..., 0] + A * p[..., 1]) / d
    return np.stack([r1, r2, th], axis=-1)


def _jr_parts(tau):
    tau = np.asarray(tau, float)
    r1, r2, th = tau[..., 0], tau[..., 1], tau[..., 2]
    A, B = _AB(th)
    small = np.abs(th) < _SMALL
    ts2 = np.where(small, 1.0, th * th)
    t2 = th * th
    c, s = np.cos(th), np.sin(th)
    v1 = np.where(small,
                  r1 * (th / 6.0 - th * t2 / 120.0) - r2 * (0.5 - t2 / 24.0),
                  (th * r1 - r2 + r2 * c - r1 * s) / ts2)
    v2 = np.where(small,
                  r1 * (0.5 - t2 / 24.0) + r2 * (th / 6.0 - th * t2 / 120.0),
                  (r1 + th * r2 - r1 * c - r2 * s) / ts2)
    return A, B, v1, v2


def jr(tau):
    """Right Jacobian J_r(tau), shape (..., 3, 3): Exp(tau + d) ~ Exp(tau) Exp(J_r d)."""
    A, B, v1, v2 = _jr_parts(tau)
    J = np.zeros(np.shape(A) + (3, 3))
    J[..., 0, 0], J[..., 0, 1], J[..., 0, 2] = A, B, v1
    J[..., 1, 0], J[..., 1, 1], J[..., 1, 2] = -B, A, v2
    J[..., 2, 2] = 1.0
    return J


def jr_inv(tau):
    """Closed-form inverse of the right Jacobian, shape (..., 3, 3)."""
    A, B, v1, v2 = _jr_parts(tau)
    d = A * A + B * B
    m00, m01, m10, m11 = A / d, -B / d, B / d, A / d   # inverse of [[A, B], [-B, A]]
    J = np.zeros(np.shape(A) + (3, 3))
    J[..., 0, 0], J[..., 0, 1] = m00, m01
    J[..., 1, 0], J[..., 1, 1] = m10, m11
    J[..., 0, 2] = -(m00 * v1 + m01 * v2)
    J[..., 1, 2] = -(m10 * v1 + m11 * v2)
    J[..., 2, 2] = 1.0
    return J


def adjoint(p):
    """Adjoint matrix Ad_p, shape (..., 3, 3), for tangent order (rho_x, rho_y, theta)."""
    p = np.asarray(p, float)
    c, s = np.cos(p[..., 2]), np.sin(p[..., 2])
    Ad = np.zeros(np.shape(c) + (3, 3))
    Ad[..., 0, 0], Ad[..., 0, 1], Ad[..., 0, 2] = c, -s, p[..., 1]
    Ad[..., 1, 0], Ad[..., 1, 1], Ad[..., 1, 2] = s, c, -p[..., 0]
    Ad[..., 2, 2] = 1.0
    return Ad
