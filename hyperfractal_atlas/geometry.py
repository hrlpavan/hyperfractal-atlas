"""Exact Riemannian differential geometry on constant-negative-curvature manifolds.

Implements the Poincaré ball model B^d_c = {x in R^d : c * ||x||^2 < 1} of
constant sectional curvature K = -c (c > 0) and its global isometry to the
Lorentz (Minkowski) hyperboloid H^d_c = {z in R^{d+1} : <z, z>_L = -1/c, z_0 > 0}.

All operations are vectorized in NumPy with explicit boundary projection and
numerical guards to prevent NaN/Inf blowup as ||x|| -> 1/sqrt(c).
"""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np

EPS = 1e-12
MAX_ARTANH_ARG = 1.0 - 1e-7


def _artanh(x: np.ndarray) -> np.ndarray:
    """Numerically guarded inverse hyperbolic tangent."""
    return np.arctanh(np.clip(x, -MAX_ARTANH_ARG, MAX_ARTANH_ARG))


@dataclass(frozen=True)
class PoincareBall:
    """Poincaré ball manifold B^d_c with constant sectional curvature -c."""

    c: float = 1.0
    boundary_eps: float = 1e-5

    def __post_init__(self) -> None:
        if self.c <= 0.0:
            raise ValueError(f"Curvature parameter c must be > 0, got {self.c}")
        if not (0.0 < self.boundary_eps < 0.1):
            raise ValueError(f"boundary_eps must be in (0, 0.1), got {self.boundary_eps}")

    @property
    def max_norm(self) -> float:
        return (1.0 - self.boundary_eps) / np.sqrt(self.c)

    def project(self, x: np.ndarray) -> np.ndarray:
        """Project points onto the open ball {||x|| <= (1 - eps)/sqrt(c)}."""
        x = np.asarray(x, dtype=np.float64)
        norm = np.linalg.norm(x, axis=-1, keepdims=True)
        max_n = self.max_norm
        scale = np.where(norm > max_n, max_n / np.maximum(norm, EPS), 1.0)
        return x * scale

    def conformal_factor(self, x: np.ndarray) -> np.ndarray:
        """Conformal factor lambda_x^c = 2 / (1 - c * ||x||^2)."""
        x = self.project(x)
        sq_norm = np.sum(x * x, axis=-1, keepdims=True)
        return 2.0 / np.maximum(1.0 - self.c * sq_norm, EPS)

    def mobius_add(self, u: np.ndarray, v: np.ndarray) -> np.ndarray:
        """Möbius gyrovector addition u (+) _c v on B^d_c.

        Formula (Ungar 2001, Ganea et al. 2018):
            u (+) _c v = ((1 + 2c<u,v> + c||v||^2) u + (1 - c||u||^2) v)
                         / (1 + 2c<u,v> + c^2 ||u||^2 ||v||^2)
        """
        u = self.project(u)
        v = self.project(v)
        u2 = np.sum(u * u, axis=-1, keepdims=True)
        v2 = np.sum(v * v, axis=-1, keepdims=True)
        uv = np.sum(u * v, axis=-1, keepdims=True)
        num = (1.0 + 2.0 * self.c * uv + self.c * v2) * u + (1.0 - self.c * u2) * v
        denom = 1.0 + 2.0 * self.c * uv + (self.c ** 2) * u2 * v2
        return self.project(num / np.maximum(denom, EPS))

    def mobius_scalar_mul(self, r: float | np.ndarray, x: np.ndarray) -> np.ndarray:
        """Möbius scalar multiplication r (x)_c x = (1/sqrt(c)) tanh(r artanh(sqrt(c)||x||)) x/||x||."""
        x = self.project(x)
        sqrt_c = np.sqrt(self.c)
        norm = np.linalg.norm(x, axis=-1, keepdims=True)
        direction = x / np.maximum(norm, EPS)
        scaled = np.tanh(r * _artanh(sqrt_c * norm)) / sqrt_c
        return self.project(np.where(norm < EPS, 0.0, scaled * direction))

    def distance(self, u: np.ndarray, v: np.ndarray) -> np.ndarray:
        """Exact geodesic distance d_c(u, v) = (2/sqrt(c)) artanh(sqrt(c) ||-u (+)_c v||)."""
        diff = self.mobius_add(-np.asarray(u, dtype=np.float64), v)
        sqrt_c = np.sqrt(self.c)
        norm = np.linalg.norm(diff, axis=-1)
        return (2.0 / sqrt_c) * _artanh(sqrt_c * norm)

    def pairwise_distances(self, x: np.ndarray) -> np.ndarray:
        """Exact O(N^2 d) pairwise geodesic distance matrix on B^d_c.

        Uses the closed-form arcosh identity for better throughput and stability:
            d_c(u, v) = (1/sqrt(c)) arcosh(1 + 2c ||u - v||^2 / ((1 - c||u||^2)(1 - c||v||^2)))
        """
        x = self.project(x)
        sq = np.sum(x * x, axis=-1, keepdims=True)
        diff_sq = np.maximum(sq + sq.T - 2.0 * (x @ x.T), 0.0)
        denom = np.maximum((1.0 - self.c * sq) * (1.0 - self.c * sq.T), EPS)
        arg = 1.0 + 2.0 * self.c * diff_sq / denom
        return np.arccosh(np.maximum(arg, 1.0)) / np.sqrt(self.c)

    def exp_map(self, x: np.ndarray, v: np.ndarray) -> np.ndarray:
        """Riemannian exponential map exp_x^c(v): T_x B^d_c -> B^d_c."""
        x = self.project(x)
        v = np.asarray(v, dtype=np.float64)
        sqrt_c = np.sqrt(self.c)
        v_norm = np.linalg.norm(v, axis=-1, keepdims=True)
        lam = self.conformal_factor(x)
        direction = v / np.maximum(v_norm, EPS)
        second = np.tanh(0.5 * sqrt_c * lam * v_norm) / sqrt_c * direction
        second = np.where(v_norm < EPS, 0.0, second)
        return self.mobius_add(x, second)

    def exp_map0(self, v: np.ndarray) -> np.ndarray:
        """Exponential map at the origin: exp_0^c(v) = tanh(sqrt(c)||v||) v / (sqrt(c)||v||)."""
        v = np.asarray(v, dtype=np.float64)
        sqrt_c = np.sqrt(self.c)
        v_norm = np.linalg.norm(v, axis=-1, keepdims=True)
        out = np.tanh(sqrt_c * v_norm) / np.maximum(sqrt_c * v_norm, EPS) * v
        return self.project(np.where(v_norm < EPS, 0.0, out))

    def log_map(self, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        """Riemannian logarithmic map log_x^c(y): B^d_c -> T_x B^d_c."""
        x = self.project(x)
        y = self.project(y)
        sqrt_c = np.sqrt(self.c)
        diff = self.mobius_add(-x, y)
        d_norm = np.linalg.norm(diff, axis=-1, keepdims=True)
        lam = self.conformal_factor(x)
        scale = (2.0 / np.maximum(sqrt_c * lam, EPS)) * _artanh(sqrt_c * d_norm)
        out = scale * (diff / np.maximum(d_norm, EPS))
        return np.where(d_norm < EPS, 0.0, out)

    def log_map0(self, y: np.ndarray) -> np.ndarray:
        """Logarithmic map at the origin: log_0^c(y) = artanh(sqrt(c)||y||) y / (sqrt(c)||y||)."""
        y = self.project(y)
        sqrt_c = np.sqrt(self.c)
        norm = np.linalg.norm(y, axis=-1, keepdims=True)
        out = _artanh(sqrt_c * norm) / np.maximum(sqrt_c * norm, EPS) * y
        return np.where(norm < EPS, 0.0, out)

    def parallel_transport(self, x: np.ndarray, y: np.ndarray, v: np.ndarray) -> np.ndarray:
        """Exact parallel transport P_{x -> y}^c(v) along the geodesic from x to y.

        Uses the gyration identity on B^d_c:
            P_{x -> y}^c(v) = (lambda_x^c / lambda_y^c) * gyr[y, -x] v
        where gyr[a, b]v = -(a (+)_c b) (+)_c (a (+)_c (b (+)_c v)) for small v,
        computed exactly via the differential of Möbius translation (closed form).
        """
        x = self.project(x)
        y = self.project(y)
        v = np.asarray(v, dtype=np.float64)
        # Closed-form gyration operator (Ungar 2001):
        # gyr[u, w]v = v + 2 * (A*u + B*w) / D
        u = y
        w = -x
        u2 = np.sum(u * u, axis=-1, keepdims=True)
        w2 = np.sum(w * w, axis=-1, keepdims=True)
        uw = np.sum(u * w, axis=-1, keepdims=True)
        uv = np.sum(u * v, axis=-1, keepdims=True)
        wv = np.sum(w * v, axis=-1, keepdims=True)
        A = -self.c * wv * (self.c * u2) + self.c * uv + 2.0 * (self.c ** 2) * uw * wv
        B = -self.c * wv * (self.c * w2) - self.c * wv
        # Exact standard gyration coefficients:
        c = self.c
        a_coef = -c * c * uv * w2 + c * wv + 2.0 * c * c * uw * wv
        b_coef = -c * c * wv * u2 - c * uv
        denom = 1.0 + 2.0 * c * uw + c * c * u2 * w2
        gyr = v + 2.0 * (a_coef * u + b_coef * w) / np.maximum(denom, EPS)
        ratio = self.conformal_factor(x) / np.maximum(self.conformal_factor(y), EPS)
        return ratio * gyr

    def riemannian_gradient(self, x: np.ndarray, euc_grad: np.ndarray) -> np.ndarray:
        """Convert Euclidean gradient to Riemannian gradient on B^d_c: g_R = (1/lambda_x^2) g_E."""
        lam = self.conformal_factor(x)
        return euc_grad / np.maximum(lam * lam, EPS)

    def riemannian_sgd_step(
        self, x: np.ndarray, euc_grad: np.ndarray, lr: float
    ) -> np.ndarray:
        """Single Riemannian SGD retraction step x_{t+1} = exp_x^c(-lr * g_R)."""
        r_grad = self.riemannian_gradient(x, euc_grad)
        return self.exp_map(x, -lr * r_grad)

    def poincare_distance_grad(
        self, u: np.ndarray, v: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Exact Euclidean gradients of d_c(u, v) w.r.t. u and v.

        Returns (dist, grad_u, grad_v) where grad_u, grad_v are Euclidean gradients
        ready to be scaled by the conformal metric tensor 1 / lambda^2.
        """
        u = self.project(u)
        v = self.project(v)
        c = self.c
        u2 = np.sum(u * u, axis=-1, keepdims=True)
        v2 = np.sum(v * v, axis=-1, keepdims=True)
        diff = u - v
        diff2 = np.sum(diff * diff, axis=-1, keepdims=True)
        alpha = np.maximum(1.0 - c * u2, EPS)
        beta = np.maximum(1.0 - c * v2, EPS)
        gamma = np.maximum(1.0 + 2.0 * c * diff2 / (alpha * beta), 1.0 + 1e-12)
        dist = np.arccosh(gamma) / np.sqrt(c)
        # d/d(gamma) arccosh(gamma)/sqrt(c) = 1 / (sqrt(c) * sqrt(gamma^2 - 1))
        d_dgamma = 1.0 / (np.sqrt(c) * np.sqrt(np.maximum(gamma * gamma - 1.0, EPS)))
        coef = (4.0 * np.sqrt(c)) / (beta * np.sqrt(np.maximum(gamma * gamma - 1.0, EPS)))
        grad_u = (coef / alpha) * (
            (v2 - 2.0 * np.sum(u * v, axis=-1, keepdims=True) + 1.0 / c) / alpha * u - v
        )
        grad_v = (4.0 * np.sqrt(c) / (alpha * beta * np.sqrt(np.maximum(gamma * gamma - 1.0, EPS)))) * (
            (u2 - 2.0 * np.sum(u * v, axis=-1, keepdims=True) + 1.0 / c) / beta * v - u
        )
        # Zero out gradient on coinciding points to prevent NaN.
        close = (diff2 < EPS).astype(np.float64)
        grad_u = grad_u * (1.0 - close)
        grad_v = grad_v * (1.0 - close)
        return np.squeeze(dist, axis=-1), grad_u, grad_v

    def hyperbolic_volume_ratio(self, r: float, d: int) -> float:
        """Ratio of hyperbolic ball volume density to Euclidean ball volume density at radius r.

        In dimension d with curvature -c, surface area element scales as:
            (sinh(sqrt(c) * r) / sqrt(c))^(d-1)  vs  r^(d-1).
        """
        if r <= 0.0:
            return 1.0
        sqrt_c = np.sqrt(self.c)
        return float((np.sinh(sqrt_c * r) / (sqrt_c * r)) ** (d - 1))


def poincare_to_lorentz(x: np.ndarray, c: float = 1.0) -> np.ndarray:
    """Global isometry from Poincaré ball B^d_c to Lorentz hyperboloid H^d_c.

    Maps x in B^d_c to z = (z_0, z_{1:d}) with <z, z>_L = -z_0^2 + ||z_{1:d}||^2 = -1/c.
    """
    x = np.asarray(x, dtype=np.float64)
    sq = np.sum(x * x, axis=-1, keepdims=True)
    denom = np.maximum(1.0 - c * sq, EPS)
    z0 = (1.0 + c * sq) / (np.sqrt(c) * denom)
    z_rest = (2.0 * x) / denom
    return np.concatenate([z0, z_rest], axis=-1)


def lorentz_to_poincare(z: np.ndarray, c: float = 1.0) -> np.ndarray:
    """Inverse global isometry from Lorentz hyperboloid H^d_c to Poincaré ball B^d_c."""
    z = np.asarray(z, dtype=np.float64)
    z0 = z[..., :1]
    z_rest = z[..., 1:]
    denom = np.maximum(1.0 + np.sqrt(c) * z0, EPS)
    return z_rest / denom


def lorentz_distance(z1: np.ndarray, z2: np.ndarray, c: float = 1.0) -> np.ndarray:
    """Exact geodesic distance on the Lorentz hyperboloid H^d_c."""
    z1 = np.asarray(z1, dtype=np.float64)
    z2 = np.asarray(z2, dtype=np.float64)
    inner = -z1[..., 0] * z2[..., 0] + np.sum(z1[..., 1:] * z2[..., 1:], axis=-1)
    return np.arccosh(np.maximum(-c * inner, 1.0)) / np.sqrt(c)
