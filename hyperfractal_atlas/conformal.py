"""Distribution-free Split Conformal Prediction & statistical inference.

Provides finite-sample calibrated "NOT IN MEMORY" abstention guarantees:
    P(in_memory_score(X_test) <= q_hat) >= 1 - alpha
without any parametric assumption on the embedding distribution, directly
addressing the "calibrated absence" open problem in Irys Latent-Space-Reasoning.

Also includes non-parametric percentile bootstrap 95% CIs and exact paired
sign-flip permutation tests for causal ablation comparisons.
"""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np


@dataclass(frozen=True)
class ConformalReport:
    """Empirical coverage & abstention verification at nominal miscoverage alpha."""

    alpha: float
    nominal_coverage: float
    quantile_threshold: float
    empirical_coverage_in_memory: float
    abstention_rate_in_memory: float
    rejection_rate_absent: float
    n_cal: int
    n_test_in: int
    n_test_out: int


class ConformalAbstainer:
    """Split Conformal Prediction calibrator on geodesic distance nonconformity scores.

    Given calibration distances s_1, ..., s_n (from known in-memory queries to their
    true nearest memory anchor on B^d_c), sets the finite-sample quantile:
        q_hat = s_{(k)},   k = ceil((n + 1) * (1 - alpha)).

    Under exchangeability, any future in-memory query satisfies:
        P(d_c(q, anchor) <= q_hat) >= 1 - alpha.
    Queries with min_j d_c(q, anchor_j) > q_hat return calibrated "NOT_IN_MEMORY".
    """

    def __init__(self, alpha: float = 0.10) -> None:
        if not (0.0 < alpha < 1.0):
            raise ValueError(f"alpha must be in (0, 1), got {alpha}")
        self.alpha = float(alpha)
        self.cal_scores_: np.ndarray | None = None
        self.threshold_: float | None = None

    def fit(self, calibration_scores: np.ndarray) -> "ConformalAbstainer":
        scores = np.sort(np.asarray(calibration_scores, dtype=np.float64).ravel())
        n = len(scores)
        if n == 0:
            raise ValueError("calibration_scores must be non-empty")
        k = int(np.ceil((n + 1) * (1.0 - self.alpha)))
        k = min(max(k, 1), n)
        self.cal_scores_ = scores
        self.threshold_ = float(scores[k - 1])
        return self

    def p_value(self, score: float) -> float:
        """Exact conformal p-value: fraction of calibration scores >= observed score."""
        if self.cal_scores_ is None:
            raise RuntimeError("ConformalAbstainer must be fitted before calling p_value")
        n = len(self.cal_scores_)
        count = int(np.sum(self.cal_scores_ >= float(score)))
        return (count + 1) / (n + 1)

    def predict_in_memory(self, query_scores: np.ndarray) -> np.ndarray:
        """Return boolean mask: True if certified in-memory, False if abstained ('NOT IN MEMORY')."""
        if self.threshold_ is None:
            raise RuntimeError("ConformalAbstainer must be fitted before calling predict_in_memory")
        s = np.asarray(query_scores, dtype=np.float64)
        return s <= self.threshold_

    def evaluate(
        self, in_memory_test_scores: np.ndarray, absent_test_scores: np.ndarray
    ) -> ConformalReport:
        """Evaluate empirical coverage on held-out in-memory and absent queries."""
        if self.cal_scores_ is None or self.threshold_ is None:
            raise RuntimeError("ConformalAbstainer must be fitted before evaluate()")
        in_mask = self.predict_in_memory(in_memory_test_scores)
        out_mask = self.predict_in_memory(absent_test_scores)
        emp_cov = float(np.mean(in_mask))
        return ConformalReport(
            alpha=self.alpha,
            nominal_coverage=1.0 - self.alpha,
            quantile_threshold=self.threshold_,
            empirical_coverage_in_memory=emp_cov,
            abstention_rate_in_memory=1.0 - emp_cov,
            rejection_rate_absent=float(np.mean(~out_mask)),
            n_cal=len(self.cal_scores_),
            n_test_in=int(len(in_memory_test_scores)),
            n_test_out=int(len(absent_test_scores)),
        )


def bootstrap_ci(
    values: np.ndarray,
    *,
    confidence: float = 0.95,
    n_resamples: int = 5000,
    seed: int = 42,
) -> tuple[float, float, float]:
    """Non-parametric percentile bootstrap CI for the mean.

    Returns (mean, ci_low, ci_high).
    """
    arr = np.asarray(values, dtype=np.float64).ravel()
    if len(arr) == 0:
        raise ValueError("values must be non-empty")
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(arr), size=(n_resamples, len(arr)))
    means = np.mean(arr[idx], axis=1)
    alpha = 1.0 - confidence
    lo = float(np.quantile(means, 0.5 * alpha))
    hi = float(np.quantile(means, 1.0 - 0.5 * alpha))
    return float(np.mean(arr)), lo, hi


def paired_permutation_test(
    a: np.ndarray,
    b: np.ndarray,
    *,
    n_permutations: int = 10000,
    seed: int = 42,
) -> tuple[float, float]:
    """Two-sided paired sign-flip permutation test on diffs (a - b).

    Exact for small n (2^n <= n_permutations), Monte Carlo otherwise.
    Returns (mean_diff, p_value).
    """
    a = np.asarray(a, dtype=np.float64).ravel()
    b = np.asarray(b, dtype=np.float64).ravel()
    if a.shape != b.shape or len(a) == 0:
        raise ValueError("a and b must have identical non-empty shapes")
    diffs = a - b
    obs = abs(float(np.mean(diffs)))
    n = len(diffs)

    if (1 << n) <= n_permutations:
        total = 1 << n
        extreme = 0
        for mask in range(total):
            signs = np.array([1.0 if (mask >> i) & 1 else -1.0 for i in range(n)])
            if abs(float(np.mean(signs * diffs))) >= obs - 1e-15:
                extreme += 1
        return float(np.mean(diffs)), extreme / total

    rng = np.random.default_rng(seed)
    signs = rng.choice([-1.0, 1.0], size=(n_permutations, n))
    perm_stats = np.abs(np.mean(signs * diffs[None, :], axis=1))
    p = (int(np.sum(perm_stats >= obs - 1e-15)) + 1) / (n_permutations + 1)
    return float(np.mean(diffs)), float(p)
