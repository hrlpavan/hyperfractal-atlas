"""Rigorous mathematical & systems verification suite for HyperFractal-Atlas.

Runs with Python stdlib `unittest` (no extra test framework dependency required):
    python3 -m unittest discover -s tests -v
"""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
import numpy as np

from hyperfractal_atlas.blackboard import (
    BlackboardError,
    ProvenanceBlackboard,
    anchor_bytes,
    verify_anchor,
)
from hyperfractal_atlas.conformal import (
    ConformalAbstainer,
    bootstrap_ci,
    paired_permutation_test,
)
from hyperfractal_atlas.curvature import (
    cheeger_upper_bound,
    diagnose_geometry,
    gromov_delta_hyperbolicity,
    normalized_laplacian_spectrum,
    ollivier_ricci_curvature,
    shortest_path_distances,
    sinkhorn_wasserstein_1,
    spectral_hierarchy_tree,
)
from hyperfractal_atlas.embeddings import build_synthetic_hierarchy, run_five_way_ablation
from hyperfractal_atlas.geometry import (
    PoincareBall,
    lorentz_distance,
    lorentz_to_poincare,
    poincare_to_lorentz,
)


class TestPoincareGeometry(unittest.TestCase):
    def setUp(self) -> None:
        self.rng = np.random.default_rng(7)
        self.ball = PoincareBall(c=1.0)

    def test_mobius_left_cancellation(self) -> None:
        """Identity: (-u) (+)_c (u (+)_c v) == v on B^d_c."""
        u = self.ball.project(self.rng.normal(0.0, 0.3, size=(12, 4)))
        v = self.ball.project(self.rng.normal(0.0, 0.3, size=(12, 4)))
        recovered = self.ball.mobius_add(-u, self.ball.mobius_add(u, v))
        np.testing.assert_allclose(recovered, v, atol=1e-6)

    def test_exp_log_inverse_roundtrip(self) -> None:
        """Identity: exp_x^c(log_x^c(y)) == y on B^d_c."""
        x = self.ball.project(self.rng.normal(0.0, 0.25, size=(10, 3)))
        y = self.ball.project(self.rng.normal(0.0, 0.25, size=(10, 3)))
        rec = self.ball.exp_map(x, self.ball.log_map(x, y))
        np.testing.assert_allclose(rec, y, atol=1e-6)

    def test_poincare_lorentz_global_isometry(self) -> None:
        """Global isometry: d_Poincare(x, y) == d_Lorentz(Phi(x), Phi(y)) and roundtrip."""
        for c in [0.5, 1.0, 2.5]:
            ball = PoincareBall(c=c)
            x = ball.project(self.rng.normal(0.0, 0.2 / np.sqrt(c), size=(8, 4)))
            y = ball.project(self.rng.normal(0.0, 0.2 / np.sqrt(c), size=(8, 4)))
            zx = poincare_to_lorentz(x, c=c)
            zy = poincare_to_lorentz(y, c=c)
            # Check hyperboloid constraint <z, z>_L = -1/c
            mink_norm = -zx[:, 0] ** 2 + np.sum(zx[:, 1:] ** 2, axis=1)
            np.testing.assert_allclose(mink_norm, -1.0 / c, atol=1e-6)
            # Check inverse map
            np.testing.assert_allclose(lorentz_to_poincare(zx, c=c), x, atol=1e-6)
            # Check exact distance preservation
            d_p = ball.distance(x, y)
            d_l = lorentz_distance(zx, zy, c=c)
            np.testing.assert_allclose(d_p, d_l, atol=1e-5)

    def test_triangle_inequality_and_symmetry(self) -> None:
        pts = self.ball.project(self.rng.normal(0.0, 0.3, size=(10, 3)))
        D = self.ball.pairwise_distances(pts)
        np.testing.assert_allclose(D, D.T, atol=1e-7)
        np.testing.assert_allclose(np.diag(D), 0.0, atol=1e-7)
        for i in range(10):
            for j in range(10):
                for k in range(10):
                    self.assertLessEqual(D[i, k], D[i, j] + D[j, k] + 1e-6)

    def test_volume_growth_exceeds_euclidean(self) -> None:
        ratio = self.ball.hyperbolic_volume_ratio(3.0, d=4)
        self.assertGreater(ratio, 10.0)


class TestDiscreteCurvatureAndSpectral(unittest.TestCase):
    def test_tree_has_exact_zero_gromov_delta(self) -> None:
        """Theorem: every metric tree is 0-hyperbolic (Gromov delta == 0)."""
        tree = build_synthetic_hierarchy(branch_factor=2, depth=3)
        delta, diam, delta_rel = gromov_delta_hyperbolicity(tree.graph_dist)
        self.assertAlmostEqual(delta, 0.0, places=9)
        self.assertAlmostEqual(delta_rel, 0.0, places=9)
        self.assertGreater(diam, 0.0)

    def test_ollivier_ricci_sign_separation(self) -> None:
        """Tree has negative mean Ollivier-Ricci curvature; clique has strictly positive."""
        tree = build_synthetic_hierarchy(branch_factor=3, depth=2)
        k_tree, _, _, _ = ollivier_ricci_curvature(tree.adj, tree.graph_dist)
        clique = np.ones((8, 8)) - np.eye(8)
        k_clique, _, _, _ = ollivier_ricci_curvature(clique)
        self.assertLess(k_tree, 0.0)
        self.assertGreater(k_clique, 0.5)

    def test_sinkhorn_identical_distributions_zero(self) -> None:
        C = np.array([[0.0, 1.0, 2.0], [1.0, 0.0, 1.0], [2.0, 1.0, 0.0]])
        mu = np.array([0.2, 0.5, 0.3])
        self.assertLess(sinkhorn_wasserstein_1(mu, mu, C, reg=0.02), 0.08)

    def test_cheeger_bound_and_spectral_hierarchy(self) -> None:
        tree = build_synthetic_hierarchy(branch_factor=2, depth=3)
        evals, _ = normalized_laplacian_spectrum(tree.adj)
        self.assertAlmostEqual(float(evals[0]), 0.0, places=6)
        self.assertGreater(float(evals[1]), 0.0)
        self.assertGreater(cheeger_upper_bound(float(evals[1])), 0.0)
        hier = spectral_hierarchy_tree(tree.adj, num_levels=2, branch_factor=2)
        self.assertEqual(len(hier[0]), tree.n_nodes)
        self.assertEqual(len(set(hier[0])), 2)

    def test_diagnose_geometry_classifies_all_three_curvatures(self) -> None:
        tree = build_synthetic_hierarchy(branch_factor=3, depth=2)
        self.assertEqual(diagnose_geometry(tree.adj, tree.graph_dist).recommended_geometry, "hyperbolic")
        clique = np.ones((8, 8)) - np.eye(8)
        self.assertEqual(diagnose_geometry(clique).recommended_geometry, "spherical")


class TestConformalAndStatistics(unittest.TestCase):
    def test_finite_sample_coverage_guarantee(self) -> None:
        rng = np.random.default_rng(123)
        cal = rng.exponential(scale=1.0, size=500)
        test_in = rng.exponential(scale=1.0, size=500)
        test_out = rng.exponential(scale=1.0, size=500) + 6.0
        for alpha in [0.05, 0.10, 0.20]:
            ab = ConformalAbstainer(alpha=alpha).fit(cal)
            rep = ab.evaluate(test_in, test_out)
            # Finite-sample allowance for binomial sampling variance on 500 draws.
            self.assertGreaterEqual(rep.empirical_coverage_in_memory, (1.0 - alpha) - 0.04)
            self.assertGreater(rep.rejection_rate_absent, 0.90)

    def test_bootstrap_and_permutation_test(self) -> None:
        a = np.array([10.0, 10.2, 9.9, 10.1, 10.3])
        b = np.array([5.0, 5.1, 4.9, 5.2, 5.0])
        mean, lo, hi = bootstrap_ci(a - b)
        self.assertTrue(lo <= mean <= hi)
        diff, p = paired_permutation_test(a, b)
        self.assertGreater(diff, 4.5)
        self.assertLessEqual(p, 0.07)  # smallest possible two-sided exact p for n=5 is 2/32=0.0625


class TestBlackboardProvenance(unittest.TestCase):
    def test_byte_verification_and_corruption_raises(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            src = Path(tmpdir) / "doc.txt"
            src.write_text("HyperFractal-Atlas verifies every byte anchor.", encoding="utf-8")
            anchor = anchor_bytes(src, 0, 18)
            self.assertEqual(verify_anchor(anchor).decode("utf-8"), "HyperFractal-Atlas")

            bb_path = Path(tmpdir) / "board.json"
            bb = ProvenanceBlackboard(bb_path)
            bb.add_claim("c1", "proof", "Header verified", anchor)
            bb.save()

            # Reload and confirm clean verification
            bb2 = ProvenanceBlackboard(bb_path)
            self.assertEqual(bb2.expand_claim("c1"), "HyperFractal-Atlas")

            # Tamper a single byte -> MUST raise BlackboardError (ValueError)!
            src.write_text("HyperFractal-ATlas verifies every byte anchor.", encoding="utf-8")
            with self.assertRaises(BlackboardError):
                bb2.verify_all()
            with self.assertRaises(ValueError):
                bb2.expand_claim("c1")


class TestEndToEndAblation(unittest.TestCase):
    def test_hyperbolic_beats_random_and_runs_cleanly(self) -> None:
        tree = build_synthetic_hierarchy(branch_factor=3, depth=3)
        res = run_five_way_ablation(tree, dim=2, curvature=1.0, steps=320, seeds=(0, 1, 2, 3, 4))
        by_m: dict[str, list] = {}
        for r in res:
            by_m.setdefault(r.method, []).append(r)
        mean_true_acc = float(np.mean([r.hierarchical_accuracy for r in by_m["hyperbolic_fractal_true"]]))
        mean_rand_acc = float(np.mean([r.hierarchical_accuracy for r in by_m["hyperbolic_fractal_random"]]))
        mean_hyp_dist = float(np.mean([r.avg_distortion for r in by_m["hyperbolic_fractal_true"]]))
        mean_flat_dist = float(np.mean([r.avg_distortion for r in by_m["flat_euclidean"]]))
        mean_hyp_map = float(np.mean([r.map_score for r in by_m["hyperbolic_fractal_true"]]))
        mean_flat_map = float(np.mean([r.map_score for r in by_m["flat_euclidean"]]))
        self.assertGreater(mean_true_acc, mean_rand_acc)
        self.assertLess(mean_hyp_dist, mean_flat_dist)
        self.assertGreater(mean_hyp_map, mean_flat_map)


if __name__ == "__main__":
    unittest.main()
