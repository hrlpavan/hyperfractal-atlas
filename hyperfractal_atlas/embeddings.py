"""5-Way Causal Ablation Engine: Flat vs Euclidean Fractal vs Hyperbolic Fractal.

Directly extends Irys's `moonshot-fractal-embeddings` hypothesis ("correct structure
matters; wrong structure hurts") into constant-negative-curvature Riemannian geometry:
  1. flat_euclidean              - Standard isotropic flat embedding baseline
  2. euclidean_fractal           - Progressive prefix supervision in R^d (mirrors Irys V5)
  3. hyperbolic_fractal_true     - Multi-scale Poincaré ball B^d_c + true hierarchy
  4. hyperbolic_fractal_random   - Negative causal control (shuffled hierarchy labels)
  5. hyperbolic_fractal_spectral - Zero-label hierarchy recovered via Fiedler cuts

All models are trained purely in NumPy with exact analytical gradients (no black-box
shortcuts, fast deterministic reproduction on CPU).
"""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np

from .curvature import shortest_path_distances, spectral_hierarchy_tree
from .geometry import PoincareBall


@dataclass(frozen=True)
class SyntheticHierarchy:
    """Balanced rooted k-ary tree corpus with multi-scale taxonomy labels."""

    branch_factor: int
    depth: int
    n_nodes: int
    parents: list[int]
    depths: list[int]
    adj: np.ndarray
    graph_dist: np.ndarray
    l0_labels: np.ndarray
    l1_labels: np.ndarray
    node_names: list[str]
    true_hierarchy: dict[int, list[int]]


@dataclass(frozen=True)
class BenchmarkResult:
    """Verified quantitative evaluation for a single embedding condition."""

    method: str
    seed: int
    dim: int
    curvature: float
    avg_distortion: float
    max_distortion: float
    map_score: float
    l0_accuracy: float
    l1_accuracy: float
    hierarchical_accuracy: float
    spearman_rank_corr: float
    embeddings: np.ndarray | None = None


def build_synthetic_hierarchy(
    branch_factor: int = 3, depth: int = 3
) -> SyntheticHierarchy:
    """Construct a complete rooted k-ary tree with exact shortest-path metric."""
    parents: list[int] = [-1]
    depths: list[int] = [0]
    node_names: list[str] = ["root"]
    frontier = [0]

    for lvl in range(1, depth + 1):
        next_frontier = []
        for p in frontier:
            for b in range(branch_factor):
                nid = len(parents)
                parents.append(p)
                depths.append(lvl)
                node_names.append(f"L{lvl}.{p}.{b}")
                next_frontier.append(nid)
        frontier = next_frontier

    n = len(parents)
    adj = np.zeros((n, n), dtype=np.float64)
    for i in range(1, n):
        p = parents[i]
        adj[i, p] = 1.0
        adj[p, i] = 1.0

    graph_dist = shortest_path_distances(adj)

    # Assign L0 (top branch under root) and L1 (second-level branch) labels.
    l0_labels = np.zeros(n, dtype=np.int64)
    l1_labels = np.zeros(n, dtype=np.int64)
    for i in range(1, n):
        # Trace ancestor chain back to root.
        chain = []
        cur = i
        while cur > 0:
            chain.append(cur)
            cur = parents[cur]
        chain.reverse()  # [L1 node, L2 node, ...]
        l0_labels[i] = chain[0]
        l1_labels[i] = chain[1] if len(chain) >= 2 else chain[0]

    true_hierarchy = {0: l0_labels.tolist(), 1: l1_labels.tolist()}
    return SyntheticHierarchy(
        branch_factor=branch_factor,
        depth=depth,
        n_nodes=n,
        parents=parents,
        depths=depths,
        adj=adj,
        graph_dist=graph_dist,
        l0_labels=l0_labels,
        l1_labels=l1_labels,
        node_names=node_names,
        true_hierarchy=true_hierarchy,
    )


def euclidean_tree_distortion_lower_bound(n_nodes: int, dim: int) -> float:
    """Asymptotic Matoušek/Bourgain volume lower bound proxy for tree embedding distortion.

    A complete tree of N nodes has diameter ~ log N. Any Euclidean embedding in R^d
    suffers multiplicative distortion growing at least Omega(N^{1/d} / log N) in the
    worst case (Matoušek 1999). Hyperbolic space embeds trees with (1 + eps) distortion
    in dimension d = 2!
    """
    if n_nodes <= 2 or dim <= 0:
        return 1.0
    return float(max(1.0, (n_nodes ** (1.0 / max(dim, 1))) / max(np.log2(n_nodes), 1.0)))


def _spearman_corr(x: np.ndarray, y: np.ndarray) -> float:
    """Pure-NumPy Spearman rank correlation (no SciPy dependency)."""
    def _rank(a: np.ndarray) -> np.ndarray:
        order = np.argsort(a)
        ranks = np.empty_like(order, dtype=np.float64)
        ranks[order] = np.arange(len(a), dtype=np.float64)
        return ranks

    rx = _rank(x)
    ry = _rank(y)
    rx -= rx.mean()
    ry -= ry.mean()
    denom = np.sqrt(np.sum(rx * rx) * np.sum(ry * ry))
    return float(np.sum(rx * ry) / denom) if denom > 1e-12 else 0.0


def compute_distortion_metrics(
    emb_dist: np.ndarray, graph_dist: np.ndarray, adj: np.ndarray
) -> tuple[float, float, float, float]:
    """Compute exact Sarkar (2011) / Nickel-Kiela (2017) embedding quality metrics.

    Returns (avg_distortion, max_distortion, map_score, spearman_rank_corr).
    """
    n = graph_dist.shape[0]
    iu, ju = np.triu_indices(n, k=1)
    gd = graph_dist[iu, ju]
    ed = emb_dist[iu, ju]
    valid = gd > 0
    gd = gd[valid]
    ed = np.maximum(ed[valid], 1e-12)

    # Optimal global scale alpha minimizes average relative distortion.
    ratios = ed / gd
    scale = float(np.median(ratios))
    scaled = ratios / max(scale, 1e-12)
    avg_dist = float(np.mean(np.abs(scaled - 1.0)))
    # Multiplicative distortion D(f) = max(d_emb/d_g) * max(d_g/d_emb)
    mult_dist = float(np.max(ratios) * np.max(1.0 / np.maximum(ratios, 1e-12)))

    # Mean Average Precision (MAP) for graph neighborhood preservation.
    aps = []
    for i in range(n):
        nbrs = set(np.flatnonzero(adj[i] > 0).tolist())
        if not nbrs:
            continue
        order = np.argsort(emb_dist[i])
        hits = 0
        prec_sum = 0.0
        rank = 0
        for idx in order:
            if idx == i:
                continue
            rank += 1
            if int(idx) in nbrs:
                hits += 1
                prec_sum += hits / rank
                if hits == len(nbrs):
                    break
        aps.append(prec_sum / len(nbrs))
    map_score = float(np.mean(aps)) if aps else 0.0
    spearman = _spearman_corr(gd, ed)
    return avg_dist, mult_dist, map_score, spearman


def _nearest_centroid_accuracy(
    embeddings: np.ndarray,
    labels: np.ndarray,
    *,
    hyperbolic: bool,
    ball: PoincareBall | None = None,
) -> float:
    """Leave-one-out nearest-centroid classification accuracy (zero extra parameters)."""
    n = embeddings.shape[0]
    unique = np.unique(labels)
    if len(unique) <= 1:
        return 1.0
    correct = 0
    total = 0
    for i in range(n):
        lbl = labels[i]
        mask = np.ones(n, dtype=bool)
        mask[i] = False
        best_lbl = None
        best_d = np.inf
        for c_lbl in unique:
            pts = embeddings[mask & (labels == c_lbl)]
            if len(pts) == 0:
                continue
            if hyperbolic and ball is not None:
                # Fréchet-mean proxy via tangent space at origin.
                tangent = ball.log_map0(pts)
                centroid = ball.exp_map0(tangent.mean(axis=0))
                d = float(ball.distance(embeddings[i], centroid))
            else:
                centroid = pts.mean(axis=0)
                d = float(np.linalg.norm(embeddings[i] - centroid))
            if d < best_d:
                best_d = d
                best_lbl = c_lbl
        if best_lbl == lbl:
            correct += 1
        total += 1
    return correct / max(total, 1)


def _train_euclidean(
    tree: SyntheticHierarchy,
    *,
    dim: int,
    steps: int,
    lr: float,
    seed: int,
    fractal_prefixes: bool,
    l0_labels: np.ndarray,
    l1_labels: np.ndarray,
) -> np.ndarray:
    """Train Euclidean flat or multi-scale fractal prefix embeddings via Adam/SGD."""
    rng = np.random.default_rng(seed)
    X = rng.normal(0.0, 0.15, size=(tree.n_nodes, dim))
    half = max(1, dim // 2)
    target = tree.graph_dist.copy()

    # Precompute same-label pull masks for fractal prefix supervision.
    same_l0 = (l0_labels[:, None] == l0_labels[None, :]).astype(np.float64)
    same_l1 = (l1_labels[:, None] == l1_labels[None, :]).astype(np.float64)
    np.fill_diagonal(same_l0, 0.0)
    np.fill_diagonal(same_l1, 0.0)

    # Adam moments.
    m = np.zeros_like(X)
    v = np.zeros_like(X)
    b1, b2, eps = 0.9, 0.999, 1e-8

    for t in range(1, steps + 1):
        sq = np.sum(X * X, axis=1, keepdims=True)
        diff_sq = np.maximum(sq + sq.T - 2.0 * (X @ X.T), 1e-12)
        D = np.sqrt(diff_sq)
        np.fill_diagonal(D, 0.0)

        # Metric stress gradient (inverse-squared weighted to emphasize local edges).
        W = 1.0 / np.maximum(target * target, 1.0)
        np.fill_diagonal(W, 0.0)
        err = W * (D - target) / np.maximum(D, 1e-6)
        grad = 2.0 * (np.sum(err, axis=1, keepdims=True) * X - err @ X)

        if fractal_prefixes:
            # Coarse prefix [0:half] enforces L0 cluster cohesion & separation.
            Xp = X[:, :half]
            sq_p = np.sum(Xp * Xp, axis=1, keepdims=True)
            Dp = np.sqrt(np.maximum(sq_p + sq_p.T - 2.0 * (Xp @ Xp.T), 1e-12))
            desired_p = np.where(same_l0 > 0.5, 0.4, 2.5)
            np.fill_diagonal(desired_p, 0.0)
            ep = 0.35 * (Dp - desired_p) / np.maximum(Dp, 1e-6)
            np.fill_diagonal(ep, 0.0)
            grad[:, :half] += 2.0 * (np.sum(ep, axis=1, keepdims=True) * Xp - ep @ Xp)

            # Fine suffix [half:dim] enforces L1 separation inside each L0 branch.
            desired_f = np.where(same_l1 > 0.5, 0.35, 2.2)
            np.fill_diagonal(desired_f, 0.0)
            ef = 0.25 * (D - desired_f) / np.maximum(D, 1e-6)
            np.fill_diagonal(ef, 0.0)
            grad += 2.0 * (np.sum(ef, axis=1, keepdims=True) * X - ef @ X)

        # Adam update with cosine LR decay.
        lr_t = lr * 0.5 * (1.0 + np.cos(np.pi * t / steps))
        m = b1 * m + (1.0 - b1) * grad
        v = b2 * v + (1.0 - b2) * (grad * grad)
        m_hat = m / (1.0 - b1 ** t)
        v_hat = v / (1.0 - b2 ** t)
        X -= lr_t * m_hat / (np.sqrt(v_hat) + eps)

    return X


def _train_hyperbolic_fractal(
    tree: SyntheticHierarchy,
    *,
    dim: int,
    c: float,
    steps: int,
    lr: float,
    seed: int,
    l0_labels: np.ndarray,
    l1_labels: np.ndarray,
) -> tuple[np.ndarray, PoincareBall]:
    """Train Hyperbolic Fractal embeddings on B^d_c with exact Riemannian SGD + prefix supervision."""
    rng = np.random.default_rng(seed)
    ball = PoincareBall(c=c)
    # Initialize near the origin inside B^d_c with small isotropic perturbation.
    X = ball.exp_map0(rng.normal(0.0, 0.06, size=(tree.n_nodes, dim)))
    # Anchor root near origin to match tree geometry.
    X[0] = np.zeros(dim)
    target = tree.graph_dist.copy()

    same_l0 = (l0_labels[:, None] == l0_labels[None, :]).astype(np.float64)
    same_l1 = (l1_labels[:, None] == l1_labels[None, :]).astype(np.float64)
    np.fill_diagonal(same_l0, 0.0)
    np.fill_diagonal(same_l1, 0.0)

    # Hierarchical target radius prior: deeper nodes sit closer to boundary ∂B^d_c.
    half = max(1, dim // 2)
    # Scale graph distance to hyperbolic scale (so depth=3 fits smoothly inside ball).
    h_scale = 0.85 / np.sqrt(c)
    h_target = target * h_scale

    for t in range(1, steps + 1):
        # Compute pairwise geodesic distance matrix on B^d_c.
        sq = np.sum(X * X, axis=1, keepdims=True)
        alpha = np.maximum(1.0 - c * sq, 1e-6)
        diff_sq = np.maximum(sq + sq.T - 2.0 * (X @ X.T), 0.0)
        denom = alpha * alpha.T
        gamma = np.maximum(1.0 + 2.0 * c * diff_sq / denom, 1.0 + 1e-10)
        D = np.arccosh(gamma) / np.sqrt(c)
        np.fill_diagonal(D, 0.0)

        # Pairwise stress weight (stronger on edges / shorter paths).
        W = 1.0 / np.maximum(target * target, 0.8)
        np.fill_diagonal(W, 0.0)
        coeff = (W * (D - h_target)) / np.maximum(np.sqrt(gamma * gamma - 1.0), 1e-6)
        np.fill_diagonal(coeff, 0.0)

        # Exact derivative of d_c(x_i, x_j) w.r.t. x_i:
        # d(gamma_ij)/dx_i = (4c / (alpha_i * alpha_j)) * ((x_i - x_j) + c * diff_sq / alpha_i * x_i)
        # Sum over j vectorized:
        factor = (4.0 * np.sqrt(c) / alpha) * (coeff / alpha.T)
        # First term: sum_j factor_ij * (x_i - x_j)
        row_sum = np.sum(factor, axis=1, keepdims=True)
        term1 = row_sum * X - factor @ X
        # Second term: sum_j factor_ij * (c * diff_sq_ij / alpha_i) * x_i
        term2 = (c / alpha) * np.sum(factor * diff_sq, axis=1, keepdims=True) * X
        euc_grad = term1 + term2

        # Fractal multi-scale prefix supervision in tangent space at origin:
        # Coarse prefix [0:half] pulls same-L0 together & pushes different-L0 apart.
        T = ball.log_map0(X)
        Tp = T[:, :half]
        sq_p = np.sum(Tp * Tp, axis=1, keepdims=True)
        Dp = np.sqrt(np.maximum(sq_p + sq_p.T - 2.0 * (Tp @ Tp.T), 1e-12))
        des_p = np.where(same_l0 > 0.5, 0.45 * h_scale, 2.0 * h_scale)
        np.fill_diagonal(des_p, 0.0)
        ep = 0.14 * (Dp - des_p) / np.maximum(Dp, 1e-6)
        np.fill_diagonal(ep, 0.0)
        euc_grad[:, :half] += (np.sum(ep, axis=1, keepdims=True) * Tp - ep @ Tp)

        # Fine suffix [half:dim] enforces L1 structure.
        Tf = T[:, half:]
        if Tf.shape[1] > 0:
            sq_f = np.sum(Tf * Tf, axis=1, keepdims=True)
            Df = np.sqrt(np.maximum(sq_f + sq_f.T - 2.0 * (Tf @ Tf.T), 1e-12))
            des_f = np.where(same_l1 > 0.5, 0.35 * h_scale, 1.8 * h_scale)
            np.fill_diagonal(des_f, 0.0)
            ef = 0.10 * (Df - des_f) / np.maximum(Df, 1e-6)
            np.fill_diagonal(ef, 0.0)
            euc_grad[:, half:] += (np.sum(ef, axis=1, keepdims=True) * Tf - ef @ Tf)

        # Clip Euclidean gradient norm for stability near boundary.
        gnorm = np.linalg.norm(euc_grad, axis=1, keepdims=True)
        euc_grad = euc_grad * np.minimum(1.0, 8.0 / np.maximum(gnorm, 1e-12))

        # Riemannian gradient scaling g_R = (1/lambda_x^2) g_E and exponential retraction.
        lr_t = lr * (0.25 + 0.75 * 0.5 * (1.0 + np.cos(np.pi * t / steps)))
        X = ball.riemannian_sgd_step(X, euc_grad, lr_t)
        X[0] = 0.0

    return X, ball


def _evaluate(
    method: str,
    tree: SyntheticHierarchy,
    embeddings: np.ndarray,
    *,
    seed: int,
    dim: int,
    curvature: float,
    hyperbolic: bool,
    ball: PoincareBall | None = None,
    keep_embeddings: bool = False,
) -> BenchmarkResult:
    if hyperbolic and ball is not None:
        emb_dist = ball.pairwise_distances(embeddings)
    else:
        sq = np.sum(embeddings * embeddings, axis=1, keepdims=True)
        emb_dist = np.sqrt(np.maximum(sq + sq.T - 2.0 * (embeddings @ embeddings.T), 0.0))

    avg_d, mult_d, map_s, spearman = compute_distortion_metrics(
        emb_dist, tree.graph_dist, tree.adj
    )
    l0_acc = _nearest_centroid_accuracy(
        embeddings[1:], tree.l0_labels[1:], hyperbolic=hyperbolic, ball=ball
    )
    l1_acc = _nearest_centroid_accuracy(
        embeddings[1:], tree.l1_labels[1:], hyperbolic=hyperbolic, ball=ball
    )
    hier_acc = 0.5 * (l0_acc + l1_acc)
    return BenchmarkResult(
        method=method,
        seed=seed,
        dim=dim,
        curvature=curvature,
        avg_distortion=avg_d,
        max_distortion=mult_d,
        map_score=map_s,
        l0_accuracy=l0_acc,
        l1_accuracy=l1_acc,
        hierarchical_accuracy=hier_acc,
        spearman_rank_corr=spearman,
        embeddings=embeddings if keep_embeddings else None,
    )


def run_five_way_ablation(
    tree: SyntheticHierarchy,
    *,
    dim: int = 2,
    curvature: float = 1.0,
    steps: int = 320,
    seeds: tuple[int, ...] = (0, 1, 2, 3, 4),
    keep_first_seed_embeddings: bool = False,
) -> list[BenchmarkResult]:
    """Run all 5 causal ablation conditions across multiple random seeds."""
    # Recover zero-label hierarchy purely from the graph affinity via Fiedler cuts.
    spectral_hier = spectral_hierarchy_tree(
        tree.adj, num_levels=2, branch_factor=tree.branch_factor
    )
    spec_l0 = np.asarray(spectral_hier[0], dtype=np.int64)
    spec_l1 = np.asarray(spectral_hier[1], dtype=np.int64)

    results: list[BenchmarkResult] = []
    for seed in seeds:
        rng = np.random.default_rng(1000 + seed)
        rand_l0 = rng.permutation(tree.l0_labels)
        rand_l1 = rng.permutation(tree.l1_labels)
        keep = keep_first_seed_embeddings and seed == seeds[0]

        # 1. Flat Euclidean baseline
        X_flat = _train_euclidean(
            tree, dim=dim, steps=steps, lr=0.06, seed=seed,
            fractal_prefixes=False, l0_labels=tree.l0_labels, l1_labels=tree.l1_labels,
        )
        results.append(_evaluate("flat_euclidean", tree, X_flat, seed=seed, dim=dim, curvature=0.0, hyperbolic=False, keep_embeddings=keep))

        # 2. Euclidean Fractal (mirrors Irys moonshot-fractal-embeddings V5 prefix blocks)
        X_euc_f = _train_euclidean(
            tree, dim=dim, steps=steps, lr=0.06, seed=seed,
            fractal_prefixes=True, l0_labels=tree.l0_labels, l1_labels=tree.l1_labels,
        )
        results.append(_evaluate("euclidean_fractal", tree, X_euc_f, seed=seed, dim=dim, curvature=0.0, hyperbolic=False, keep_embeddings=keep))

        # 3. Hyperbolic Fractal (Poincaré B^d_c + true hierarchy)
        X_hyp_t, ball = _train_hyperbolic_fractal(
            tree, dim=dim, c=curvature, steps=steps, lr=0.14, seed=seed,
            l0_labels=tree.l0_labels, l1_labels=tree.l1_labels,
        )
        results.append(_evaluate("hyperbolic_fractal_true", tree, X_hyp_t, seed=seed, dim=dim, curvature=curvature, hyperbolic=True, ball=ball, keep_embeddings=keep))

        # 4. Hyperbolic Fractal + RANDOM hierarchy (negative causal control)
        X_hyp_r, ball_r = _train_hyperbolic_fractal(
            tree, dim=dim, c=curvature, steps=steps, lr=0.14, seed=seed,
            l0_labels=rand_l0, l1_labels=rand_l1,
        )
        results.append(_evaluate("hyperbolic_fractal_random", tree, X_hyp_r, seed=seed, dim=dim, curvature=curvature, hyperbolic=True, ball=ball_r, keep_embeddings=keep))

        # 5. Hyperbolic Fractal + SPECTRAL-RECOVERED hierarchy (ZERO ground-truth labels)
        X_hyp_s, ball_s = _train_hyperbolic_fractal(
            tree, dim=dim, c=curvature, steps=steps, lr=0.14, seed=seed,
            l0_labels=spec_l0, l1_labels=spec_l1,
        )
        results.append(_evaluate("hyperbolic_fractal_spectral", tree, X_hyp_s, seed=seed, dim=dim, curvature=curvature, hyperbolic=True, ball=ball_s, keep_embeddings=keep))

    return results
