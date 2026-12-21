"""Discrete differential geometry & spectral graph theory diagnostics.

Provides automatic geometric characterization of any corpus or metric space:
1. Gromov 4-point delta-hyperbolicity (exact or sampled) & relative delta_rel = 2*delta / diam.
2. Exact/entropic Ollivier-Ricci curvature via Sinkhorn 1-Wasserstein optimal transport.
3. Normalized Graph Laplacian spectrum, Fiedler eigenvalue/eigenvector, and Cheeger bound.
4. Recursive spectral hierarchy recovery (zero ground-truth labels required).
"""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np


@dataclass(frozen=True)
class CurvatureDiagnostics:
    """Complete discrete-geometry diagnostic summary of a graph/metric space."""

    n_nodes: int
    diameter: float
    gromov_delta: float
    gromov_delta_rel: float
    mean_ollivier_ricci: float
    min_ollivier_ricci: float
    max_ollivier_ricci: float
    fiedler_value: float
    cheeger_upper_bound: float
    recommended_geometry: str


def gromov_delta_hyperbolicity(
    dist_matrix: np.ndarray,
    *,
    max_quadruples: int = 8000,
    seed: int = 42,
) -> tuple[float, float, float]:
    """Compute Gromov's 4-point delta-hyperbolicity.

    For every quadruple (x, y, z, w), sort the three distance sums:
        s1 >= s2 >= s3
    where s1 = d(x,y)+d(z,w), s2 = d(x,z)+d(y,w), s3 = d(x,w)+d(y,z).
    The local delta is (s1 - s2) / 2. A space is delta-hyperbolic if
    delta <= delta_max for all quadruples. Trees have delta = 0 exactly.

    Returns (delta, diameter, delta_rel = 2 * delta / diameter).
    """
    D = np.asarray(dist_matrix, dtype=np.float64)
    n = D.shape[0]
    if n < 4:
        diam = float(np.max(D)) if D.size else 0.0
        return 0.0, diam, 0.0

    diam = float(np.max(D))
    if diam <= 1e-12:
        return 0.0, 0.0, 0.0

    total_quads = n * (n - 1) * (n - 2) * (n - 3) // 24
    max_delta = 0.0

    if total_quads <= max_quadruples:
        for i in range(n - 3):
            for j in range(i + 1, n - 2):
                dij = D[i, j]
                for k in range(j + 1, n - 1):
                    dik = D[i, k]
                    djk = D[j, k]
                    s1 = dij + D[k, k + 1 :]
                    s2 = dik + D[j, k + 1 :]
                    s3 = djk + D[i, k + 1 :]
                    sums = np.stack([s1, s2, s3], axis=1)
                    sums.sort(axis=1)
                    local = 0.5 * (sums[:, 2] - sums[:, 1])
                    m = float(np.max(local))
                    if m > max_delta:
                        max_delta = m
    else:
        rng = np.random.default_rng(seed)
        # Vectorized sampling of distinct quadruples.
        batch = min(max_quadruples, 20000)
        for _ in range(max_quadruples // batch + (1 if max_quadruples % batch else 0)):
            idx = np.argsort(rng.random((batch, n)), axis=1)[:, :4]
            a, b, c, d = idx[:, 0], idx[:, 1], idx[:, 2], idx[:, 3]
            s1 = D[a, b] + D[c, d]
            s2 = D[a, c] + D[b, d]
            s3 = D[a, d] + D[b, c]
            sums = np.stack([s1, s2, s3], axis=1)
            sums.sort(axis=1)
            local = 0.5 * (sums[:, 2] - sums[:, 1])
            m = float(np.max(local))
            if m > max_delta:
                max_delta = m

    delta_rel = 2.0 * max_delta / diam
    return float(max_delta), diam, float(delta_rel)


def sinkhorn_wasserstein_1(
    mu: np.ndarray,
    nu: np.ndarray,
    cost: np.ndarray,
    *,
    reg: float = 0.08,
    max_iter: int = 200,
    tol: float = 1e-7,
) -> float:
    """Compute entropic-regularized 1-Wasserstein distance W_1(mu, nu) via Sinkhorn-Knopp.

    Uses log-stabilized scaling so tiny regularization parameters stay finite.
    """
    mu = np.asarray(mu, dtype=np.float64)
    nu = np.asarray(nu, dtype=np.float64)
    C = np.asarray(cost, dtype=np.float64)
    mu = mu / np.maximum(mu.sum(), 1e-15)
    nu = nu / np.maximum(nu.sum(), 1e-15)

    # Scale regularization relative to cost range for invariance.
    c_scale = float(np.max(C))
    if c_scale <= 1e-12:
        return 0.0
    eps = max(reg * c_scale, 1e-4)

    K = np.exp(-np.clip(C / eps, 0.0, 500.0))
    u = np.ones_like(mu)
    v = np.ones_like(nu)
    for _ in range(max_iter):
        u_prev = u
        Kv = np.maximum(K @ v, 1e-300)
        u = mu / Kv
        Ktu = np.maximum(K.T @ u, 1e-300)
        v = nu / Ktu
        if np.max(np.abs(u - u_prev)) < tol:
            break
    P = (u[:, None] * K) * v[None, :]
    return float(np.sum(P * C))


def ollivier_ricci_curvature(
    adj: np.ndarray,
    dist_matrix: np.ndarray | None = None,
    *,
    alpha: float = 0.0,
    max_edges: int = 400,
    seed: int = 42,
) -> tuple[float, float, float, dict[tuple[int, int], float]]:
    """Compute Ollivier-Ricci curvature kappa(x, y) = 1 - W_1(m_x, m_y) / d(x, y).

    On trees, kappa(x, y) <= 0 (strictly negative for branching edges).
    On cliques/grids, kappa(x, y) >= 0 (positive for complete graphs).
    """
    A = (np.asarray(adj, dtype=np.float64) > 0).astype(np.float64)
    np.fill_diagonal(A, 0.0)
    n = A.shape[0]
    if dist_matrix is None:
        dist_matrix = shortest_path_distances(A)
    else:
        dist_matrix = np.asarray(dist_matrix, dtype=np.float64)

    edges = [(i, j) for i in range(n) for j in range(i + 1, n) if A[i, j] > 0]
    if not edges:
        return 0.0, 0.0, 0.0, {}

    if len(edges) > max_edges:
        rng = np.random.default_rng(seed)
        chosen = rng.choice(len(edges), size=max_edges, replace=False)
        edges = [edges[int(k)] for k in chosen]

    edge_kappa: dict[tuple[int, int], float] = {}
    vals = []
    for i, j in edges:
        d_ij = float(dist_matrix[i, j])
        if d_ij <= 1e-12:
            continue
        nbr_i = np.flatnonzero(A[i] > 0)
        nbr_j = np.flatnonzero(A[j] > 0)
        if len(nbr_i) == 0 or len(nbr_j) == 0:
            continue

        if alpha > 0.0:
            supp_i = np.concatenate(([i], nbr_i))
            mu = np.concatenate(([alpha], np.full(len(nbr_i), (1.0 - alpha) / len(nbr_i))))
            supp_j = np.concatenate(([j], nbr_j))
            nu = np.concatenate(([alpha], np.full(len(nbr_j), (1.0 - alpha) / len(nbr_j))))
        else:
            supp_i = nbr_i
            mu = np.full(len(nbr_i), 1.0 / len(nbr_i))
            supp_j = nbr_j
            nu = np.full(len(nbr_j), 1.0 / len(nbr_j))

        cost = dist_matrix[np.ix_(supp_i, supp_j)]
        w1 = sinkhorn_wasserstein_1(mu, nu, cost, reg=0.04, max_iter=250)
        k_val = 1.0 - w1 / d_ij
        edge_kappa[(i, j)] = float(k_val)
        vals.append(float(k_val))

    if not vals:
        return 0.0, 0.0, 0.0, edge_kappa
    arr = np.asarray(vals, dtype=np.float64)
    return float(arr.mean()), float(arr.min()), float(arr.max()), edge_kappa


def shortest_path_distances(adj: np.ndarray) -> np.ndarray:
    """All-pairs shortest path distances via Floyd-Warshall for unweighted/weighted graphs."""
    A = np.asarray(adj, dtype=np.float64)
    n = A.shape[0]
    D = np.where(A > 0, A, np.inf)
    np.fill_diagonal(D, 0.0)
    for k in range(n):
        D = np.minimum(D, D[:, k : k + 1] + D[k : k + 1, :])
    return D


def normalized_laplacian_spectrum(adj: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Compute eigenvalues and eigenvectors of L_sym = I - D^{-1/2} A D^{-1/2}."""
    A = np.asarray(adj, dtype=np.float64)
    A = 0.5 * (A + A.T)
    np.fill_diagonal(A, 0.0)
    deg = np.sum(A, axis=1)
    inv_sqrt = np.where(deg > 1e-12, 1.0 / np.sqrt(np.maximum(deg, 1e-12)), 0.0)
    L_sym = np.eye(A.shape[0]) - (inv_sqrt[:, None] * A) * inv_sqrt[None, :]
    L_sym = 0.5 * (L_sym + L_sym.T)
    evals, evecs = np.linalg.eigh(L_sym)
    return np.maximum(evals, 0.0), evecs


def cheeger_upper_bound(fiedler_value: float) -> float:
    """Cheeger's inequality upper bound on graph conductance: h(G) <= sqrt(2 * lambda_2)."""
    return float(np.sqrt(max(2.0 * fiedler_value, 0.0)))


def spectral_hierarchy_tree(
    affinity: np.ndarray,
    *,
    num_levels: int = 2,
    branch_factor: int = 2,
    min_cluster_size: int = 3,
) -> dict[int, list[int]]:
    """Recover a multi-level hierarchy purely from graph affinity via recursive Fiedler cuts.

    Zero ground-truth labels are used: at each level we partition every cluster using
    the sign (or quantile splits) of the second smallest eigenvector of its normalized
    Laplacian L_sym.

    Returns {level: [cluster_id for each node]} where level 0 is coarsest.
    """
    A = np.asarray(affinity, dtype=np.float64)
    n = A.shape[0]
    clusters: list[np.ndarray] = [np.arange(n)]
    hierarchy: dict[int, list[int]] = {}

    for lvl in range(num_levels):
        next_clusters: list[np.ndarray] = []
        for idxs in clusters:
            if len(idxs) < max(min_cluster_size, branch_factor):
                next_clusters.append(idxs)
                continue
            sub_A = A[np.ix_(idxs, idxs)]
            _, evecs = normalized_laplacian_spectrum(sub_A)
            fiedler = evecs[:, 1] if evecs.shape[1] > 1 else np.zeros(len(idxs))
            if branch_factor == 2:
                med = float(np.median(fiedler))
                left = idxs[fiedler <= med]
                right = idxs[fiedler > med]
                if len(left) == 0 or len(right) == 0:
                    half = len(idxs) // 2
                    left, right = idxs[:half], idxs[half:]
                next_clusters.extend([left, right])
            else:
                edges = np.quantile(fiedler, np.linspace(0.0, 1.0, branch_factor + 1))
                labels = np.clip(np.digitize(fiedler, edges[1:-1], right=True), 0, branch_factor - 1)
                for b in range(branch_factor):
                    part = idxs[labels == b]
                    if len(part) > 0:
                        next_clusters.append(part)
        clusters = next_clusters
        level_labels = [-1] * n
        for cid, idxs in enumerate(clusters):
            for idx in idxs:
                level_labels[int(idx)] = cid
        hierarchy[lvl] = level_labels

    return hierarchy


def diagnose_geometry(
    adj: np.ndarray,
    dist_matrix: np.ndarray | None = None,
    *,
    seed: int = 42,
) -> CurvatureDiagnostics:
    """Run full curvature + spectral diagnostic suite and recommend manifold geometry."""
    D = shortest_path_distances(adj) if dist_matrix is None else np.asarray(dist_matrix, dtype=np.float64)
    delta, diam, delta_rel = gromov_delta_hyperbolicity(D, seed=seed)
    mean_k, min_k, max_k, _ = ollivier_ricci_curvature(adj, D, seed=seed)
    evals, _ = normalized_laplacian_spectrum(adj)
    fiedler = float(evals[1]) if len(evals) > 1 else 0.0
    cheeger = cheeger_upper_bound(fiedler)

    # Positive Ollivier-Ricci curvature takes precedence over degenerate low-diameter
    # delta (e.g. a complete clique K_n has diameter 1 so delta=0 trivially, yet kappa -> +1).
    if mean_k > 0.25:
        rec = "spherical"
    elif delta_rel <= 0.25 or mean_k < -0.05:
        rec = "hyperbolic"
    else:
        rec = "euclidean"

    return CurvatureDiagnostics(
        n_nodes=int(adj.shape[0]),
        diameter=diam,
        gromov_delta=delta,
        gromov_delta_rel=delta_rel,
        mean_ollivier_ricci=mean_k,
        min_ollivier_ricci=min_k,
        max_ollivier_ricci=max_k,
        fiedler_value=fiedler,
        cheeger_upper_bound=cheeger,
        recommended_geometry=rec,
    )
