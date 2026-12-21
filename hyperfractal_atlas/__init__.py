"""HyperFractal-Atlas: Hyperbolic-Spectral Multi-Scale Fractal Embeddings.

Unifies constant-negative-curvature Riemannian geometry (Poincaré ball & Lorentz
hyperboloid), discrete curvature diagnostics (Gromov delta-hyperbolicity &
Ollivier-Ricci curvature via optimal transport), spectral hierarchy recovery
(normalized Laplacian & Fiedler cuts), conformal prediction abstention, and
byte-verified SHA-256 stateful blackboard provenance.
"""

from .blackboard import BlackboardError, ByteAnchor, ProvenanceBlackboard
from .conformal import (
    ConformalAbstainer,
    ConformalReport,
    bootstrap_ci,
    paired_permutation_test,
)
from .curvature import (
    CurvatureDiagnostics,
    cheeger_upper_bound,
    gromov_delta_hyperbolicity,
    normalized_laplacian_spectrum,
    ollivier_ricci_curvature,
    sinkhorn_wasserstein_1,
    spectral_hierarchy_tree,
)
from .embeddings import (
    BenchmarkResult,
    SyntheticHierarchy,
    build_synthetic_hierarchy,
    compute_distortion_metrics,
    euclidean_tree_distortion_lower_bound,
    run_five_way_ablation,
)
from .geometry import (
    PoincareBall,
    lorentz_distance,
    lorentz_to_poincare,
    poincare_to_lorentz,
)

__version__ = "0.1.0"

__all__ = [
    "PoincareBall",
    "poincare_to_lorentz",
    "lorentz_to_poincare",
    "lorentz_distance",
    "CurvatureDiagnostics",
    "gromov_delta_hyperbolicity",
    "sinkhorn_wasserstein_1",
    "ollivier_ricci_curvature",
    "normalized_laplacian_spectrum",
    "cheeger_upper_bound",
    "spectral_hierarchy_tree",
    "SyntheticHierarchy",
    "BenchmarkResult",
    "build_synthetic_hierarchy",
    "compute_distortion_metrics",
    "euclidean_tree_distortion_lower_bound",
    "run_five_way_ablation",
    "ConformalAbstainer",
    "ConformalReport",
    "bootstrap_ci",
    "paired_permutation_test",
    "ByteAnchor",
    "BlackboardError",
    "ProvenanceBlackboard",
]
