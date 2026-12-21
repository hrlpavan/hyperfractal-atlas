"""Command-line interface for HyperFractal-Atlas."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import numpy as np

from .blackboard import ProvenanceBlackboard
from .curvature import diagnose_geometry
from .embeddings import build_synthetic_hierarchy, run_five_way_ablation
from .geometry import PoincareBall


def main() -> None:
    parser = argparse.ArgumentParser(
        prog="hyperfractal-atlas",
        description="Hyperbolic-Spectral Multi-Scale Fractal Embeddings & Verified Reasoning",
    )
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_bench = sub.add_parser("benchmark", help="Run 5-way causal ablation benchmark")
    p_bench.add_argument("--branch-factor", type=int, default=3)
    p_bench.add_argument("--depth", type=int, default=3)
    p_bench.add_argument("--dim", type=int, default=2)
    p_bench.add_argument("--curvature", type=float, default=1.0)
    p_bench.add_argument("--steps", type=int, default=300)
    p_bench.add_argument("--seeds", type=int, default=5)

    p_curv = sub.add_parser("curvature", help="Diagnose discrete geometry of a tree")
    p_curv.add_argument("--branch-factor", type=int, default=3)
    p_curv.add_argument("--depth", type=int, default=3)

    p_ver = sub.add_parser("verify", help="Verify all SHA-256 byte anchors in a blackboard JSON")
    p_ver.add_argument("blackboard_json", type=Path)

    p_vol = sub.add_parser("volume-ratio", help="Show hyperbolic vs Euclidean volume growth")
    p_vol.add_argument("--dim", type=int, default=4)
    p_vol.add_argument("--curvature", type=float, default=1.0)

    args = parser.parse_args()

    if args.cmd == "benchmark":
        tree = build_synthetic_hierarchy(args.branch_factor, args.depth)
        diag = diagnose_geometry(tree.adj, tree.graph_dist)
        results = run_five_way_ablation(
            tree,
            dim=args.dim,
            curvature=args.curvature,
            steps=args.steps,
            seeds=tuple(range(args.seeds)),
        )
        by_method: dict[str, list] = {}
        for r in results:
            by_method.setdefault(r.method, []).append(r)
        print(f"Tree: k={args.branch_factor}, depth={args.depth}, N={tree.n_nodes}")
        print(
            f"Diagnostics: delta={diag.gromov_delta:.3f} (rel={diag.gromov_delta_rel:.3f}), "
            f"mean_ricci={diag.mean_ollivier_ricci:.3f}, recommended={diag.recommended_geometry}"
        )
        print(f"{'Method':<28} {'Distortion':>10} {'MultDist':>10} {'MAP':>8} {'HierAcc':>9} {'Spearman':>9}")
        for m, rows in by_method.items():
            print(
                f"{m:<28} "
                f"{np.mean([x.avg_distortion for x in rows]):>10.4f} "
                f"{np.mean([x.max_distortion for x in rows]):>10.2f} "
                f"{np.mean([x.map_score for x in rows]):>8.4f} "
                f"{np.mean([x.hierarchical_accuracy for x in rows]):>9.4f} "
                f"{np.mean([x.spearman_rank_corr for x in rows]):>9.4f}"
            )
    elif args.cmd == "curvature":
        tree = build_synthetic_hierarchy(args.branch_factor, args.depth)
        diag = diagnose_geometry(tree.adj, tree.graph_dist)
        print(json.dumps(diag.__dict__, indent=2))
    elif args.cmd == "verify":
        bb = ProvenanceBlackboard(args.blackboard_json)
        res = bb.verify_all()
        print(json.dumps({"verified_count": len(res), "claims": res}, indent=2))
    elif args.cmd == "volume-ratio":
        ball = PoincareBall(c=args.curvature)
        for r in [0.5, 1.0, 2.0, 3.0, 5.0]:
            print(f"r={r:>3.1f}  ratio(H/E)={ball.hyperbolic_volume_ratio(r, args.dim):>12.2f}x")


if __name__ == "__main__":
    main()
