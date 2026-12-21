"""Optional MCP server exposing HyperFractal-Atlas tools to Claude Code / Codex.

Designed as a drop-in companion to Irys's `@iqidis/blackboard-mcp` with geometry
diagnostics, Poincaré geodesic distance, conformal abstention checks, and strict
SHA-256 byte-verified provenance expansion.
"""

from __future__ import annotations

import json
import numpy as np

from .blackboard import ProvenanceBlackboard
from .conformal import ConformalAbstainer
from .curvature import diagnose_geometry
from .geometry import PoincareBall


def create_server():
    """Instantiate FastMCP server if `mcp` is installed."""
    from mcp.server.fastmcp import FastMCP  # type: ignore

    mcp = FastMCP("hyperfractal-atlas")

    @mcp.tool()
    def poincare_distance(u: list[float], v: list[float], c: float = 1.0) -> str:
        """Compute exact geodesic distance d_c(u, v) on the Poincaré ball B^d_c."""
        ball = PoincareBall(c=c)
        d = float(ball.distance(np.array(u), np.array(v)))
        return json.dumps({"curvature": -c, "distance": d})

    @mcp.tool()
    def diagnose_graph_geometry(adjacency_matrix: list[list[float]]) -> str:
        """Compute Gromov delta, Ollivier-Ricci curvature, Fiedler value & recommended manifold."""
        adj = np.asarray(adjacency_matrix, dtype=np.float64)
        diag = diagnose_geometry(adj)
        return json.dumps(diag.__dict__, indent=2)

    @mcp.tool()
    def conformal_abstention_check(
        calibration_distances: list[float], query_distance: float, alpha: float = 0.10
    ) -> str:
        """Return distribution-free conformal p-value and IN_MEMORY / NOT_IN_MEMORY decision."""
        ab = ConformalAbstainer(alpha=alpha).fit(np.asarray(calibration_distances, dtype=np.float64))
        p_val = ab.p_value(query_distance)
        in_mem = bool(ab.predict_in_memory(np.array([query_distance]))[0])
        return json.dumps(
            {
                "decision": "IN_MEMORY" if in_mem else "NOT_IN_MEMORY",
                "conformal_p_value": p_val,
                "threshold_q_hat": ab.threshold_,
                "alpha": alpha,
                "nominal_coverage": 1.0 - alpha,
            }
        )

    @mcp.tool()
    def verify_blackboard_claim(blackboard_path: str, claim_id: str) -> str:
        """Expand a claim from a JSON blackboard after strict SHA-256 byte verification."""
        bb = ProvenanceBlackboard(blackboard_path)
        text = bb.expand_claim(claim_id)
        return json.dumps({"claim_id": claim_id, "status": "VERIFIED", "bytes_text": text})

    return mcp


def main() -> None:
    server = create_server()
    server.run()


if __name__ == "__main__":
    main()
