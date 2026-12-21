"""Byte-verified persistent JSON Blackboard compatible with Irys Stateful Swarms.

Every fact/claim/embedding node stored on the blackboard carries:
- A strict byte-offset span [start_byte, end_byte) into a source file
- A SHA-256 digest of the exact raw bytes
- Optional Poincaré coordinates & conformal abstention p-value

Strict verification invariant (addresses Latent-Space-Reasoning Issue #9):
ANY byte corruption, length mismatch, missing file, or digest mismatch raises
ValueError immediately—never silently returns stale or tampered evidence.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import hashlib
import json
from pathlib import Path
from typing import Any


class BlackboardError(ValueError):
    """Raised when a blackboard source row or provenance anchor fails verification."""


@dataclass(frozen=True)
class ByteAnchor:
    """Immutable byte-offset + SHA-256 provenance anchor."""

    source_path: str
    start_byte: int
    end_byte: int
    sha256: str
    excerpt: str = ""

    def __post_init__(self) -> None:
        if self.start_byte < 0 or self.end_byte < self.start_byte:
            raise BlackboardError(
                f"Invalid byte span [{self.start_byte}, {self.end_byte}) for {self.source_path}"
            )
        if len(self.sha256) != 64:
            raise BlackboardError(f"Invalid SHA-256 length ({len(self.sha256)})")


@dataclass
class BlackboardClaim:
    """Typed claim stored in the persistent blackboard."""

    claim_id: str
    topic: str
    statement: str
    anchor: ByteAnchor
    poincare_coords: list[float] = field(default_factory=list)
    conformal_p_value: float | None = None
    status: str = "VERIFIED"


def anchor_bytes(source_path: str | Path, start_byte: int, end_byte: int) -> ByteAnchor:
    """Create a cryptographic ByteAnchor for raw bytes [start_byte, end_byte)."""
    path = Path(source_path)
    if not path.is_file():
        raise BlackboardError(f"Source file not found: {path}")
    raw = path.read_bytes()
    if start_byte < 0 or end_byte > len(raw) or end_byte < start_byte:
        raise BlackboardError(
            f"Byte span [{start_byte}, {end_byte}) out of bounds for {path} (len={len(raw)})"
        )
    slice_bytes = raw[start_byte:end_byte]
    digest = hashlib.sha256(slice_bytes).hexdigest()
    excerpt = slice_bytes.decode("utf-8", errors="replace")[:200]
    return ByteAnchor(
        source_path=str(path),
        start_byte=start_byte,
        end_byte=end_byte,
        sha256=digest,
        excerpt=excerpt,
    )


def verify_anchor(anchor: ByteAnchor) -> bytes:
    """Verify a ByteAnchor against live disk bytes. Raises BlackboardError (ValueError) on tamper."""
    path = Path(anchor.source_path)
    if not path.is_file():
        raise BlackboardError(f"Missing source file: {anchor.source_path}")
    raw = path.read_bytes()
    if anchor.end_byte > len(raw):
        raise BlackboardError(
            f"Corrupted source row: span end {anchor.end_byte} exceeds file length {len(raw)}"
        )
    slice_bytes = raw[anchor.start_byte : anchor.end_byte]
    actual = hashlib.sha256(slice_bytes).hexdigest()
    if actual != anchor.sha256:
        raise BlackboardError(
            f"SHA-256 verification failed for {anchor.source_path}"
            f"[{anchor.start_byte}:{anchor.end_byte}]: expected {anchor.sha256}, got {actual}"
        )
    return slice_bytes


class ProvenanceBlackboard:
    """Plain-JSON persistent typed blackboard (zero DB, zero external service)."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.claims: dict[str, BlackboardClaim] = {}
        self.meta: dict[str, Any] = {"schema": "hyperfractal-blackboard/v1"}
        if self.path.is_file():
            self.load()

    def add_claim(
        self,
        claim_id: str,
        topic: str,
        statement: str,
        anchor: ByteAnchor,
        *,
        poincare_coords: list[float] | None = None,
        conformal_p_value: float | None = None,
    ) -> BlackboardClaim:
        # Enforce verification on write so unverified rows cannot enter memory.
        verify_anchor(anchor)
        claim = BlackboardClaim(
            claim_id=claim_id,
            topic=topic,
            statement=statement,
            anchor=anchor,
            poincare_coords=list(poincare_coords or []),
            conformal_p_value=conformal_p_value,
            status="VERIFIED",
        )
        self.claims[claim_id] = claim
        return claim

    def verify_all(self) -> dict[str, bool]:
        """Verify every stored claim anchor. Raises BlackboardError on the first corrupted row."""
        results: dict[str, bool] = {}
        for cid, claim in self.claims.items():
            verify_anchor(claim.anchor)
            results[cid] = True
        return results

    def expand_claim(self, claim_id: str) -> str:
        """Byte-verified evidence expansion for a claim (raises ValueError on corruption)."""
        if claim_id not in self.claims:
            raise KeyError(f"Unknown claim_id: {claim_id}")
        raw = verify_anchor(self.claims[claim_id].anchor)
        return raw.decode("utf-8", errors="replace")

    def save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "meta": self.meta,
            "claims": {cid: asdict(c) for cid, c in self.claims.items()},
        }
        tmp = self.path.with_suffix(self.path.suffix + ".tmp")
        tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        tmp.replace(self.path)

    def load(self) -> None:
        data = json.loads(self.path.read_text(encoding="utf-8"))
        self.meta = data.get("meta", self.meta)
        self.claims = {}
        for cid, row in data.get("claims", {}).items():
            anchor = ByteAnchor(**row["anchor"])
            self.claims[cid] = BlackboardClaim(
                claim_id=row["claim_id"],
                topic=row["topic"],
                statement=row["statement"],
                anchor=anchor,
                poincare_coords=row.get("poincare_coords", []),
                conformal_p_value=row.get("conformal_p_value"),
                status=row.get("status", "VERIFIED"),
            )
