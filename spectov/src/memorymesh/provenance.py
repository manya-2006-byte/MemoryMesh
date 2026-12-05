"""Source provenance, reliability weighting, confidence scoring, and citations."""

from __future__ import annotations

from datetime import datetime
from typing import Iterable, List, Optional

from .models import (
    Citation,
    ConfidenceBreakdown,
    MemoryNode,
    MemoryStatus,
    MutationRecord,
    Provenance,
    SourceType,
    utc_now,
)

SOURCE_RELIABILITY_DEFAULTS: dict[SourceType, float] = {
    SourceType.TELEMETRY: 0.95,
    SourceType.DEPLOYMENT_LOG: 0.92,
    SourceType.OFFICIAL_DOC: 0.90,
    SourceType.RUNBOOK: 0.88,
    SourceType.ENGINEER: 0.85,
    SourceType.MEETING_NOTES: 0.72,
    SourceType.LLM_EXTRACTION: 0.68,
    SourceType.SLACK: 0.65,
    SourceType.UNKNOWN: 0.50,
    SourceType.RUMOR: 0.22,
}


def default_reliability(source_type: SourceType) -> float:
    """Return baseline reliability weight for a given source type."""
    return SOURCE_RELIABILITY_DEFAULTS.get(source_type, 0.50)


def build_provenance(
    *,
    source_name: str,
    source_type: SourceType = SourceType.ENGINEER,
    reliability: Optional[float] = None,
    timestamp: Optional[datetime] = None,
    evidence_snippet: str = "",
    source_id: Optional[str] = None,
) -> Provenance:
    """Construct a Provenance record with defaults for reliability and timestamp."""
    rel = default_reliability(source_type) if reliability is None else float(reliability)
    rel = max(0.0, min(1.0, rel))
    kwargs: dict = {
        "source_name": source_name,
        "source_type": source_type,
        "reliability": rel,
        "timestamp": timestamp or utc_now(),
        "evidence_snippet": evidence_snippet,
    }
    if source_id:
        kwargs["source_id"] = source_id
    return Provenance(**kwargs)


def compute_confidence(
    provenance: Provenance,
    *,
    corroborations: int = 0,
    temporal_fit: float = 1.0,
    context_tags: Optional[List[str]] = None,
    is_disputed: bool = False,
) -> ConfidenceBreakdown:
    """Compute a transparent, bounded confidence score (0.0-1.0) from provenance and fit."""
    source_rel = max(0.0, min(1.0, provenance.reliability))
    corrob_bonus = min(0.18, max(0, corroborations) * 0.06)
    t_fit = max(0.0, min(1.0, temporal_fit))
    ctx_spec = 1.0 if (context_tags and len(context_tags) > 0) else 0.92
    dispute_pen = 0.22 if is_disputed else 0.0

    raw = (
        source_rel * (0.85 + 0.15 * t_fit) * (0.95 + 0.05 * ctx_spec)
        + corrob_bonus
        - dispute_pen
    )
    final_score = round(max(0.0, min(1.0, raw)), 4)
    return ConfidenceBreakdown(
        source_reliability=round(source_rel, 4),
        corroboration_bonus=round(corrob_bonus, 4),
        temporal_fit=round(t_fit, 4),
        context_specificity=round(ctx_spec, 4),
        dispute_penalty=round(dispute_pen, 4),
        final_score=final_score,
    )


def record_mutation(
    node: MemoryNode,
    *,
    action: str,
    reason: str,
    actor: str = "memorymesh_engine",
    previous_status: Optional[MemoryStatus] = None,
    new_status: Optional[MemoryStatus] = None,
    related_node_id: Optional[str] = None,
    timestamp: Optional[datetime] = None,
) -> MutationRecord:
    """Append an immutable audit mutation entry to a MemoryNode."""
    entry = MutationRecord(
        timestamp=timestamp or utc_now(),
        action=action,
        actor=actor,
        reason=reason,
        previous_status=previous_status,
        new_status=new_status,
        related_node_id=related_node_id,
    )
    node.mutation_history.append(entry)
    return entry


def format_citation(node: MemoryNode) -> Citation:
    """Create a structured and human-readable provenance citation for a node."""
    prov = node.provenance
    ts_str = prov.timestamp.strftime("%Y-%m-%dT%H:%M:%SZ")
    snippet = prov.evidence_snippet or node.content
    formatted = (
        f"[{prov.source_id}] {prov.source_name} "
        f"({prov.source_type.value}, {ts_str}, rel={prov.reliability:.2f}): "
        f"\"{snippet}\""
    )
    return Citation(
        node_id=node.id,
        entity=node.entity,
        status=node.status,
        source_id=prov.source_id,
        source_name=prov.source_name,
        source_type=prov.source_type,
        reliability=prov.reliability,
        timestamp=prov.timestamp,
        evidence_snippet=snippet,
        formatted=formatted,
    )


def format_citations(nodes: Iterable[MemoryNode]) -> List[Citation]:
    """Deduplicate by node id and format citations for retrieved nodes."""
    seen: set[str] = set()
    citations: List[Citation] = []
    for node in nodes:
        if node.id in seen:
            continue
        seen.add(node.id)
        citations.append(format_citation(node))
    return citations
