"""Temporal validity, context-scope matching, point-in-time resolution, and timelines."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import TYPE_CHECKING, Dict, Iterable, List, Optional, Tuple

from .models import (
    EdgeType,
    EntityTimelineResponse,
    MemoryNode,
    MemoryStatus,
    TimelineEntry,
)

if TYPE_CHECKING:
    from .graph import MemoryGraph


_BARE_TAG_NAMESPACES: Dict[str, str] = {
    "prod": "env",
    "production": "env",
    "staging": "env",
    "stage": "env",
    "dev": "env",
    "development": "env",
    "test": "env",
    "qa": "env",
    "local": "env",
    "us-east": "region",
    "us-west": "region",
    "eu-west": "region",
    "eu-central": "region",
    "ap-south": "region",
}


def normalize_dt(dt: Optional[datetime]) -> Optional[datetime]:
    """Ensure datetimes are timezone-aware UTC."""
    if dt is None:
        return None
    if dt.tzinfo is None:
        return dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def parse_context_tags(tags: Iterable[str]) -> Tuple[Dict[str, set[str]], set[str]]:
    """Split context tags into namespaced key->values and unnamespaced tags."""
    namespaced: Dict[str, set[str]] = {}
    bare: set[str] = set()
    for raw in tags:
        tag = raw.strip().lower()
        if not tag:
            continue
        if ":" in tag:
            key, val = tag.split(":", 1)
            namespaced.setdefault(key.strip(), set()).add(val.strip())
        elif tag in _BARE_TAG_NAMESPACES:
            key = _BARE_TAG_NAMESPACES[tag]
            namespaced.setdefault(key, set()).add(tag)
        else:
            bare.add(tag)
    return namespaced, bare


def contexts_disjoint(ctx_a: List[str], ctx_b: List[str]) -> bool:
    """Return True if two context scopes represent non-overlapping contexts.

    Examples:
        - ['env:prod'] vs ['env:staging'] -> True (disjoint)
        - ['env:prod'] vs ['env:prod', 'team:platform'] -> False (overlapping)
        - [] vs ['env:prod'] -> False (global overlaps specific unless separated)
        - ['team:alpha'] vs ['team:beta'] -> True (disjoint)
    """
    if not ctx_a or not ctx_b:
        return False

    ns_a, bare_a = parse_context_tags(ctx_a)
    ns_b, bare_b = parse_context_tags(ctx_b)

    shared_keys = set(ns_a.keys()) & set(ns_b.keys())
    for key in shared_keys:
        if not (ns_a[key] & ns_b[key]):
            return True

    # If both specify tags and share neither any namespaced pair nor any bare tag
    all_a = {f"{k}:{v}" for k, vals in ns_a.items() for v in vals} | bare_a
    all_b = {f"{k}:{v}" for k, vals in ns_b.items() for v in vals} | bare_b
    if all_a and all_b and not (all_a & all_b):
        # If they specify orthogonal dimensions (e.g. env:prod vs team:payments)
        # without sharing a key, check if both are bare or share no dimensions.
        if not shared_keys and (bare_a and bare_b):
            return True
    return False


def context_matches_filter(node_ctx: List[str], filter_ctx: List[str]) -> bool:
    """Return True if a node's context satisfies a retrieval context filter."""
    if not filter_ctx:
        return True
    if not node_ctx:
        # Global facts apply across contexts unless a disjoint check says otherwise
        return True
    return not contexts_disjoint(node_ctx, filter_ctx)


def context_overlap_score(node_ctx: List[str], filter_ctx: List[str]) -> float:
    """Score how closely a node's context matches a filter (0.0 to 1.0)."""
    if not filter_ctx:
        return 1.0
    if contexts_disjoint(node_ctx, filter_ctx):
        return 0.0
    if not node_ctx:
        return 0.65  # global fallback
    set_a = {t.strip().lower() for t in node_ctx}
    set_b = {t.strip().lower() for t in filter_ctx}
    overlap = len(set_a & set_b)
    return 0.7 + 0.3 * (overlap / max(1, len(set_b)))


def is_valid_at(node: MemoryNode, as_of: Optional[datetime] = None) -> bool:
    """Determine whether a node is valid at `as_of` (or currently if None)."""
    if node.status == MemoryStatus.REJECTED:
        return False
    if as_of is None:
        return node.status in (MemoryStatus.CURRENT, MemoryStatus.DISPUTED) and node.valid_to is None

    target = normalize_dt(as_of)
    assert target is not None
    if node.valid_from > target:
        return False
    if node.valid_to is not None and target >= node.valid_to:
        return False
    return True


def resolve_as_of(
    nodes: Iterable[MemoryNode],
    as_of: Optional[datetime] = None,
    context: Optional[List[str]] = None,
) -> List[MemoryNode]:
    """Return all non-rejected nodes valid at `as_of` matching optional context."""
    ctx = context or []
    result = [
        n
        for n in nodes
        if is_valid_at(n, as_of) and context_matches_filter(n.context, ctx)
    ]
    result.sort(key=lambda n: (n.valid_from, n.confidence), reverse=True)
    return result


def filter_active(
    nodes: Iterable[MemoryNode],
    context: Optional[List[str]] = None,
) -> List[MemoryNode]:
    """Return currently active (`current` or `disputed`) nodes."""
    return resolve_as_of(nodes, as_of=None, context=context)


def filter_historical(
    nodes: Iterable[MemoryNode],
    context: Optional[List[str]] = None,
) -> List[MemoryNode]:
    """Return historically superseded/modified nodes."""
    ctx = context or []
    result = [
        n
        for n in nodes
        if n.status == MemoryStatus.HISTORICAL and context_matches_filter(n.context, ctx)
    ]
    result.sort(key=lambda n: n.valid_from, reverse=True)
    return result


def build_entity_timeline(
    graph: "MemoryGraph",
    entity: str,
    context: Optional[List[str]] = None,
) -> EntityTimelineResponse:
    """Build a chronological state-transition timeline for an entity."""
    ctx = context or []
    all_nodes = graph.find_nodes_by_entity(entity, include_rejected=False)
    filtered = [n for n in all_nodes if context_matches_filter(n.context, ctx)]
    filtered.sort(key=lambda n: (n.valid_from, n.ingested_at))

    current_facts = [n for n in filtered if n.status == MemoryStatus.CURRENT]
    disputed_facts = [n for n in filtered if n.status == MemoryStatus.DISPUTED]
    historical_facts = [n for n in filtered if n.status == MemoryStatus.HISTORICAL]

    entries: List[TimelineEntry] = []
    for node in filtered:
        incoming_edges = graph.get_edges(node_id=node.id, direction="in")
        transition_sources: List[str] = []
        transition_types: List[str] = []
        for edge in incoming_edges:
            if edge.edge_type in (EdgeType.SUPERSEDES, EdgeType.MODIFIES, EdgeType.CONTRADICTS):
                transition_sources.append(edge.source_id)
                transition_types.append(edge.edge_type.value)

        entries.append(
            TimelineEntry(
                node_id=node.id,
                content=node.content,
                slot=node.slot,
                value=node.value,
                status=node.status,
                context=node.context,
                valid_from=node.valid_from,
                valid_to=node.valid_to,
                confidence=node.confidence,
                source_name=node.provenance.source_name,
                source_type=node.provenance.source_type,
                transitions_to=transition_sources,
                transition_types=transition_types,
            )
        )

    conflicts = graph.list_conflicts(entity=entity)
    return EntityTimelineResponse(
        entity=entity,
        context_filter=ctx,
        current_facts=current_facts,
        disputed_facts=disputed_facts,
        historical_facts=historical_facts,
        timeline=entries,
        conflicts=conflicts,
    )
