"""Context-aware, temporal, and dependency-aware retrieval for MemoryMesh."""

from __future__ import annotations

import re
from typing import List, Set, Tuple

from .graph import MemoryGraph
from .models import (
    ConflictWarning,
    DependencyItem,
    EdgeType,
    MemoryNode,
    QueryRequest,
    QueryResponse,
)
from .provenance import format_citations
from .temporal import context_overlap_score, is_valid_at, normalize_dt


def _tokenize(text: str) -> Set[str]:
    return {t for t in re.findall(r"[a-z0-9_.:-]+", text.lower()) if len(t) > 1}


class MemoryRetriever:
    """Retrieves active facts, historical transitions, dependencies, and conflict warnings."""

    def __init__(self, graph: MemoryGraph) -> None:
        self.graph = graph

    def query(self, request: QueryRequest) -> QueryResponse:
        """Execute a context-aware, optional point-in-time retrieval query."""
        as_of = normalize_dt(request.as_of)
        ctx = request.context or []
        q_tokens = _tokenize(request.query)
        target_entity = request.entity.strip().lower() if request.entity else None

        all_nodes = self.graph.list_nodes(include_rejected=False)
        scored_active: List[Tuple[float, MemoryNode]] = []
        scored_historical: List[Tuple[float, MemoryNode]] = []

        for node in all_nodes:
            ctx_score = context_overlap_score(node.context, ctx)
            if ctx_score == 0.0:
                continue

            entity_lower = node.entity.lower()
            node_tokens = _tokenize(f"{node.entity} {node.slot} {node.value} {node.content}")
            overlap = len(q_tokens & node_tokens)
            entity_match = (
                (target_entity is not None and entity_lower == target_entity)
                or entity_lower in request.query.lower()
            )

            if not entity_match and overlap == 0:
                continue

            lexical_score = (overlap / max(1, len(q_tokens))) + (0.65 if entity_match else 0.0)
            total_score = lexical_score * 0.55 + ctx_score * 0.25 + node.confidence * 0.20

            if is_valid_at(node, as_of=as_of):
                scored_active.append((total_score, node))
            elif request.include_historical:
                if as_of is None or node.valid_from <= as_of:
                    scored_historical.append((total_score, node))

        scored_active.sort(key=lambda pair: (pair[0], pair[1].valid_from), reverse=True)
        scored_historical.sort(key=lambda pair: (pair[1].valid_from, pair[0]), reverse=True)

        active_facts = [n for _, n in scored_active[: request.limit]]
        historical_transitions = [n for _, n in scored_historical[: request.limit]]

        dependencies: List[DependencyItem] = []
        seen_dep_edges: Set[str] = set()
        involved_node_ids: Set[str] = {n.id for n in active_facts} | {
            n.id for n in historical_transitions
        }
        involved_entities: Set[str] = {n.entity.lower() for n in active_facts}

        if request.include_dependencies:
            for fact in active_facts:
                deps = self.graph.get_dependencies(
                    fact.id,
                    edge_types={EdgeType.DEPENDS_ON},
                    direction="out",
                    max_depth=2,
                )
                for edge, dep_node in deps:
                    if edge.id in seen_dep_edges:
                        continue
                    if not is_valid_at(dep_node, as_of=as_of):
                        continue
                    seen_dep_edges.add(edge.id)
                    involved_node_ids.add(dep_node.id)
                    involved_entities.add(dep_node.entity.lower())
                    dependencies.append(
                        DependencyItem(
                            from_node_id=edge.source_id,
                            to_node_id=edge.target_id,
                            edge_type=edge.edge_type,
                            from_entity=fact.entity,
                            to_entity=dep_node.entity,
                            to_content=dep_node.content,
                            to_status=dep_node.status,
                            rationale=edge.rationale,
                        )
                    )

        conflict_warnings: List[ConflictWarning] = []
        seen_conflicts: Set[str] = set()
        for conflict in self.graph.list_conflicts(unresolved_only=True):
            if conflict.id in seen_conflicts:
                continue
            inc = self.graph.get_node(conflict.incoming_node_id)
            exc = self.graph.get_node(conflict.existing_node_id)
            touches_result = (
                conflict.incoming_node_id in involved_node_ids
                or conflict.existing_node_id in involved_node_ids
                or (inc and inc.entity.lower() in involved_entities)
                or (exc and exc.entity.lower() in involved_entities)
            )
            if touches_result:
                seen_conflicts.add(conflict.id)
                ent = (inc.entity if inc else None) or (exc.entity if exc else "Unknown")
                conflict_warnings.append(
                    ConflictWarning(
                        conflict_id=conflict.id,
                        severity=conflict.severity,
                        entity=ent,
                        message=conflict.explanation,
                        node_ids=[conflict.incoming_node_id, conflict.existing_node_id],
                    )
                )

        citations = format_citations(active_facts + historical_transitions)
        answer = self._synthesize_answer(
            request=request,
            active_facts=active_facts,
            historical_transitions=historical_transitions,
            dependencies=dependencies,
            conflict_warnings=conflict_warnings,
        )

        return QueryResponse(
            query=request.query,
            as_of=as_of,
            context_filter=ctx,
            active_facts=active_facts,
            historical_transitions=historical_transitions,
            dependencies=dependencies,
            conflict_warnings=conflict_warnings,
            citations=citations,
            synthesized_answer=answer,
            total_candidates=len(scored_active) + len(scored_historical),
        )

    @staticmethod
    def _synthesize_answer(
        *,
        request: QueryRequest,
        active_facts: List[MemoryNode],
        historical_transitions: List[MemoryNode],
        dependencies: List[DependencyItem],
        conflict_warnings: List[ConflictWarning],
    ) -> str:
        if not active_facts and not historical_transitions:
            return f"No matching memories found for '{request.query}'."

        parts: List[str] = []
        if request.as_of:
            parts.append(f"[As of {request.as_of.strftime('%Y-%m-%d %H:%M UTC')}]")

        if active_facts:
            top = active_facts[:3]
            fact_lines = []
            for n in top:
                if request.as_of:
                    status_tag = (
                        f"valid_as_of (now {n.status.value})"
                        if n.status.value != "current"
                        else "valid_as_of"
                    )
                else:
                    status_tag = n.status.value
                fact_lines.append(
                    f"{n.content} [{status_tag}, conf={n.confidence:.2f}"
                    + (f", ctx={','.join(n.context)}" if n.context else "")
                    + "]"
                )
            parts.append("Active: " + " | ".join(fact_lines))

        if historical_transitions:
            hist_preview = "; ".join(
                f"{n.content} (valid until {n.valid_to.strftime('%Y-%m-%d') if n.valid_to else 'N/A'})"
                for n in historical_transitions[:2]
            )
            parts.append(f"History: {hist_preview}")

        if dependencies:
            dep_preview = "; ".join(
                f"{d.from_entity} -> {d.to_entity} ({d.to_content})"
                for d in dependencies[:2]
            )
            parts.append(f"Dependencies: {dep_preview}")

        if conflict_warnings:
            parts.append(
                f"WARNING: {len(conflict_warnings)} unresolved conflict(s) detected."
            )

        return " ".join(parts)
