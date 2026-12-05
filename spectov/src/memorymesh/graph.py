"""SQLite + NetworkX graph persistence layer for MemoryMesh."""

from __future__ import annotations

import sqlite3
import threading
from collections import deque
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Set, Tuple, Union

import networkx as nx

from .models import (
    ConflictRecord,
    EdgeType,
    MemoryEdge,
    MemoryNode,
    MemoryStatus,
)
from .temporal import context_matches_filter


class MemoryGraph:
    """Directed multi-relational NetworkX graph backed by SQLite persistence."""

    def __init__(self, db_path: Union[str, Path] = ":memory:") -> None:
        self.db_path = str(db_path)
        self._lock = threading.RLock()
        if self.db_path != ":memory:":
            Path(self.db_path).parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(self.db_path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row

        self.nx_graph: nx.MultiDiGraph = nx.MultiDiGraph()
        self._nodes: Dict[str, MemoryNode] = {}
        self._edges: Dict[str, MemoryEdge] = {}
        self._conflicts: Dict[str, ConflictRecord] = {}
        self._tx_depth: int = 0

        self._init_schema()
        self._load_from_db()

    def _rebuild_nx(self) -> None:
        self.nx_graph.clear()
        for node in self._nodes.values():
            self.nx_graph.add_node(
                node.id,
                entity=node.entity,
                slot=node.slot,
                status=node.status.value,
                confidence=node.confidence,
            )
        for edge in self._edges.values():
            self.nx_graph.add_edge(
                edge.source_id,
                edge.target_id,
                key=edge.id,
                edge_type=edge.edge_type.value,
                weight=edge.weight,
            )

    @contextmanager
    def transaction(self) -> Iterator[None]:
        """Execute multiple graph/SQLite mutations atomically."""
        with self._lock:
            is_outermost = self._tx_depth == 0
            nodes_snap = dict(self._nodes) if is_outermost else None
            edges_snap = dict(self._edges) if is_outermost else None
            conflicts_snap = dict(self._conflicts) if is_outermost else None
            self._tx_depth += 1
            try:
                yield
                if is_outermost:
                    self._conn.commit()
            except Exception:
                if is_outermost:
                    self._conn.rollback()
                    assert nodes_snap is not None
                    assert edges_snap is not None
                    assert conflicts_snap is not None
                    self._nodes = nodes_snap
                    self._edges = edges_snap
                    self._conflicts = conflicts_snap
                    self._rebuild_nx()
                raise
            finally:
                self._tx_depth -= 1

    def _init_schema(self) -> None:
        with self._lock:
            cur = self._conn.cursor()
            cur.executescript(
                """
                CREATE TABLE IF NOT EXISTS nodes (
                    id TEXT PRIMARY KEY,
                    entity TEXT NOT NULL,
                    slot TEXT NOT NULL,
                    status TEXT NOT NULL,
                    valid_from TEXT NOT NULL,
                    valid_to TEXT,
                    data_json TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_nodes_entity ON nodes(entity);
                CREATE INDEX IF NOT EXISTS idx_nodes_status ON nodes(status);

                CREATE TABLE IF NOT EXISTS edges (
                    id TEXT PRIMARY KEY,
                    source_id TEXT NOT NULL,
                    target_id TEXT NOT NULL,
                    edge_type TEXT NOT NULL,
                    data_json TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_edges_source ON edges(source_id);
                CREATE INDEX IF NOT EXISTS idx_edges_target ON edges(target_id);

                CREATE TABLE IF NOT EXISTS conflicts (
                    id TEXT PRIMARY KEY,
                    incoming_node_id TEXT NOT NULL,
                    existing_node_id TEXT NOT NULL,
                    data_json TEXT NOT NULL
                );
                """
            )
            self._conn.commit()

    def _load_from_db(self) -> None:
        with self._lock:
            cur = self._conn.cursor()
            for row in cur.execute("SELECT data_json FROM nodes"):
                node = MemoryNode.model_validate_json(row["data_json"])
                self._nodes[node.id] = node
                self.nx_graph.add_node(
                    node.id,
                    entity=node.entity,
                    slot=node.slot,
                    status=node.status.value,
                    confidence=node.confidence,
                )

            for row in cur.execute("SELECT data_json FROM edges"):
                edge = MemoryEdge.model_validate_json(row["data_json"])
                self._edges[edge.id] = edge
                self.nx_graph.add_edge(
                    edge.source_id,
                    edge.target_id,
                    key=edge.id,
                    edge_type=edge.edge_type.value,
                    weight=edge.weight,
                )

            for row in cur.execute("SELECT data_json FROM conflicts"):
                conf = ConflictRecord.model_validate_json(row["data_json"])
                self._conflicts[conf.id] = conf

    def add_node(self, node: MemoryNode) -> MemoryNode:
        """Persist a new MemoryNode into SQLite and the NetworkX graph."""
        with self._lock:
            self._nodes[node.id] = node
            self.nx_graph.add_node(
                node.id,
                entity=node.entity,
                slot=node.slot,
                status=node.status.value,
                confidence=node.confidence,
            )
            self._conn.execute(
                """
                INSERT OR REPLACE INTO nodes (id, entity, slot, status, valid_from, valid_to, data_json)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    node.id,
                    node.entity,
                    node.slot,
                    node.status.value,
                    node.valid_from.isoformat(),
                    node.valid_to.isoformat() if node.valid_to else None,
                    node.model_dump_json(),
                ),
            )
            if self._tx_depth == 0:
                self._conn.commit()
            return node

    def update_node(self, node: MemoryNode) -> MemoryNode:
        """Update an existing MemoryNode in SQLite and NetworkX."""
        return self.add_node(node)

    def get_node(self, node_id: str) -> Optional[MemoryNode]:
        with self._lock:
            return self._nodes.get(node_id)

    def list_nodes(
        self,
        *,
        entity: Optional[str] = None,
        status: Optional[MemoryStatus] = None,
        context: Optional[List[str]] = None,
        include_rejected: bool = True,
    ) -> List[MemoryNode]:
        """List nodes filtered by optional entity, status, and context."""
        with self._lock:
            nodes = list(self._nodes.values())
        if entity:
            target = entity.strip().lower()
            nodes = [n for n in nodes if n.entity.strip().lower() == target]
        if status is not None:
            nodes = [n for n in nodes if n.status == status]
        elif not include_rejected:
            nodes = [n for n in nodes if n.status != MemoryStatus.REJECTED]
        if context:
            nodes = [n for n in nodes if context_matches_filter(n.context, context)]
        nodes.sort(key=lambda n: (n.valid_from, n.ingested_at), reverse=True)
        return nodes

    def find_nodes_by_entity(
        self,
        entity: str,
        *,
        include_rejected: bool = False,
    ) -> List[MemoryNode]:
        """Return all nodes matching an entity name (case-insensitive)."""
        return self.list_nodes(entity=entity, include_rejected=include_rejected)

    def add_edge(self, edge: MemoryEdge) -> MemoryEdge:
        """Persist a directed MemoryEdge into SQLite and NetworkX."""
        with self._lock:
            self._edges[edge.id] = edge
            self.nx_graph.add_edge(
                edge.source_id,
                edge.target_id,
                key=edge.id,
                edge_type=edge.edge_type.value,
                weight=edge.weight,
            )
            self._conn.execute(
                """
                INSERT OR REPLACE INTO edges (id, source_id, target_id, edge_type, data_json)
                VALUES (?, ?, ?, ?, ?)
                """,
                (
                    edge.id,
                    edge.source_id,
                    edge.target_id,
                    edge.edge_type.value,
                    edge.model_dump_json(),
                ),
            )
            if self._tx_depth == 0:
                self._conn.commit()
            return edge

    def get_edges(
        self,
        *,
        node_id: Optional[str] = None,
        edge_type: Optional[EdgeType] = None,
        direction: str = "both",
    ) -> List[MemoryEdge]:
        """Query NetworkX edges connected to `node_id` (or all edges if None)."""
        with self._lock:
            if node_id is None:
                edges = list(self._edges.values())
            elif node_id not in self.nx_graph:
                edges = []
            else:
                edge_ids: List[str] = []
                if direction in ("out", "both"):
                    for _, _, key in self.nx_graph.out_edges(node_id, keys=True):
                        edge_ids.append(key)
                if direction in ("in", "both"):
                    for _, _, key in self.nx_graph.in_edges(node_id, keys=True):
                        edge_ids.append(key)
                seen: Set[str] = set()
                edges = []
                for eid in edge_ids:
                    if eid not in seen and eid in self._edges:
                        seen.add(eid)
                        edges.append(self._edges[eid])
        if edge_type is not None:
            edges = [e for e in edges if e.edge_type == edge_type]
        edges.sort(key=lambda e: e.created_at)
        return edges

    def add_conflict(self, conflict: ConflictRecord) -> ConflictRecord:
        """Persist a ConflictRecord."""
        with self._lock:
            self._conflicts[conflict.id] = conflict
            self._conn.execute(
                """
                INSERT OR REPLACE INTO conflicts (id, incoming_node_id, existing_node_id, data_json)
                VALUES (?, ?, ?, ?)
                """,
                (
                    conflict.id,
                    conflict.incoming_node_id,
                    conflict.existing_node_id,
                    conflict.model_dump_json(),
                ),
            )
            if self._tx_depth == 0:
                self._conn.commit()
            return conflict

    def update_conflict(self, conflict: ConflictRecord) -> ConflictRecord:
        return self.add_conflict(conflict)

    def list_conflicts(
        self,
        *,
        entity: Optional[str] = None,
        unresolved_only: bool = False,
    ) -> List[ConflictRecord]:
        """List logged conflict records, optionally scoped to an entity."""
        with self._lock:
            conflicts = list(self._conflicts.values())
            nodes = self._nodes
        if unresolved_only:
            conflicts = [c for c in conflicts if not c.resolved]
        if entity:
            target = entity.strip().lower()
            filtered: List[ConflictRecord] = []
            for c in conflicts:
                inc = nodes.get(c.incoming_node_id)
                exc = nodes.get(c.existing_node_id)
                if (inc and inc.entity.strip().lower() == target) or (
                    exc and exc.entity.strip().lower() == target
                ):
                    filtered.append(c)
            conflicts = filtered
        conflicts.sort(key=lambda c: c.detected_at, reverse=True)
        return conflicts

    def get_dependencies(
        self,
        node_id: str,
        *,
        edge_types: Optional[Set[EdgeType]] = None,
        direction: str = "out",
        max_depth: int = 3,
    ) -> List[Tuple[MemoryEdge, MemoryNode]]:
        """Traverse directed dependencies from `node_id` via BFS over NetworkX."""
        allowed = edge_types or {EdgeType.DEPENDS_ON}
        visited_nodes: Set[str] = {node_id}
        queue: deque[Tuple[str, int]] = deque([(node_id, 0)])
        results: List[Tuple[MemoryEdge, MemoryNode]] = []

        while queue:
            curr_id, depth = queue.popleft()
            if depth >= max_depth:
                continue
            for edge in self.get_edges(node_id=curr_id, direction=direction):
                if edge.edge_type not in allowed:
                    continue
                neighbor_id = edge.target_id if edge.source_id == curr_id else edge.source_id
                neighbor = self.get_node(neighbor_id)
                if neighbor is None:
                    continue
                results.append((edge, neighbor))
                if neighbor_id not in visited_nodes:
                    visited_nodes.add(neighbor_id)
                    queue.append((neighbor_id, depth + 1))
        return results

    def get_lineage(self, node_id: str, max_depth: int = 10) -> List[MemoryNode]:
        """Follow SUPERSEDES and MODIFIES edges from `node_id` to trace evolution lineage."""
        lineage_edges = {EdgeType.SUPERSEDES, EdgeType.MODIFIES}
        pairs = self.get_dependencies(
            node_id,
            edge_types=lineage_edges,
            direction="out",
            max_depth=max_depth,
        )
        seen: Set[str] = set()
        lineage: List[MemoryNode] = []
        for _, target in pairs:
            if target.id not in seen:
                seen.add(target.id)
                lineage.append(target)
        return lineage

    def get_subgraph(
        self,
        seed: Union[str, List[str]],
        *,
        depth: int = 2,
        include_rejected: bool = False,
    ) -> Dict[str, Any]:
        """Extract a connected NetworkX subgraph around node IDs or an entity name."""
        if isinstance(seed, str):
            if seed in self._nodes:
                seed_ids = [seed]
            else:
                seed_ids = [
                    n.id for n in self.find_nodes_by_entity(seed, include_rejected=include_rejected)
                ]
        else:
            seed_ids = list(seed)

        undirected = self.nx_graph.to_undirected(as_view=True)
        visited: Set[str] = set()
        for sid in seed_ids:
            if sid not in undirected:
                continue
            ego = nx.ego_graph(undirected, sid, radius=depth)
            for nid in ego.nodes:
                node = self.get_node(nid)
                if node is None:
                    continue
                if not include_rejected and node.status == MemoryStatus.REJECTED:
                    continue
                visited.add(nid)

        sub_nodes = [self._nodes[nid] for nid in visited if nid in self._nodes]
        sub_edges = [
            e
            for e in self._edges.values()
            if e.source_id in visited and e.target_id in visited
        ]
        return {
            "nodes": [n.model_dump(mode="json") for n in sub_nodes],
            "edges": [e.model_dump(mode="json") for e in sub_edges],
        }

    def stats(self) -> Dict[str, int]:
        """Return live node, edge, and conflict counts by status."""
        with self._lock:
            nodes = list(self._nodes.values())
            edges = list(self._edges.values())
            conflicts = list(self._conflicts.values())
        return {
            "total_nodes": len(nodes),
            "current": sum(1 for n in nodes if n.status == MemoryStatus.CURRENT),
            "historical": sum(1 for n in nodes if n.status == MemoryStatus.HISTORICAL),
            "disputed": sum(1 for n in nodes if n.status == MemoryStatus.DISPUTED),
            "rejected": sum(1 for n in nodes if n.status == MemoryStatus.REJECTED),
            "total_edges": len(edges),
            "total_conflicts": len(conflicts),
            "unresolved_conflicts": sum(1 for c in conflicts if not c.resolved),
        }

    def export_json(self) -> Dict[str, Any]:
        """Export the full graph, conflicts, and summary stats as JSON-serializable dict."""
        with self._lock:
            nodes = [n.model_dump(mode="json") for n in self._nodes.values()]
            edges = [e.model_dump(mode="json") for e in self._edges.values()]
            conflicts = [c.model_dump(mode="json") for c in self._conflicts.values()]
        return {
            "stats": self.stats(),
            "nodes": nodes,
            "edges": edges,
            "conflicts": conflicts,
        }

    def clear(self) -> None:
        """Delete all nodes, edges, and conflicts from NetworkX, memory, and SQLite."""
        with self._lock:
            self._nodes.clear()
            self._edges.clear()
            self._conflicts.clear()
            self.nx_graph.clear()
            self._conn.executescript("DELETE FROM nodes; DELETE FROM edges; DELETE FROM conflicts;")
            self._conn.commit()

    def close(self) -> None:
        with self._lock:
            self._conn.close()
