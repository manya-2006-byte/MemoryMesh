"""Comprehensive unit and integration tests for SpectoV – MemoryMesh."""

from __future__ import annotations

import sys
from datetime import datetime, timezone
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

SRC_DIR = Path(__file__).resolve().parents[1] / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from memorymesh import (  # noqa: E402
    DecisionType,
    EdgeType,
    MemoryEngine,
    MemoryGraph,
    MemoryIngestInput,
    MemoryRetriever,
    MemoryStatus,
    QueryRequest,
    SourceType,
    build_entity_timeline,
    format_citation,
)
from memorymesh.api import create_app  # noqa: E402


def dt(year: int, month: int, day: int, hour: int = 10, minute: int = 0) -> datetime:
    return datetime(year, month, day, hour, minute, tzinfo=timezone.utc)


def test_replace_migration_and_temporal_resolution() -> None:
    graph = MemoryGraph(":memory:")
    engine = MemoryEngine(graph=graph)
    retriever = MemoryRetriever(graph=graph)

    r1 = engine.ingest(
        MemoryIngestInput(
            content="Server A uses Python 3.10.",
            entity="Server A",
            context=["env:prod"],
            source_name="inventory",
            source_type=SourceType.OFFICIAL_DOC,
            timestamp=dt(2026, 1, 10),
        )
    )
    assert r1.decision == DecisionType.ADD
    assert r1.node.status == MemoryStatus.CURRENT

    r2 = engine.ingest(
        MemoryIngestInput(
            content="Server A migrated to Python 3.12.",
            entity="Server A",
            context=["env:prod"],
            source_name="deploy-log",
            source_type=SourceType.DEPLOYMENT_LOG,
            timestamp=dt(2026, 3, 1),
        )
    )
    assert r2.decision == DecisionType.REPLACE
    assert r2.node.status == MemoryStatus.CURRENT
    assert any(e.edge_type == EdgeType.SUPERSEDES and e.target_id == r1.node.id for e in r2.edges_created)

    old_node = graph.get_node(r1.node.id)
    assert old_node is not None
    assert old_node.status == MemoryStatus.HISTORICAL
    assert old_node.valid_to == dt(2026, 3, 1)

    # Point-in-time query before migration sees Python 3.10
    as_of_feb = retriever.query(
        QueryRequest(query="Server A Python version", as_of=dt(2026, 2, 1))
    )
    assert len(as_of_feb.active_facts) == 1
    assert "3.10" in as_of_feb.active_facts[0].content

    # Current query sees Python 3.12 as active and 3.10 in historical_transitions
    current = retriever.query(QueryRequest(query="Server A Python version"))
    assert len(current.active_facts) == 1
    assert "3.12" in current.active_facts[0].content
    assert any("3.10" in h.content for h in current.historical_transitions)

    # Timeline order
    tl = build_entity_timeline(graph, "Server A")
    assert len(tl.timeline) == 2
    assert tl.timeline[0].status == MemoryStatus.HISTORICAL
    assert tl.timeline[1].status == MemoryStatus.CURRENT


def test_modify_refinement_preserves_history_and_creates_modifies_edge() -> None:
    graph = MemoryGraph(":memory:")
    engine = MemoryEngine(graph=graph)

    r1 = engine.ingest(
        MemoryIngestInput(
            content="Server A uses Python 3.12.",
            entity="Server A",
            context=["env:prod"],
            source_name="deploy-log",
            source_type=SourceType.DEPLOYMENT_LOG,
            timestamp=dt(2026, 3, 1, 10),
        )
    )
    r2 = engine.ingest(
        MemoryIngestInput(
            content="Server A uses Python 3.12 with uvloop async worker.",
            entity="Server A",
            context=["env:prod"],
            source_name="sre-alice",
            source_type=SourceType.ENGINEER,
            timestamp=dt(2026, 3, 2, 10),
        )
    )

    assert r2.decision == DecisionType.MODIFY
    assert r2.node.status == MemoryStatus.CURRENT
    assert any(e.edge_type == EdgeType.MODIFIES and e.target_id == r1.node.id for e in r2.edges_created)
    prior = graph.get_node(r1.node.id)
    assert prior is not None
    assert prior.status == MemoryStatus.HISTORICAL
    assert any(m.action == "MODIFIED" for m in prior.mutation_history)


def test_coexist_context_isolation_does_not_overwrite() -> None:
    graph = MemoryGraph(":memory:")
    engine = MemoryEngine(graph=graph)
    retriever = MemoryRetriever(graph=graph)

    prod = engine.ingest(
        MemoryIngestInput(
            content="Payment Gateway uses Live Stripe v3.",
            entity="Payment Gateway",
            context=["env:prod", "team:payments"],
            source_name="runbook",
            source_type=SourceType.RUNBOOK,
            timestamp=dt(2026, 2, 1),
        )
    )
    staging = engine.ingest(
        MemoryIngestInput(
            content="Payment Gateway uses Sandbox Stripe Mock.",
            entity="Payment Gateway",
            context=["env:staging", "team:payments"],
            source_name="qa-doc",
            source_type=SourceType.OFFICIAL_DOC,
            timestamp=dt(2026, 2, 2),
        )
    )

    assert staging.decision == DecisionType.COEXIST
    assert staging.node.status == MemoryStatus.CURRENT
    assert graph.get_node(prod.node.id).status == MemoryStatus.CURRENT  # type: ignore[union-attr]
    assert any(e.edge_type == EdgeType.COEXISTS_WITH for e in staging.edges_created)

    prod_res = retriever.query(QueryRequest(query="Payment Gateway", context=["env:prod"]))
    stag_res = retriever.query(QueryRequest(query="Payment Gateway", context=["env:staging"]))
    assert len(prod_res.active_facts) == 1
    assert "Live Stripe" in prod_res.active_facts[0].content
    assert len(stag_res.active_facts) == 1
    assert "Sandbox Stripe" in stag_res.active_facts[0].content


def test_contradiction_disputed_and_authoritative_resolution() -> None:
    graph = MemoryGraph(":memory:")
    engine = MemoryEngine(graph=graph)
    retriever = MemoryRetriever(graph=graph)

    r1 = engine.ingest(
        MemoryIngestInput(
            content="Auth Service token TTL is 15 minutes.",
            entity="Auth Service",
            context=["env:prod"],
            source_name="slack-ops",
            source_type=SourceType.SLACK,
            reliability=0.68,
            timestamp=dt(2026, 3, 5, 10, 0),
        )
    )
    r2 = engine.ingest(
        MemoryIngestInput(
            content="Auth Service token TTL is 60 minutes.",
            entity="Auth Service",
            context=["env:prod"],
            source_name="meeting-notes",
            source_type=SourceType.MEETING_NOTES,
            reliability=0.72,
            timestamp=dt(2026, 3, 5, 10, 20),
        )
    )

    assert r2.decision == DecisionType.COEXIST
    assert r2.node.status == MemoryStatus.DISPUTED
    assert graph.get_node(r1.node.id).status == MemoryStatus.DISPUTED  # type: ignore[union-attr]
    assert any(e.edge_type == EdgeType.CONTRADICTS for e in r2.edges_created)
    assert r2.confidence_breakdown.dispute_penalty > 0

    warn_query = retriever.query(QueryRequest(query="Auth Service token TTL"))
    assert len(warn_query.conflict_warnings) == 1

    # Authoritative runbook resolves both disputed claims
    r3 = engine.ingest(
        MemoryIngestInput(
            content="Auth Service token TTL is 30 minutes.",
            entity="Auth Service",
            context=["env:prod"],
            source_name="security-runbook",
            source_type=SourceType.RUNBOOK,
            reliability=0.94,
            timestamp=dt(2026, 3, 5, 12, 0),
        )
    )
    assert r3.decision == DecisionType.REPLACE
    assert r3.node.status == MemoryStatus.CURRENT
    assert graph.get_node(r1.node.id).status == MemoryStatus.HISTORICAL  # type: ignore[union-attr]
    assert graph.get_node(r2.node.id).status == MemoryStatus.HISTORICAL  # type: ignore[union-attr]
    assert len(graph.list_conflicts(entity="Auth Service", unresolved_only=True)) == 0


def test_negation_polarity_contradiction() -> None:
    graph = MemoryGraph(":memory:")
    engine = MemoryEngine(graph=graph)

    engine.ingest(
        MemoryIngestInput(
            content="Admin Portal has MFA enabled.",
            entity="Admin Portal",
            context=["env:prod"],
            source_name="bob",
            source_type=SourceType.SLACK,
            timestamp=dt(2026, 3, 6, 9, 0),
        )
    )
    r2 = engine.ingest(
        MemoryIngestInput(
            content="Admin Portal does not have MFA enabled.",
            entity="Admin Portal",
            context=["env:prod"],
            source_name="alice",
            source_type=SourceType.SLACK,
            timestamp=dt(2026, 3, 6, 9, 10),
        )
    )
    assert r2.decision == DecisionType.COEXIST
    assert r2.node.status == MemoryStatus.DISPUTED
    assert any(e.edge_type == EdgeType.CONTRADICTS for e in r2.edges_created)


def test_reject_low_confidence_duplicate_and_stale() -> None:
    graph = MemoryGraph(":memory:")
    engine = MemoryEngine(graph=graph)

    # Low-confidence rumor
    low = engine.ingest(
        MemoryIngestInput(
            content="Database uses SQLite in prod.",
            entity="Database",
            source_name="hallway-rumor",
            source_type=SourceType.RUMOR,
            reliability=0.15,
            timestamp=dt(2026, 3, 1),
        )
    )
    assert low.decision == DecisionType.REJECT
    assert low.node.status == MemoryStatus.REJECTED

    # Valid claim followed by duplicate
    engine.ingest(
        MemoryIngestInput(
            content="Server A uses Python 3.12.",
            entity="Server A",
            context=["env:prod"],
            source_name="deploy-bot",
            source_type=SourceType.DEPLOYMENT_LOG,
            timestamp=dt(2026, 3, 2),
        )
    )
    dup = engine.ingest(
        MemoryIngestInput(
            content="Server A uses Python 3.12.",
            entity="Server A",
            context=["env:prod"],
            source_name="slack-echo",
            source_type=SourceType.SLACK,
            timestamp=dt(2026, 3, 3),
        )
    )
    assert dup.decision == DecisionType.REJECT
    assert dup.conflicts_detected[0].conflict_type == "duplicate"

    # Stale claim predating current state
    stale = engine.ingest(
        MemoryIngestInput(
            content="Server A uses Python 3.10.",
            entity="Server A",
            context=["env:prod"],
            source_name="old-scan",
            source_type=SourceType.SLACK,
            timestamp=dt(2026, 2, 1),
        )
    )
    assert stale.decision == DecisionType.REJECT
    assert stale.conflicts_detected[0].conflict_type == "stale"


def test_dependencies_relink_and_provenance_citations() -> None:
    graph = MemoryGraph(":memory:")
    engine = MemoryEngine(graph=graph)
    retriever = MemoryRetriever(graph=graph)

    s_old = engine.ingest(
        MemoryIngestInput(
            content="Server A uses Python 3.10.",
            entity="Server A",
            context=["env:prod"],
            source_name="inventory",
            source_type=SourceType.OFFICIAL_DOC,
            timestamp=dt(2026, 1, 10),
        )
    )
    dep = engine.ingest(
        MemoryIngestInput(
            content="Billing API depends on Server A.",
            entity="Billing API",
            context=["env:prod"],
            source_name="catalog",
            source_type=SourceType.OFFICIAL_DOC,
            timestamp=dt(2026, 1, 12),
            depends_on=["Server A"],
        )
    )
    assert any(e.edge_type == EdgeType.DEPENDS_ON and e.target_id == s_old.node.id for e in dep.edges_created)

    # Supersede Server A and check automatic dependency re-linking
    s_new = engine.ingest(
        MemoryIngestInput(
            content="Server A migrated to Python 3.12.",
            entity="Server A",
            context=["env:prod"],
            source_name="deploy",
            source_type=SourceType.DEPLOYMENT_LOG,
            timestamp=dt(2026, 3, 1),
        )
    )
    assert any(e.edge_type == EdgeType.DEPENDS_ON and e.target_id == s_new.node.id for e in s_new.edges_created)

    res = retriever.query(QueryRequest(query="Billing API"))
    assert any(d.to_node_id == s_new.node.id for d in res.dependencies)
    cit = format_citation(s_new.node)
    assert "deploy" in cit.formatted
    assert "deployment_log" in cit.formatted


def test_sqlite_persistence_and_optional_llm_hook(tmp_path: Path) -> None:
    db_file = tmp_path / "mesh.db"
    graph1 = MemoryGraph(db_path=db_file)
    engine1 = MemoryEngine(graph=graph1)
    engine1.ingest(
        MemoryIngestInput(
            content="Cache Service uses Redis 7.2.",
            entity="Cache Service",
            source_name="infra",
            source_type=SourceType.OFFICIAL_DOC,
            timestamp=dt(2026, 1, 5),
        )
    )
    exported = graph1.export_json()
    assert exported["stats"]["total_nodes"] == 1
    graph1.close()

    # Reopen from disk and test optional LLM hook override
    graph2 = MemoryGraph(db_path=db_file)
    assert len(graph2.find_nodes_by_entity("Cache Service")) == 1

    called = {"count": 0}

    def fake_local_llm(incoming: MemoryIngestInput, existing: list) -> dict:
        called["count"] += 1
        return {"decision": "REPLACE", "rationale": "local llm override"}

    engine2 = MemoryEngine(graph=graph2, llm_classifier=fake_local_llm)
    res = engine2.ingest(
        MemoryIngestInput(
            content="Cache Service uses Valkey 8.0.",
            entity="Cache Service",
            source_name="sre",
            source_type=SourceType.ENGINEER,
            timestamp=dt(2026, 1, 5, 10, 5),
        )
    )
    assert called["count"] == 1
    assert res.decision == DecisionType.REPLACE
    assert graph2.nx_graph.number_of_nodes() == 2
    assert len(graph2.get_lineage(res.node.id)) == 1
    graph2.close()


def test_fastapi_endpoints() -> None:
    app = create_app(db_path=":memory:")
    client = TestClient(app)

    assert client.get("/api/health").status_code == 200
    assert client.get("/").status_code == 200

    # Run built-in scenario via /api/scenarios/load
    sc = client.post("/api/scenarios/load", json={"scenario": "server_migration", "reset": True})
    assert sc.status_code == 200
    body = sc.json()
    assert body["scenario"] == "server_migration"
    decisions = [d["decision"] for d in body["decisions"]]
    assert "REPLACE" in decisions
    assert "MODIFY" in decisions
    assert "REJECT" in decisions

    # Query endpoint
    q_res = client.post("/api/query", json={"query": "Server A Python"})
    assert q_res.status_code == 200
    q_data = q_res.json()
    assert len(q_data["active_facts"]) >= 1
    assert "3.12" in q_data["active_facts"][0]["content"]

    # Timeline endpoint
    tl_res = client.get("/api/timeline/Server%20A")
    assert tl_res.status_code == 200
    assert len(tl_res.json()["timeline"]) >= 3

    # Graph & conflicts endpoints
    g_res = client.get("/api/graph")
    assert g_res.status_code == 200
    assert g_res.json()["stats"]["total_nodes"] >= 4
    assert client.get("/api/conflicts").status_code == 200

    # Ingest via REST returns decision + updated graph
    ing = client.post(
        "/api/memories",
        json={
            "content": "Server A uses Python 3.11.",
            "entity": "Server A",
            "context": ["env:staging"],
            "source_name": "staging-ci",
            "source_type": "telemetry",
        },
    )
    assert ing.status_code == 200
    ing_data = ing.json()
    assert ing_data["decision"] == "COEXIST"
    assert "graph" in ing_data
    assert ing_data["graph"]["stats"]["total_nodes"] >= 5

    # Reset endpoint
    rst = client.post("/api/reset")
    assert rst.status_code == 200
    assert rst.json()["stats"]["total_nodes"] == 0


# ----------------------------------------------------------------------
# Explicit 6-Experiment Verification Suite (Engine + API + Retriever)
# ----------------------------------------------------------------------


def test_experiment_1_and_6_replace_and_temporal_retrieval() -> None:
    app = create_app(db_path=":memory:")
    client = TestClient(app)

    # Experiment 1 Step 1: First-time memory -> ADD (not COEXIST), clean value
    r1 = client.post(
        "/api/memories",
        json={
            "content": "Server A uses Python 3.10 in production",
            "entity": "Server A",
            "context": ["env:prod"],
            "source_name": "config-file",
            "source_type": "official_doc",
            "reliability": 0.95,
            "valid_from": "2026-02-20T09:00:00Z",
        },
    ).json()
    assert r1["decision"] == "ADD"
    assert r1["node"]["status"] == "current"
    assert r1["node"]["value"] == "Python 3.10"
    assert r1["node"]["context"] == ["env:prod"]
    assert r1["edges_created"] == []

    # Experiment 1 Step 2: Later update -> REPLACE + SUPERSEDES edge
    r2 = client.post(
        "/api/memories",
        json={
            "content": "Server A uses Python 3.12 in production",
            "entity": "Server A",
            "context": ["env:prod"],
            "source_name": "sre-console",
            "source_type": "engineer",
            "reliability": 0.85,
            "valid_from": "2026-03-02T09:00:00Z",
        },
    ).json()
    assert r2["decision"] == "REPLACE"
    assert r2["node"]["status"] == "current"
    assert r2["node"]["value"] == "Python 3.12"
    assert any(
        e["edge_type"] == "SUPERSEDES" and e["target_id"] == r1["node"]["id"]
        for e in r2["edges_created"]
    )

    mems = {m["id"]: m for m in client.get("/api/memories").json()}
    assert mems[r1["node"]["id"]]["status"] == "historical"
    assert mems[r1["node"]["id"]]["valid_to"] == "2026-03-02T09:00:00Z"

    # Experiment 6: Temporal point-in-time retrieval
    q_feb = client.post(
        "/api/query",
        json={
            "query": "What Python version did Server A use?",
            "as_of": "2026-02-25T00:00:00Z",
        },
    ).json()
    assert len(q_feb["active_facts"]) == 1
    assert q_feb["active_facts"][0]["value"] == "Python 3.10"

    q_mar = client.post(
        "/api/query",
        json={
            "query": "What Python version did Server A use?",
            "as_of": "2026-03-05T00:00:00Z",
        },
    ).json()
    assert len(q_mar["active_facts"]) == 1
    assert q_mar["active_facts"][0]["value"] == "Python 3.12"


def test_experiment_2_modify_refinement() -> None:
    app = create_app(db_path=":memory:")
    client = TestClient(app)

    r1 = client.post(
        "/api/memories",
        json={
            "content": "Server A uses Python 3.12",
            "entity": "Server A",
            "context": ["env:prod"],
            "source_name": "sre-console",
            "valid_from": "2026-03-01T09:00:00Z",
        },
    ).json()
    assert r1["decision"] == "ADD"

    r2 = client.post(
        "/api/memories",
        json={
            "content": "Server A uses Python 3.12 with uvloop async worker",
            "entity": "Server A",
            "context": ["env:prod"],
            "source_name": "sre-console",
            "valid_from": "2026-03-01T09:10:00Z",
        },
    ).json()
    assert r2["decision"] == "MODIFY"
    assert r2["node"]["status"] == "current"
    assert any(
        e["edge_type"] == "MODIFIES" and e["target_id"] == r1["node"]["id"]
        for e in r2["edges_created"]
    )


def test_experiment_3_coexist_and_context_extraction() -> None:
    app = create_app(db_path=":memory:")
    client = TestClient(app)

    # Context inferred automatically from "in production" / "in staging" when omitted
    r_prod = client.post(
        "/api/memories",
        json={
            "content": "Server A uses Python 3.13 in production",
            "entity": "Server A",
            "source_name": "sre-console",
            "valid_from": "2026-03-01T09:00:00Z",
        },
    ).json()
    assert r_prod["decision"] == "ADD"
    assert r_prod["node"]["value"] == "Python 3.13"
    assert r_prod["node"]["context"] == ["env:prod"]

    r_stag = client.post(
        "/api/memories",
        json={
            "content": "Server A uses Python 3.11 in staging",
            "entity": "Server A",
            "context": ["env:staging"],
            "source_name": "qa-console",
            "valid_from": "2026-03-01T09:05:00Z",
        },
    ).json()
    assert r_stag["decision"] == "COEXIST"
    assert r_stag["node"]["value"] == "Python 3.11"
    assert r_stag["node"]["status"] == "current"
    assert any(
        e["edge_type"] == "COEXISTS_WITH" and e["target_id"] == r_prod["node"]["id"]
        for e in r_stag["edges_created"]
    )

    mems = {m["id"]: m for m in client.get("/api/memories").json()}
    assert mems[r_prod["node"]["id"]]["status"] == "current"
    assert mems[r_stag["node"]["id"]]["status"] == "current"

    q_prod = client.post(
        "/api/query", json={"query": "Server A Python", "context": ["env:prod"]}
    ).json()
    q_stag = client.post(
        "/api/query", json={"query": "Server A Python", "context": ["env:staging"]}
    ).json()
    assert q_prod["active_facts"][0]["value"] == "Python 3.13"
    assert q_stag["active_facts"][0]["value"] == "Python 3.11"


def test_experiment_4_reject_duplicate_and_stale() -> None:
    app = create_app(db_path=":memory:")
    client = TestClient(app)

    r1 = client.post(
        "/api/memories",
        json={
            "content": "Server A uses Python 3.13 in production",
            "entity": "Server A",
            "context": ["env:prod"],
            "valid_from": "2026-03-02T09:00:00Z",
        },
    ).json()
    assert r1["decision"] == "ADD"

    r_dup = client.post(
        "/api/memories",
        json={
            "content": "Server A uses Python 3.13 in production",
            "entity": "Server A",
            "context": ["env:prod"],
            "valid_from": "2026-03-02T09:05:00Z",
        },
    ).json()
    assert r_dup["decision"] == "REJECT"
    assert r_dup["node"]["status"] == "rejected"

    r_stale = client.post(
        "/api/memories",
        json={
            "content": "Server A uses Python 3.10 in production",
            "entity": "Server A",
            "context": ["env:prod"],
            "valid_from": "2026-02-15T09:00:00Z",
        },
    ).json()
    assert r_stale["decision"] == "REJECT"
    assert r_stale["node"]["status"] == "rejected"

    active_mems = client.get("/api/memories?include_rejected=false").json()
    assert len(active_mems) == 1


def test_experiment_5_contradiction_and_conflicts_endpoint() -> None:
    app = create_app(db_path=":memory:")
    client = TestClient(app)

    s1 = client.post(
        "/api/memories",
        json={
            "content": "Server A uses Python 3.12 in production.",
            "entity": "Server A",
            "context": ["env:prod"],
            "source_name": "ops-alice",
            "source_type": "engineer",
            "reliability": 0.85,
            "valid_from": "2026-03-05T10:00:00Z",
        },
    ).json()
    assert s1["decision"] == "ADD"

    s2 = client.post(
        "/api/memories",
        json={
            "content": "Server A uses Python 3.13 in production.",
            "entity": "Server A",
            "context": ["env:prod"],
            "source_name": "ops-bob",
            "source_type": "engineer",
            "reliability": 0.85,
            "valid_from": "2026-03-05T10:05:00Z",
        },
    ).json()
    assert s2["decision"] == "COEXIST"
    assert s2["node"]["status"] == "disputed"
    assert any(
        e["edge_type"] == "CONTRADICTS" and e["target_id"] == s1["node"]["id"]
        for e in s2["edges_created"]
    )

    conflicts = client.get("/api/conflicts?unresolved_only=true").json()
    assert len(conflicts) == 1
    assert conflicts[0]["conflict_type"] == "contradiction"
    assert conflicts[0]["resolved"] is False

    q_res = client.post("/api/query", json={"query": "Server A Python"}).json()
    assert len(q_res["conflict_warnings"]) == 1


def test_flexible_timestamps_and_clean_reset() -> None:
    app = create_app(db_path=":memory:")
    client = TestClient(app)

    # Empty string timestamp defaults to current UTC without 422 error
    r_empty = client.post(
        "/api/memories",
        json={"content": "Service X port is 8080", "valid_from": ""},
    )
    assert r_empty.status_code == 200
    assert r_empty.json()["decision"] == "ADD"

    # Reset clears state cleanly
    assert client.post("/api/reset").json()["stats"]["total_nodes"] == 0

    # Date-only & space/UTC timestamp formats
    r1 = client.post(
        "/api/memories",
        json={
            "content": "Server A uses Python 3.10 in production",
            "entity": "Server A",
            "valid_from": "2026-02-20",
        },
    )
    assert r1.status_code == 200
    assert r1.json()["node"]["valid_from"] == "2026-02-20T00:00:00Z"

    r2 = client.post(
        "/api/memories",
        json={
            "content": "Server A uses Python 3.12 in production",
            "entity": "Server A",
            "valid_from": "2026-03-02 09:00 UTC",
        },
    )
    assert r2.status_code == 200
    assert r2.json()["decision"] == "REPLACE"
    assert r2.json()["node"]["valid_from"] == "2026-03-02T09:00:00Z"

    # GET /api/query with date-only as_of
    q_get = client.get("/api/query", params={"q": "Server A Python", "as_of": "2026-02-25"})
    assert q_get.status_code == 200
    assert q_get.json()["active_facts"][0]["value"] == "Python 3.10"


def test_controlled_same_source_replace_exact_scenario_and_boundaries() -> None:
    """Reproduces the exact 6m40s same-source sre-console replacement scenario + boundary queries."""
    app = create_app(db_path=":memory:")
    client = TestClient(app)

    r1 = client.post(
        "/api/memories",
        json={
            "content": "Server A uses Python 3.10 in production",
            "entity": "Server A",
            "slot": "runtime_python",
            "context": ["env:prod"],
            "source_name": "sre-console",
            "source_type": "engineer",
            "reliability": 0.85,
            "valid_from": "2026-12-05T09:57:21Z",
        },
    ).json()
    assert r1["decision"] == "ADD"
    assert r1["node"]["status"] == "current"
    orig_conf = r1["node"]["confidence"]

    r2 = client.post(
        "/api/memories",
        json={
            "content": "Server A uses Python 3.12 in production",
            "entity": "Server A",
            "slot": "runtime_python",
            "context": ["env:prod"],
            "source_name": "sre-console",
            "source_type": "engineer",
            "reliability": 0.85,
            "valid_from": "2026-12-05T10:04:01Z",
        },
    ).json()
    assert r2["decision"] == "REPLACE"
    assert r2["node"]["status"] == "current"
    assert r2["node"]["valid_from"] == "2026-12-05T10:04:01Z"
    assert r2["node"]["valid_to"] is None
    assert r2["node"]["provenance"]["source_name"] == "sre-console"
    assert r2["node"]["provenance"]["reliability"] == 0.85
    assert any(
        e["edge_type"] == "SUPERSEDES"
        and e["source_id"] == r2["node"]["id"]
        and e["target_id"] == r1["node"]["id"]
        for e in r2["edges_created"]
    )

    # Verify old memory preserved cleanly as historical with valid_to == new valid_from
    mems = client.get("/api/memories").json()
    by_id = {m["id"]: m for m in mems}
    old = by_id[r1["node"]["id"]]
    assert old["status"] == "historical"
    assert old["valid_to"] == "2026-12-05T10:04:01Z"
    assert old["content"] == "Server A uses Python 3.10 in production"
    assert old["confidence"] == orig_conf
    assert old["provenance"]["source_name"] == "sre-console"
    assert any(m["action"] == "SUPERSEDED" for m in old["mutation_history"])

    # Only one CURRENT memory exists for (Server A, runtime_python, env:prod)
    current_prod = [
        m
        for m in mems
        if m["entity"] == "Server A"
        and m["slot"] == "runtime_python"
        and m["context"] == ["env:prod"]
        and m["status"] == "current"
    ]
    assert len(current_prod) == 1
    assert current_prod[0]["id"] == r2["node"]["id"]

    # Boundary temporal retrieval checks on half-open [valid_from, valid_to)
    q_before = client.post(
        "/api/query",
        json={"query": "Server A Python", "as_of": "2026-12-05T09:57:20Z"},
    ).json()
    assert len(q_before["active_facts"]) == 0

    q_at_start = client.post(
        "/api/query",
        json={"query": "Server A Python", "as_of": "2026-12-05T09:57:21Z"},
    ).json()
    assert len(q_at_start["active_facts"]) == 1
    assert q_at_start["active_facts"][0]["value"] == "Python 3.10"

    q_between = client.post(
        "/api/query",
        json={"query": "Server A Python", "as_of": "2026-12-05T10:00:00Z"},
    ).json()
    assert len(q_between["active_facts"]) == 1
    assert q_between["active_facts"][0]["value"] == "Python 3.10"

    q_at_boundary = client.post(
        "/api/query",
        json={"query": "Server A Python", "as_of": "2026-12-05T10:04:01Z"},
    ).json()
    assert len(q_at_boundary["active_facts"]) == 1
    assert q_at_boundary["active_facts"][0]["value"] == "Python 3.12"


def test_generic_entity_replace_and_less_authoritative_source_protection() -> None:
    """Ensures rules generalize beyond Python/Server A and protect authoritative claims."""
    graph = MemoryGraph(":memory:")
    engine = MemoryEngine(graph=graph)

    # Generic entity & slot (Redis -> Valkey via same authoritative source)
    g1 = engine.ingest(
        MemoryIngestInput(
            content="Session Store uses Redis 7.2 in production",
            entity="Session Store",
            context=["env:prod"],
            source_name="platform-docs",
            source_type=SourceType.OFFICIAL_DOC,
            reliability=0.90,
            valid_from=dt(2026, 4, 1, 10, 0),
        )
    )
    assert g1.decision == DecisionType.ADD

    # Less authoritative independent Slack claim minutes later must NOT silently replace official_doc
    low_auth = engine.ingest(
        MemoryIngestInput(
            content="Session Store uses Memcached 1.6 in production",
            entity="Session Store",
            context=["env:prod"],
            source_name="random-slack",
            source_type=SourceType.SLACK,
            reliability=0.65,
            valid_from=dt(2026, 4, 1, 10, 10),
        )
    )
    assert low_auth.decision == DecisionType.COEXIST
    assert low_auth.node.status == MemoryStatus.DISPUTED
    assert any(e.edge_type == EdgeType.CONTRADICTS for e in low_auth.edges_created)

    # Authoritative deployment log resolves dispute via REPLACE
    auth_fix = engine.ingest(
        MemoryIngestInput(
            content="Session Store uses Valkey 8.0 in production",
            entity="Session Store",
            context=["env:prod"],
            source_name="k8s-deploy",
            source_type=SourceType.DEPLOYMENT_LOG,
            reliability=0.95,
            valid_from=dt(2026, 4, 1, 10, 20),
        )
    )
    assert auth_fix.decision == DecisionType.REPLACE
    assert auth_fix.node.status == MemoryStatus.CURRENT
    assert graph.get_node(g1.node.id).status == MemoryStatus.HISTORICAL  # type: ignore[union-attr]
    assert graph.get_node(low_auth.node.id).status == MemoryStatus.HISTORICAL  # type: ignore[union-attr]


def test_overlapping_context_intervals_and_transactional_rollback(tmp_path: Path) -> None:
    """Tests overlapping validity windows across contexts and atomic DB/graph rollback."""
    db_file = tmp_path / "tx_test.db"
    graph = MemoryGraph(db_path=db_file)
    engine = MemoryEngine(graph=graph)
    retriever = MemoryRetriever(graph=graph)

    engine.ingest(
        MemoryIngestInput(
            content="Gateway Timeout is 5s",
            entity="Gateway",
            slot="timeout",
            context=["env:prod"],
            source_name="sre-console",
            source_type=SourceType.ENGINEER,
            valid_from=dt(2026, 2, 1, 0, 0),
        )
    )
    engine.ingest(
        MemoryIngestInput(
            content="Gateway Timeout is 30s",
            entity="Gateway",
            slot="timeout",
            context=["env:staging"],
            source_name="qa-console",
            source_type=SourceType.ENGINEER,
            valid_from=dt(2026, 2, 15, 0, 0),
        )
    )

    # At Feb 10: only prod interval [Feb 1, None) is active
    q_feb10 = retriever.query(QueryRequest(query="Gateway Timeout", as_of=dt(2026, 2, 10)))
    assert len(q_feb10.active_facts) == 1
    assert q_feb10.active_facts[0].context == ["env:prod"]

    # At Feb 20: both overlapping intervals are valid in their respective contexts
    q_feb20 = retriever.query(QueryRequest(query="Gateway Timeout", as_of=dt(2026, 2, 20)))
    assert len(q_feb20.active_facts) == 2

    # Verify transactional rollback reverts both SQLite and NetworkX on mid-transaction error
    before_count = graph.stats()["total_nodes"]
    with pytest.raises(RuntimeError):
        with graph.transaction():
            temp_node = MemoryIngestInput(content="Gateway Timeout is 99s", entity="Gateway")
            # Directly insert a node then abort
            from memorymesh import MemoryNode, build_provenance

            n = MemoryNode(
                content=temp_node.content,
                entity="Gateway",
                slot="timeout",
                value="99s",
                provenance=build_provenance(source_name="test"),
            )
            graph.add_node(n)
            assert graph.nx_graph.has_node(n.id)
            raise RuntimeError("simulated failure")

    assert graph.stats()["total_nodes"] == before_count
    assert graph.nx_graph.number_of_nodes() == before_count
    graph.close()

    reopened = MemoryGraph(db_path=db_file)
    assert reopened.stats()["total_nodes"] == before_count
    reopened.close()
