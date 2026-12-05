"""FastAPI REST API and static web UI server for SpectoV – MemoryMesh."""

from __future__ import annotations

import os
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse, HTMLResponse

from .engine import MemoryEngine
from .graph import MemoryGraph
from .models import (
    ConflictRecord,
    EntityTimelineResponse,
    IngestResponse,
    MemoryIngestInput,
    MemoryNode,
    MemoryStatus,
    QueryRequest,
    QueryResponse,
    ScenarioLoadRequest,
    parse_flexible_datetime,
)
from .retriever import MemoryRetriever
from .scenarios import run_scenario
from .temporal import build_entity_timeline

DEFAULT_UI_PATH = Path(__file__).resolve().parents[2] / "ui" / "index.html"


def create_app(
    db_path: Optional[str] = None,
    ui_path: Optional[Path] = None,
) -> FastAPI:
    """Create a configured FastAPI application instance."""
    resolved_db = db_path or os.environ.get("MEMORYMESH_DB", "data/memorymesh.db")
    resolved_ui = ui_path or DEFAULT_UI_PATH

    graph = MemoryGraph(db_path=resolved_db)
    engine = MemoryEngine(graph=graph)
    retriever = MemoryRetriever(graph=graph)

    app = FastAPI(
        title="SpectoV – MemoryMesh",
        description="Conflict-Aware Long-Term AI Memory Engine, Graph & Inspector",
        version="0.1.0",
    )

    app.state.graph = graph
    app.state.engine = engine
    app.state.retriever = retriever

    @app.get("/", response_class=HTMLResponse)
    def serve_ui() -> Any:
        if resolved_ui.exists():
            return FileResponse(resolved_ui)
        return HTMLResponse(
            "<h1>SpectoV – MemoryMesh</h1><p>UI file not found at ui/index.html.</p>"
        )

    @app.get("/api/health")
    def health() -> Dict[str, Any]:
        return {"status": "ok", "stats": graph.stats()}

    @app.get("/api/memories", response_model=List[MemoryNode])
    def list_memories(
        entity: Optional[str] = None,
        status: Optional[MemoryStatus] = None,
        context: Optional[str] = Query(default=None, description="Comma-separated context tags"),
        include_rejected: bool = True,
    ) -> List[MemoryNode]:
        ctx_list = [c.strip() for c in context.split(",") if c.strip()] if context else None
        return graph.list_nodes(
            entity=entity,
            status=status,
            context=ctx_list,
            include_rejected=include_rejected,
        )

    @app.post("/api/memories", response_model=IngestResponse)
    def ingest_memory(payload: MemoryIngestInput) -> IngestResponse:
        decision = engine.ingest(payload)
        return IngestResponse(
            **decision.model_dump(),
            graph=graph.export_json(),
        )

    @app.post("/api/query", response_model=QueryResponse)
    def query_memories_post(payload: QueryRequest) -> QueryResponse:
        return retriever.query(payload)

    @app.get("/api/query", response_model=QueryResponse)
    def query_memories_get(
        q: str = Query(..., min_length=1),
        entity: Optional[str] = None,
        context: Optional[str] = None,
        as_of: Optional[str] = None,
        include_historical: bool = True,
        include_dependencies: bool = True,
        limit: int = Query(default=10, ge=1, le=100),
    ) -> QueryResponse:
        ctx_list = [c.strip() for c in context.split(",") if c.strip()] if context else []
        try:
            parsed_as_of = parse_flexible_datetime(as_of)
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        req = QueryRequest(
            query=q,
            entity=entity,
            context=ctx_list,
            as_of=parsed_as_of,
            include_historical=include_historical,
            include_dependencies=include_dependencies,
            limit=limit,
        )
        return retriever.query(req)

    @app.get("/api/timeline/{entity}", response_model=EntityTimelineResponse)
    def entity_timeline(
        entity: str,
        context: Optional[str] = Query(default=None, description="Comma-separated context tags"),
    ) -> EntityTimelineResponse:
        ctx_list = [c.strip() for c in context.split(",") if c.strip()] if context else []
        return build_entity_timeline(graph, entity=entity, context=ctx_list)

    @app.get("/api/graph")
    def get_graph(
        entity: Optional[str] = None,
        depth: int = Query(default=2, ge=1, le=5),
        include_rejected: bool = True,
    ) -> Dict[str, Any]:
        if entity:
            sub = graph.get_subgraph(entity, depth=depth, include_rejected=include_rejected)
            sub["stats"] = graph.stats()
            sub["conflicts"] = [
                c.model_dump(mode="json") for c in graph.list_conflicts(entity=entity)
            ]
            return sub
        data = graph.export_json()
        if not include_rejected:
            rejected_ids = {
                n["id"] for n in data["nodes"] if n["status"] == MemoryStatus.REJECTED.value
            }
            data["nodes"] = [n for n in data["nodes"] if n["id"] not in rejected_ids]
            data["edges"] = [
                e
                for e in data["edges"]
                if e["source_id"] not in rejected_ids and e["target_id"] not in rejected_ids
            ]
        return data

    @app.get("/api/conflicts", response_model=List[ConflictRecord])
    def list_conflicts(
        entity: Optional[str] = None,
        unresolved_only: bool = False,
    ) -> List[ConflictRecord]:
        return graph.list_conflicts(entity=entity, unresolved_only=unresolved_only)

    @app.post("/api/scenarios/load")
    @app.post("/api/scenarios/run")
    def load_scenario_endpoint(payload: ScenarioLoadRequest) -> Dict[str, Any]:
        try:
            decisions = run_scenario(
                engine, scenario=payload.scenario, reset=payload.reset
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return {
            "scenario": payload.scenario,
            "decisions": [d.model_dump(mode="json") for d in decisions],
            "graph": graph.export_json(),
        }

    @app.post("/api/reset")
    def reset_graph() -> Dict[str, Any]:
        graph.clear()
        return {"status": "cleared", "stats": graph.stats(), "graph": graph.export_json()}

    return app


app = create_app()
