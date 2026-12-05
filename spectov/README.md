# SpectoV – MemoryMesh: Conflict-Aware Long-Term AI Memory

**MemoryMesh** is a conflict-aware, temporal, provenance-tracked AI memory graph and decision engine. Instead of blindly appending embeddings (`Store -> Retrieve -> Generate`), every incoming claim is evaluated against existing knowledge and resolved into an explicit lifecycle decision:

- **`ADD`** — Accept a brand-new memory for an entity/slot with no prior conflicting or coexisting state (`status="current"`).
- **`REPLACE`** — Supersede an outdated/invalidated claim (`SUPERSEDES` edge) while preserving its historical validity window (`valid_from` -> `valid_to`, `status="historical"`).
- **`MODIFY`** — Refine or enrich an existing claim (`MODIFIES` edge) with extra scope or parameters while retaining mutation history.
- **`COEXIST`** — Preserve alongside existing memories when scopes are context-isolated (`env:prod` vs `env:staging` via `COEXISTS_WITH`), valid alternatives exist, or competing sources contradict without clear supersession (`CONTRADICTS` edge, `status="disputed"`).
- **`REJECT`** — Discard redundant duplicates, stale out-of-order claims, or low-confidence noise (`status="rejected"`).

---

## Core Capabilities

1. **Temporal Validity & Point-in-Time Reasoning** (`src/memorymesh/temporal.py`)
   - Tracks `valid_from`, `valid_to`, `ingested_at`, and `status` (`current`, `historical`, `disputed`, `rejected`).
   - Supports `as_of` point-in-time queries (e.g., querying `"Server A"` before vs. after a `Python 3.10 -> 3.12` migration) and full entity timelines.
2. **Source Provenance & Confidence Scoring** (`src/memorymesh/provenance.py`)
   - Captures `source_id`, `source_name`, `source_type`, `reliability`, `timestamp`, and `evidence_snippet`.
   - Computes transparent confidence breakdowns factoring source reliability, corroboration, temporal fit, context specificity, and dispute penalties.
3. **Graph + SQLite Persistence** (`src/memorymesh/graph.py`)
   - Directed multi-relational NetworkX (`nx.MultiDiGraph`) graph (`DEPENDS_ON`, `SUPERSEDES`, `CONTRADICTS`, `MODIFIES`, `COEXISTS_WITH`) backed by SQLite with dependency/lineage traversal, subgraph extraction, and JSON export.
4. **Zero-API Contradiction & Decision Engine** (`src/memorymesh/engine.py`)
   - Runs 100% offline using deterministic slot/negation/temporal/context rules, plus an optional local/free Ollama LLM hook (`ollama_model` or `MEMORYMESH_OLLAMA_MODEL`) or custom `llm_classifier`.
5. **Context-Aware & Dependency-Aware Retrieval** (`src/memorymesh/retriever.py`)
   - Surfaces active facts, historical transitions, linked `DEPENDS_ON` targets, provenance citations, and unresolved conflict warnings.
6. **Interactive Dark-Mode Web UI + REST API** (`src/memorymesh/api.py`, `ui/index.html`)
   - Built with FastAPI and `vis-network` for live graph inspection, ingestion decision feedback, point-in-time queries, entity timelines, and one-click conflict scenarios.

---

## Project Structure

```text
spectov/
├── pyproject.toml
├── requirements.txt
├── README.md
├── demo_conflicts.py
├── src/
│   └── memorymesh/
│       ├── __init__.py
│       ├── models.py
│       ├── provenance.py
│       ├── temporal.py
│       ├── graph.py
│       ├── engine.py
│       ├── retriever.py
│       ├── scenarios.py
│       └── api.py
├── ui/
│   └── index.html
└── tests/
    └── test_memorymesh.py
```

---

## Setup

Using `uv` (recommended) or `pip`:

```powershell
uv venv .venv
.venv\Scripts\activate
uv pip install -e ".[dev]"
```

Or using standard `pip`:

```powershell
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

---

## Running the CLI Conflict Demo

```powershell
python demo_conflicts.py
```

This runs end-to-end conflict scenarios (Server A `Python 3.10 -> Python 3.12` migration, `uvloop` refinement, multi-source TTL contradiction + runbook resolution, low-confidence rumor rejection, `env:prod` vs `env:staging` context isolation, and `Billing API -> Server A` dependency re-linking) and prints decisions, timelines, `as_of` retrieval, and graph edges.

---

## Launching the Web UI & API Server

```powershell
uvicorn memorymesh.api:app --app-dir src --reload --host 127.0.0.1 --port 8000
```

Then open **http://127.0.0.1:8000** in your browser.

### Key REST Endpoints

- `GET /` — Interactive dark-mode MemoryMesh UI
- `GET /api/memories` — List memories (filter by `entity`, `status`, `context`)
- `POST /api/memories` — Ingest a memory and return the `DecisionResult` (`REPLACE` / `MODIFY` / `COEXIST` / `REJECT`) + updated graph
- `POST /api/query` / `GET /api/query` — Context-aware & `as_of` point-in-time retrieval with citations and conflicts
- `GET /api/timeline/{entity}` — Chronological entity state transitions & conflicts
- `GET /api/graph` — Full graph or entity subgraph (`nodes`, `edges`, `conflicts`, `stats`)
- `POST /api/scenarios/load` — Load/reset built-in scenarios (`server_migration`, `multi_source_contradiction`, `context_isolation`, `all`)
- `POST /api/reset` — Clear all nodes, edges, and conflicts

---

## Running Tests

```powershell
pytest -v
```
