"""CLI demonstration of SpectoV – MemoryMesh conflict-aware memory scenarios."""

from __future__ import annotations

import sys
from datetime import datetime, timezone
from pathlib import Path

# Allow running directly from repo root without editable install
SRC_DIR = Path(__file__).resolve().parent / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from memorymesh import (  # noqa: E402
    DecisionType,
    MemoryEngine,
    MemoryGraph,
    MemoryRetriever,
    QueryRequest,
    build_entity_timeline,
    get_scenario_inputs,
)

try:
    from colorama import Fore, Style, init as colorama_init

    colorama_init(autoreset=True)
    CYAN = Fore.CYAN
    GREEN = Fore.GREEN
    YELLOW = Fore.YELLOW
    MAGENTA = Fore.MAGENTA
    RED = Fore.RED
    DIM = Style.DIM
    BOLD = Style.BRIGHT
    RESET = Style.RESET_ALL
except ImportError:  # pragma: no cover
    CYAN = GREEN = YELLOW = MAGENTA = RED = DIM = BOLD = RESET = ""


DECISION_COLORS = {
    DecisionType.ADD: GREEN,
    DecisionType.REPLACE: YELLOW,
    DecisionType.MODIFY: MAGENTA,
    DecisionType.COEXIST: CYAN,
    DecisionType.REJECT: RED,
}


def header(title: str) -> None:
    print(f"\n{BOLD}{CYAN}{'=' * 78}\n{title}\n{'=' * 78}{RESET}")


def main() -> None:
    graph = MemoryGraph(db_path=":memory:")
    engine = MemoryEngine(graph=graph)
    retriever = MemoryRetriever(graph=graph)

    header("1. INGESTING CONFLICTING, TEMPORAL, AND CONTEXT-SCOPED MEMORIES")
    inputs = get_scenario_inputs("all")
    for idx, item in enumerate(inputs, start=1):
        res = engine.ingest(item)
        d_color = DECISION_COLORS.get(res.decision, "")
        ctx = ",".join(item.context) if item.context else "global"
        ts = (item.timestamp or res.node.valid_from).strftime("%Y-%m-%d %H:%M UTC")
        print(
            f"\n{BOLD}[{idx:02d}] {item.content}{RESET}\n"
            f"     source={item.source_name} ({item.source_type.value}, rel={res.node.provenance.reliability:.2f}) "
            f"| ctx=[{ctx}] | valid_from={ts}\n"
            f"     -> Decision: {d_color}{BOLD}{res.decision.value}{RESET} "
            f"(status={res.node.status.value}, conf={res.confidence_breakdown.final_score:.2f})\n"
            f"     -> Rationale: {DIM}{res.rationale}{RESET}"
        )
        if res.edges_created:
            edge_summary = ", ".join(
                f"{e.edge_type.value}->{e.target_id}" for e in res.edges_created
            )
            print(f"     -> Edges: {GREEN}{edge_summary}{RESET}")

    header("2. ENTITY TIMELINE: 'Server A' (TEMPORAL MIGRATION + REFINEMENT)")
    tl = build_entity_timeline(graph, "Server A")
    for entry in tl.timeline:
        vto = entry.valid_to.strftime("%Y-%m-%d %H:%M") if entry.valid_to else "present"
        print(
            f"  - [{entry.status.value.upper():10s}] {entry.valid_from.strftime('%Y-%m-%d %H:%M')} -> {vto:16s} | "
            f"{entry.content} (src={entry.source_name}, conf={entry.confidence:.2f})"
        )

    header("3. POINT-IN-TIME (as_of) vs CURRENT RETRIEVAL")
    feb_query = retriever.query(
        QueryRequest(
            query="What Python version does Server A use?",
            as_of=datetime(2026, 2, 1, 0, 0, tzinfo=timezone.utc),
        )
    )
    print(f"{BOLD}Query as_of 2026-02-01:{RESET} {feb_query.synthesized_answer}")

    now_query = retriever.query(
        QueryRequest(query="What Python version does Server A use?")
    )
    print(f"{BOLD}Query current state  :{RESET} {now_query.synthesized_answer}")

    header("4. CONTEXT ISOLATION ('Payment Gateway' prod vs staging)")
    prod_q = retriever.query(QueryRequest(query="Payment Gateway", context=["env:prod"]))
    stag_q = retriever.query(QueryRequest(query="Payment Gateway", context=["env:staging"]))
    print(f"{BOLD}[env:prod]   :{RESET} {prod_q.synthesized_answer}")
    print(f"{BOLD}[env:staging]:{RESET} {stag_q.synthesized_answer}")

    header("5. DEPENDENCY-AWARE RETRIEVAL ('Billing API') & CONFLICT WARNINGS ('Search Indexer')")
    dep_q = retriever.query(QueryRequest(query="Billing API"))
    print(f"{BOLD}Billing API Synthesis:{RESET} {dep_q.synthesized_answer}")
    for dep in dep_q.dependencies:
        print(f"  DEP: {dep.from_entity} --[DEPENDS_ON]--> {dep.to_entity}: {dep.to_content} ({dep.to_status.value})")

    conf_q = retriever.query(QueryRequest(query="Search Indexer region"))
    print(f"\n{BOLD}Search Indexer Synthesis:{RESET} {conf_q.synthesized_answer}")
    for warn in conf_q.conflict_warnings:
        print(f"  {RED}CONFLICT WARNING [{warn.severity}]: {warn.message}{RESET}")
    for cit in conf_q.citations:
        print(f"  CITE: {cit.formatted}")

    header("6. GRAPH SUMMARY & EDGE INVENTORY")
    stats = graph.stats()
    print(f"Stats: {stats}")
    for edge in graph.get_edges():
        print(f"  {edge.source_id} --[{edge.edge_type.value}]--> {edge.target_id} ({edge.rationale})")


if __name__ == "__main__":
    main()
