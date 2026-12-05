"""Built-in conflict scenarios demonstrating REPLACE, MODIFY, COEXIST, and REJECT."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Dict, List

from .engine import MemoryEngine
from .models import DecisionResult, MemoryIngestInput, SourceType


def _dt(year: int, month: int, day: int, hour: int = 10, minute: int = 0) -> datetime:
    return datetime(year, month, day, hour, minute, tzinfo=timezone.utc)


def get_scenario_inputs(name: str) -> List[MemoryIngestInput]:
    """Return ordered MemoryIngestInput events for a named scenario."""
    server_migration = [
        MemoryIngestInput(
            content="Server A uses Python 3.10.",
            entity="Server A",
            context=["env:prod", "team:platform"],
            source_name="infra-inventory",
            source_type=SourceType.OFFICIAL_DOC,
            reliability=0.90,
            timestamp=_dt(2026, 1, 10, 9, 0),
            evidence_snippet="Ansible host_vars/server-a.yml: python_version=3.10.14",
        ),
        MemoryIngestInput(
            content="Billing API depends on Server A.",
            entity="Billing API",
            context=["env:prod", "team:platform"],
            source_name="service-catalog",
            source_type=SourceType.OFFICIAL_DOC,
            reliability=0.91,
            timestamp=_dt(2026, 1, 15, 11, 0),
            depends_on=["Server A"],
            evidence_snippet="service-catalog.yaml: billing-api.runtime_host = server-a",
        ),
        MemoryIngestInput(
            content="Server A migrated to Python 3.12.",
            entity="Server A",
            context=["env:prod", "team:platform"],
            source_name="deploy-pipeline",
            source_type=SourceType.DEPLOYMENT_LOG,
            reliability=0.95,
            timestamp=_dt(2026, 3, 1, 14, 30),
            evidence_snippet="Release #482: upgraded Server A base image to python:3.12-slim",
        ),
        MemoryIngestInput(
            content="Server A uses Python 3.12 with uvloop async worker.",
            entity="Server A",
            context=["env:prod", "team:platform"],
            source_name="sre-alice",
            source_type=SourceType.ENGINEER,
            reliability=0.88,
            timestamp=_dt(2026, 3, 2, 10, 15),
            evidence_snippet="Clarified gunicorn worker class: uvicorn.workers.UvicornWorker (uvloop)",
        ),
        MemoryIngestInput(
            content="Server A uses Python 3.10.",
            entity="Server A",
            context=["env:prod", "team:platform"],
            source_name="legacy-cron-scanner",
            source_type=SourceType.SLACK,
            reliability=0.60,
            timestamp=_dt(2026, 2, 20, 8, 0),
            evidence_snippet="Cached audit report from February still lists Python 3.10",
        ),
    ]

    multi_source_contradiction = [
        MemoryIngestInput(
            content="Auth Service token TTL is 15 minutes.",
            entity="Auth Service",
            context=["env:prod", "team:security"],
            source_name="slack-sec-ops",
            source_type=SourceType.SLACK,
            reliability=0.68,
            timestamp=_dt(2026, 3, 5, 10, 0),
            evidence_snippet="Bob in #sec-ops: Pretty sure access token TTL is 15 minutes",
        ),
        MemoryIngestInput(
            content="Auth Service token TTL is 60 minutes.",
            entity="Auth Service",
            context=["env:prod", "team:security"],
            source_name="arch-sync-notes",
            source_type=SourceType.MEETING_NOTES,
            reliability=0.72,
            timestamp=_dt(2026, 3, 5, 10, 20),
            evidence_snippet="Weekly architecture notes mentioned 60m JWT expiration",
        ),
        MemoryIngestInput(
            content="Auth Service token TTL is 5 minutes maybe.",
            entity="Auth Service",
            context=["env:prod", "team:security"],
            source_name="unverified-chat",
            source_type=SourceType.RUMOR,
            reliability=0.18,
            timestamp=_dt(2026, 3, 5, 10, 25),
            evidence_snippet="Unverified hallway comment: maybe 5 minutes?",
        ),
        MemoryIngestInput(
            content="Auth Service token TTL is 30 minutes.",
            entity="Auth Service",
            context=["env:prod", "team:security"],
            source_name="security-runbook",
            source_type=SourceType.RUNBOOK,
            reliability=0.94,
            timestamp=_dt(2026, 3, 5, 13, 0),
            evidence_snippet="Runbook SEC-104 (verified against Vault JWT config): ttl=1800s",
        ),
        MemoryIngestInput(
            content="Auth Service token TTL is 30 minutes.",
            entity="Auth Service",
            context=["env:prod", "team:security"],
            source_name="slack-repeat",
            source_type=SourceType.SLACK,
            reliability=0.65,
            timestamp=_dt(2026, 3, 5, 14, 0),
            evidence_snippet="Duplicate reminder in #eng: token TTL is 30 minutes",
        ),
    ]

    context_isolation = [
        MemoryIngestInput(
            content="Payment Gateway uses Live Stripe v3.",
            entity="Payment Gateway",
            context=["env:prod", "team:payments"],
            source_name="payments-runbook",
            source_type=SourceType.RUNBOOK,
            reliability=0.93,
            timestamp=_dt(2026, 2, 1, 9, 0),
            evidence_snippet="prod/payments.toml: gateway = 'stripe_live_v3'",
        ),
        MemoryIngestInput(
            content="Payment Gateway uses Sandbox Stripe Mock.",
            entity="Payment Gateway",
            context=["env:staging", "team:payments"],
            source_name="qa-config",
            source_type=SourceType.OFFICIAL_DOC,
            reliability=0.90,
            timestamp=_dt(2026, 2, 1, 9, 5),
            evidence_snippet="staging/payments.toml: gateway = 'stripe_sandbox_mock'",
        ),
        MemoryIngestInput(
            content="Payment Gateway also supports Adyen Failover.",
            entity="Payment Gateway",
            context=["env:prod", "team:payments"],
            source_name="payments-arch",
            source_type=SourceType.OFFICIAL_DOC,
            reliability=0.89,
            timestamp=_dt(2026, 2, 10, 12, 0),
            evidence_snippet="ADR-019: Adyen enabled as secondary failover processor in prod",
        ),
        MemoryIngestInput(
            content="Checkout UI depends on Payment Gateway.",
            entity="Checkout UI",
            context=["env:prod", "team:payments"],
            source_name="service-catalog",
            source_type=SourceType.OFFICIAL_DOC,
            reliability=0.91,
            timestamp=_dt(2026, 2, 11, 12, 0),
            depends_on=["Payment Gateway"],
            evidence_snippet="Checkout UI calls Payment Gateway /v3/charge",
        ),
    ]

    # Ongoing unresolved contradiction for inspector visibility in "all"
    unresolved_dispute = [
        MemoryIngestInput(
            content="Search Indexer is hosted in us-east-1.",
            entity="Search Indexer",
            context=["env:prod", "team:search"],
            source_name="ops-alice",
            source_type=SourceType.ENGINEER,
            reliability=0.80,
            timestamp=_dt(2026, 3, 6, 9, 0),
            evidence_snippet="Alice: Search Indexer primary cluster is us-east-1",
        ),
        MemoryIngestInput(
            content="Search Indexer is hosted in eu-west-1.",
            entity="Search Indexer",
            context=["env:prod", "team:search"],
            source_name="ops-bob",
            source_type=SourceType.ENGINEER,
            reliability=0.79,
            timestamp=_dt(2026, 3, 6, 9, 15),
            evidence_snippet="Bob: Terraform state shows Search Indexer primary in eu-west-1",
        ),
    ]

    scenarios: Dict[str, List[MemoryIngestInput]] = {
        "server_migration": server_migration,
        "multi_source_contradiction": multi_source_contradiction,
        "context_isolation": context_isolation,
        "unresolved_dispute": unresolved_dispute,
        "all": server_migration
        + multi_source_contradiction
        + context_isolation
        + unresolved_dispute,
    }
    if name not in scenarios:
        raise ValueError(f"Unknown scenario '{name}'. Available: {list(scenarios.keys())}")
    return scenarios[name]


def run_scenario(
    engine: MemoryEngine,
    scenario: str = "all",
    *,
    reset: bool = True,
) -> List[DecisionResult]:
    """Execute a built-in scenario on the given MemoryEngine and return all decisions."""
    if reset:
        engine.graph.clear()
    inputs = get_scenario_inputs(scenario)
    return [engine.ingest(item) for item in inputs]
