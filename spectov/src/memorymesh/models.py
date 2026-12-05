"""Pydantic data models for SpectoV – MemoryMesh."""

from __future__ import annotations

from datetime import date, datetime, timezone
from enum import Enum
import re
from typing import Any, Dict, List, Optional
from uuid import uuid4

from pydantic import BaseModel, Field, field_validator


def utc_now() -> datetime:
    """Return timezone-aware current UTC datetime."""
    return datetime.now(timezone.utc)


_FALLBACK_DT_FORMATS = (
    "%Y-%m-%d",
    "%Y/%m/%d",
    "%Y/%m/%d %H:%M",
    "%Y/%m/%d %H:%M:%S",
    "%Y-%m-%d %H:%M",
    "%Y-%m-%d %H:%M:%S",
    "%d-%m-%Y",
    "%d-%m-%Y %H:%M",
    "%d/%m/%Y",
    "%d/%m/%Y %H:%M",
    "%b %d, %Y",
    "%b %d, %Y %H:%M",
    "%B %d, %Y",
    "%B %d, %Y %H:%M",
)


def parse_flexible_datetime(value: Any) -> Optional[datetime]:
    """Parse flexible ISO, date-only, human, or numeric timestamps into UTC datetime."""
    if value is None:
        return None
    if isinstance(value, datetime):
        dt = value
    elif isinstance(value, date):
        dt = datetime(value.year, value.month, value.day, tzinfo=timezone.utc)
    elif isinstance(value, (int, float)):
        dt = datetime.fromtimestamp(float(value), tz=timezone.utc)
    elif isinstance(value, str):
        raw = value.strip()
        if not raw:
            return None
        cleaned = re.sub(r"\s+(?:UTC|GMT)$", "Z", raw, flags=re.IGNORECASE)
        iso_candidate = cleaned[:-1] + "+00:00" if cleaned.endswith(("Z", "z")) else cleaned
        dt = None
        try:
            dt = datetime.fromisoformat(iso_candidate)
        except ValueError:
            no_z = re.sub(r"\s*(?:UTC|GMT|Z)$", "", raw, flags=re.IGNORECASE).strip()
            for fmt in _FALLBACK_DT_FORMATS:
                try:
                    dt = datetime.strptime(no_z, fmt)
                    break
                except ValueError:
                    continue
        if dt is None:
            raise ValueError(
                f"Invalid timestamp {value!r}. Expected ISO-8601 (e.g. 2026-02-20T09:00:00Z or 2026-02-20)."
            )
    else:
        raise ValueError(f"Invalid timestamp: {value!r}")

    if dt.tzinfo is None:
        return dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def new_id(prefix: str) -> str:
    """Generate a compact readable unique identifier."""
    return f"{prefix}_{uuid4().hex[:10]}"


class MemoryStatus(str, Enum):
    CURRENT = "current"
    HISTORICAL = "historical"
    DISPUTED = "disputed"
    REJECTED = "rejected"


class DecisionType(str, Enum):
    ADD = "ADD"
    REPLACE = "REPLACE"
    MODIFY = "MODIFY"
    COEXIST = "COEXIST"
    REJECT = "REJECT"


class EdgeType(str, Enum):
    DEPENDS_ON = "DEPENDS_ON"
    SUPERSEDES = "SUPERSEDES"
    CONTRADICTS = "CONTRADICTS"
    MODIFIES = "MODIFIES"
    COEXISTS_WITH = "COEXISTS_WITH"


class SourceType(str, Enum):
    TELEMETRY = "telemetry"
    DEPLOYMENT_LOG = "deployment_log"
    OFFICIAL_DOC = "official_doc"
    RUNBOOK = "runbook"
    ENGINEER = "engineer"
    MEETING_NOTES = "meeting_notes"
    SLACK = "slack"
    LLM_EXTRACTION = "llm_extraction"
    RUMOR = "rumor"
    UNKNOWN = "unknown"


class Provenance(BaseModel):
    """Source attribution and evidence for a memory claim or edge."""

    source_id: str = Field(default_factory=lambda: new_id("src"))
    source_name: str
    source_type: SourceType = SourceType.UNKNOWN
    reliability: float = Field(default=0.75, ge=0.0, le=1.0)
    timestamp: datetime = Field(default_factory=utc_now)
    evidence_snippet: str = ""

    @field_validator("timestamp", mode="before")
    @classmethod
    def _ensure_utc(cls, value: Any) -> datetime:
        parsed = parse_flexible_datetime(value)
        if parsed is None:
            return utc_now()
        return parsed


class MutationRecord(BaseModel):
    """Audit entry capturing every lifecycle change on a memory node."""

    timestamp: datetime = Field(default_factory=utc_now)
    action: str
    actor: str = "memorymesh_engine"
    reason: str
    previous_status: Optional[MemoryStatus] = None
    new_status: Optional[MemoryStatus] = None
    related_node_id: Optional[str] = None


class ConfidenceBreakdown(BaseModel):
    """Transparent decomposition of a node's confidence score."""

    source_reliability: float = Field(ge=0.0, le=1.0)
    corroboration_bonus: float = Field(default=0.0, ge=0.0, le=0.3)
    temporal_fit: float = Field(default=1.0, ge=0.0, le=1.0)
    context_specificity: float = Field(default=1.0, ge=0.0, le=1.0)
    dispute_penalty: float = Field(default=0.0, ge=0.0, le=0.5)
    final_score: float = Field(ge=0.0, le=1.0)


class ExtractedClaim(BaseModel):
    """Structured canonical representation extracted from memory text."""

    entity: str
    slot: str
    value: str
    polarity: int = Field(default=1, ge=-1, le=1)
    is_transition: bool = False
    is_refinement: bool = False
    is_alternative: bool = False
    depends_on_entities: List[str] = Field(default_factory=list)
    keywords: List[str] = Field(default_factory=list)


class MemoryNode(BaseModel):
    """A temporal, provenance-backed unit of knowledge in the MemoryMesh graph."""

    id: str = Field(default_factory=lambda: new_id("mem"))
    content: str
    entity: str
    slot: str = "general"
    value: str = ""
    polarity: int = Field(default=1, ge=-1, le=1)
    context: List[str] = Field(default_factory=list)
    valid_from: datetime = Field(default_factory=utc_now)
    valid_to: Optional[datetime] = None
    ingested_at: datetime = Field(default_factory=utc_now)
    status: MemoryStatus = MemoryStatus.CURRENT
    confidence: float = Field(default=0.75, ge=0.0, le=1.0)
    confidence_breakdown: Optional[ConfidenceBreakdown] = None
    provenance: Provenance
    corroborations: List[Provenance] = Field(default_factory=list)
    mutation_history: List[MutationRecord] = Field(default_factory=list)
    metadata: Dict[str, Any] = Field(default_factory=dict)

    @field_validator("valid_from", "valid_to", "ingested_at", mode="before")
    @classmethod
    def _normalize_dt(cls, value: Any) -> Optional[datetime]:
        return parse_flexible_datetime(value)

    @field_validator("context", mode="before")
    @classmethod
    def _normalize_context(cls, value: Any) -> List[str]:
        if value is None:
            return []
        if isinstance(value, str):
            parts = [p.strip() for p in value.split(",") if p.strip()]
            return sorted(set(parts))
        return sorted({str(v).strip() for v in value if str(v).strip()})


class MemoryEdge(BaseModel):
    """Directed relationship edge between two memory nodes."""

    id: str = Field(default_factory=lambda: new_id("edge"))
    source_id: str
    target_id: str
    edge_type: EdgeType
    weight: float = Field(default=1.0, ge=0.0, le=1.0)
    context: List[str] = Field(default_factory=list)
    valid_from: datetime = Field(default_factory=utc_now)
    valid_to: Optional[datetime] = None
    created_at: datetime = Field(default_factory=utc_now)
    rationale: str = ""
    provenance: Optional[Provenance] = None


Edge = MemoryEdge


class ConflictRecord(BaseModel):
    """Explicit conflict / state-transition audit record."""

    id: str = Field(default_factory=lambda: new_id("conf"))
    incoming_node_id: str
    existing_node_id: str
    conflict_type: str  # contradiction, supersession, refinement, duplicate, low_confidence, stale
    resolution: DecisionType
    severity: str = "medium"  # low, medium, high
    explanation: str
    context: List[str] = Field(default_factory=list)
    detected_at: datetime = Field(default_factory=utc_now)
    resolved: bool = False


ConflictEvent = ConflictRecord


class DecisionResult(BaseModel):
    """Outcome produced by the MemoryEngine upon ingesting a candidate memory."""

    decision: DecisionType
    node: MemoryNode
    affected_nodes: List[str] = Field(default_factory=list)
    edges_created: List[MemoryEdge] = Field(default_factory=list)
    conflicts_detected: List[ConflictRecord] = Field(default_factory=list)
    confidence_breakdown: ConfidenceBreakdown
    rationale: str
    extracted_claim: ExtractedClaim


class IngestResponse(DecisionResult):
    """API response returning the decision plus the updated graph snapshot."""

    graph: Dict[str, Any] = Field(default_factory=dict)


class MemoryIngestInput(BaseModel):
    """Input payload for ingesting a new memory into the engine/API."""

    content: str = Field(min_length=1)
    entity: Optional[str] = None
    slot: Optional[str] = None
    value: Optional[str] = None
    context: List[str] = Field(default_factory=list)
    source_id: Optional[str] = None
    source_name: str = "user_input"
    source_type: SourceType = SourceType.ENGINEER
    reliability: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    timestamp: Optional[datetime] = None
    valid_from: Optional[datetime] = None
    evidence_snippet: Optional[str] = None
    depends_on: List[str] = Field(default_factory=list)
    metadata: Dict[str, Any] = Field(default_factory=dict)

    @field_validator("timestamp", "valid_from", mode="before")
    @classmethod
    def _normalize_optional_dt(cls, value: Any) -> Optional[datetime]:
        return parse_flexible_datetime(value)


class Citation(BaseModel):
    """Formatted provenance citation for a retrieved fact."""

    node_id: str
    entity: str
    status: MemoryStatus
    source_id: str
    source_name: str
    source_type: SourceType
    reliability: float
    timestamp: datetime
    evidence_snippet: str
    formatted: str


class ConflictWarning(BaseModel):
    """Warning surfaced during retrieval when facts or dependencies are disputed."""

    conflict_id: str
    severity: str
    entity: str
    message: str
    node_ids: List[str] = Field(default_factory=list)


class DependencyItem(BaseModel):
    """Dependency link surfaced alongside retrieved memories."""

    from_node_id: str
    to_node_id: str
    edge_type: EdgeType
    from_entity: str
    to_entity: str
    to_content: str
    to_status: MemoryStatus
    rationale: str = ""


class TimelineEntry(BaseModel):
    """Single chronological event in an entity's temporal history."""

    node_id: str
    content: str
    slot: str
    value: str
    status: MemoryStatus
    context: List[str]
    valid_from: datetime
    valid_to: Optional[datetime] = None
    confidence: float
    source_name: str
    source_type: SourceType
    transitions_to: List[str] = Field(default_factory=list)
    transition_types: List[str] = Field(default_factory=list)


class EntityTimelineResponse(BaseModel):
    """Complete timeline view for a given entity."""

    entity: str
    context_filter: List[str] = Field(default_factory=list)
    current_facts: List[MemoryNode] = Field(default_factory=list)
    disputed_facts: List[MemoryNode] = Field(default_factory=list)
    historical_facts: List[MemoryNode] = Field(default_factory=list)
    timeline: List[TimelineEntry] = Field(default_factory=list)
    conflicts: List[ConflictRecord] = Field(default_factory=list)


class QueryRequest(BaseModel):
    """Input payload for context-aware and point-in-time retrieval."""

    query: str = Field(min_length=1)
    entity: Optional[str] = None
    context: List[str] = Field(default_factory=list)
    as_of: Optional[datetime] = None
    include_historical: bool = True
    include_dependencies: bool = True
    limit: int = Field(default=10, ge=1, le=100)

    @field_validator("as_of", mode="before")
    @classmethod
    def _normalize_as_of(cls, value: Any) -> Optional[datetime]:
        return parse_flexible_datetime(value)


class QueryResponse(BaseModel):
    """Structured response returned by MemoryRetriever."""

    query: str
    as_of: Optional[datetime] = None
    context_filter: List[str] = Field(default_factory=list)
    active_facts: List[MemoryNode] = Field(default_factory=list)
    historical_transitions: List[MemoryNode] = Field(default_factory=list)
    dependencies: List[DependencyItem] = Field(default_factory=list)
    conflict_warnings: List[ConflictWarning] = Field(default_factory=list)
    citations: List[Citation] = Field(default_factory=list)
    synthesized_answer: str
    total_candidates: int = 0


RetrievalResponse = QueryResponse


class ScenarioLoadRequest(BaseModel):
    """Request to load/reset a built-in conflict scenario."""

    scenario: str = "all"
    reset: bool = True


ScenarioRunRequest = ScenarioLoadRequest
