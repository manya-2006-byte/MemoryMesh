"""Contradiction detection and REPLACE / MODIFY / COEXIST / REJECT decision engine."""

from __future__ import annotations

import json
import os
import re
import urllib.error
import urllib.request
from difflib import SequenceMatcher
from typing import Any, Callable, Dict, List, Optional, Tuple

from .graph import MemoryGraph
from .models import (
    ConflictRecord,
    DecisionResult,
    DecisionType,
    EdgeType,
    ExtractedClaim,
    MemoryEdge,
    MemoryIngestInput,
    MemoryNode,
    MemoryStatus,
    SourceType,
    utc_now,
)
from .provenance import build_provenance, compute_confidence, record_mutation
from .temporal import contexts_disjoint, normalize_dt

OptionalLLMClassifier = Callable[
    [MemoryIngestInput, List[MemoryNode]], Optional[Dict[str, Any]]
]


def make_ollama_classifier(
    model: str = "llama3.2",
    base_url: str = "http://localhost:11434",
    timeout: float = 5.0,
) -> OptionalLLMClassifier:
    """Create an optional free/local Ollama LLM hook for classifying tricky conflicts.

    Falls back gracefully to ``None`` (deterministic rule engine) if Ollama is unreachable.
    """

    def _classify(
        incoming: MemoryIngestInput, existing: List[MemoryNode]
    ) -> Optional[Dict[str, Any]]:
        existing_summary = "\n".join(
            f"- [{n.status.value}] {n.content} (context={n.context}, valid_from={n.valid_from.isoformat()})"
            for n in existing[:5]
        )
        prompt = (
            "Classify the incoming memory against existing memories into one of: "
            "REPLACE, MODIFY, COEXIST, REJECT.\n"
            f"Incoming: {incoming.content} (context={incoming.context})\n"
            f"Existing:\n{existing_summary}\n"
            'Respond ONLY with JSON: {"decision": "...", "rationale": "..."}'
        )
        payload = json.dumps({"model": model, "prompt": prompt, "stream": False}).encode("utf-8")
        req = urllib.request.Request(
            f"{base_url.rstrip('/')}/api/generate",
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                body = json.loads(resp.read().decode("utf-8"))
            text = body.get("response", "")
            match = re.search(r"\{.*\}", text, flags=re.DOTALL)
            if not match:
                return None
            parsed = json.loads(match.group(0))
            if parsed.get("decision") in {"REPLACE", "MODIFY", "COEXIST", "REJECT"}:
                return parsed
        except (urllib.error.URLError, TimeoutError, ValueError, OSError):
            return None
        return None

    return _classify


_NEGATION_PATTERNS = [
    r"\bdoes not\b",
    r"\bdoesn't\b",
    r"\bdo not\b",
    r"\bdon't\b",
    r"\bis not\b",
    r"\bisn't\b",
    r"\bare not\b",
    r"\baren't\b",
    r"\bno longer\b",
    r"\bnot enabled\b",
    r"\bnot required\b",
    r"\bnot supported\b",
    r"\bdisabled\b",
    r"\bnever\b",
    r"\bcannot\b",
    r"\bcan't\b",
]

_TRANSITION_PATTERNS = [
    r"\bmigrated to\b",
    r"\bupgraded to\b",
    r"\bdowngraded to\b",
    r"\bswitched to\b",
    r"\bmoved to\b",
    r"\breplaced (?:by|with)\b",
    r"\btransitioned to\b",
    r"\bnow uses\b",
    r"\bnow runs\b",
    r"\bupdated to\b",
    r"\bchanged to\b",
    r"\bdeprecated\b",
    r"\bdecommissioned\b",
]

_REFINEMENT_PATTERNS = [
    r"\bspecifically\b",
    r"\bclarification\b",
    r"\brefinement\b",
    r"\badjusted to\b",
    r"\bexpanded to\b",
    r"\bextended to\b",
    r"\btuned to\b",
    r"\bcapped at\b",
    r"\bwith burst\b",
    r"\bincluding\b",
    r"\bwith uvloop\b",
    r"\bwith poetry\b",
    r"\bnarrow(?:ed|ing)?\b",
    r"\bscoped to\b",
    r"\bonly for\b",
    r"\bat \d{2}:\d{2}\b",
    r"\bupdate:\b",
]

_ALTERNATIVE_PATTERNS = [
    r"\balso supports\b",
    r"\balso uses\b",
    r"\bin addition to\b",
    r"\bcan also\b",
    r"\bfallback\b",
    r"\bsecondary\b",
    r"\balternatively\b",
]

_AUTHORITATIVE_SOURCES = {
    SourceType.TELEMETRY,
    SourceType.DEPLOYMENT_LOG,
    SourceType.OFFICIAL_DOC,
    SourceType.RUNBOOK,
}

_SOURCE_AUTHORITY_RANK: Dict[SourceType, int] = {
    SourceType.TELEMETRY: 5,
    SourceType.DEPLOYMENT_LOG: 5,
    SourceType.OFFICIAL_DOC: 4,
    SourceType.RUNBOOK: 4,
    SourceType.ENGINEER: 3,
    SourceType.MEETING_NOTES: 2,
    SourceType.LLM_EXTRACTION: 2,
    SourceType.SLACK: 1,
    SourceType.UNKNOWN: 1,
    SourceType.RUMOR: 0,
}


def _is_same_source(a: Any, b: Any) -> bool:
    """Return True if two Provenance objects represent the same reporting source."""
    if a.source_id == b.source_id:
        return True
    return (
        a.source_name.strip().lower() == b.source_name.strip().lower()
        and a.source_type == b.source_type
    )

_OPPOSING_BOOLEANS = {
    "enabled": ("enabled", 1),
    "disabled": ("enabled", -1),
    "active": ("active", 1),
    "inactive": ("active", -1),
    "required": ("required", 1),
    "optional": ("required", -1),
    "true": ("true", 1),
    "false": ("true", -1),
    "on": ("on", 1),
    "off": ("on", -1),
}

_STOPWORDS = {
    "a", "an", "the", "is", "are", "was", "were", "to", "of", "in", "on", "for",
    "with", "by", "from", "at", "as", "and", "or", "that", "this", "it", "be",
}


def _clean_text(text: str) -> str:
    return re.sub(r"\s+", " ", text.strip().rstrip("."))


_CONTEXT_QUALIFIER_SPECS: List[Tuple[re.Pattern[str], str, str]] = [
    (re.compile(r"\b(?:in|on|for)\s+(?:production|prod)\b", re.IGNORECASE), "env", "env:prod"),
    (re.compile(r"\b(?:in|on|for)\s+(?:staging|stage)\b", re.IGNORECASE), "env", "env:staging"),
    (re.compile(r"\b(?:in|on|for)\s+(?:development|dev)\b", re.IGNORECASE), "env", "env:dev"),
    (re.compile(r"\b(?:in|on|for)\s+(?:qa)\b", re.IGNORECASE), "env", "env:qa"),
    (re.compile(r"\b(?:in|on|for)\s+(?:testing|test)\b", re.IGNORECASE), "env", "env:test"),
]


def _extract_context_and_clean_value(
    content: str,
    value: str,
    explicit_context: Optional[List[str]] = None,
) -> Tuple[str, List[str]]:
    """Strip embedded environment qualifiers from `value` and merge implied context tags."""
    ctx = [c.strip() for c in (explicit_context or []) if c.strip()]
    existing_keys = {c.split(":", 1)[0].strip().lower() for c in ctx if ":" in c}

    cleaned_val = value.strip()
    for pattern, key, tag in _CONTEXT_QUALIFIER_SPECS:
        matched_in_content = bool(pattern.search(content))
        matched_in_val = bool(pattern.search(cleaned_val))
        if matched_in_content or matched_in_val:
            if key not in existing_keys and tag not in ctx:
                ctx.append(tag)
                existing_keys.add(key)
        if matched_in_val:
            candidate = pattern.sub("", cleaned_val)
            candidate = re.sub(r"\s+", " ", candidate).strip(" ,;-")
            if candidate:
                cleaned_val = candidate

    return cleaned_val, sorted(set(ctx))


def _normalize_value(value: str) -> Tuple[str, int]:
    """Normalize a claim value and detect opposing boolean tokens."""
    cleaned = _clean_text(value).lower()
    polarity = 1
    for pat in _NEGATION_PATTERNS:
        if re.search(pat, cleaned):
            polarity = -1
            cleaned = re.sub(pat, " ", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    if cleaned in _OPPOSING_BOOLEANS:
        canon, bool_pol = _OPPOSING_BOOLEANS[cleaned]
        return canon, polarity * bool_pol
    return cleaned, polarity


def _infer_slot(text: str, value: str, verb: str = "") -> str:
    """Infer a canonical attribute slot name from claim text and value."""
    combined = f"{text} {value}".lower()
    if "python" in combined:
        return "runtime_python"
    if "node.js" in combined or "nodejs" in combined:
        return "runtime_node"
    if any(k in combined for k in ("depends on", "requires", "relies on", "backed by")):
        target = re.sub(r"[^a-z0-9]+", "_", value.lower()).strip("_")
        return f"dependency:{target or 'target'}"
    if any(k in combined for k in ("rate limit", "req/min", "rps")):
        return "rate_limit"
    if "ttl" in combined:
        return "ttl"
    if "timeout" in combined:
        return "timeout"
    if "port" in combined:
        return "port"
    if "region" in combined or any(r in combined for r in ("us-east", "us-west", "eu-west", "ap-south")):
        return "region"
    if "backup" in combined:
        return "backup_schedule"
    if any(k in combined for k in ("stripe", "payment gateway", "paypal", "checkout")):
        return "payment_provider"
    if any(k in combined for k in ("mfa", "2fa", "oauth", "saml", "tls", "encryption")):
        if "mfa" in combined or "2fa" in combined:
            return "mfa_policy"
        if "tls" in combined or "ssl" in combined:
            return "tls_policy"
        return "auth_policy"
    if any(k in combined for k in ("postgres", "mysql", "redis", "valkey", "memcached", "sqlite", "mongodb", "database", "db")):
        return "database"
    if "owner" in combined or "maintained by" in combined:
        return "owner"
    if "replica" in combined:
        return "replicas"
    if "status" in combined or verb in ("is", "are"):
        if any(w in combined for w in ("healthy", "degraded", "offline", "deprecated", "online", "active")):
            return "operational_status"
    return "general"


def extract_claim(
    content: str,
    *,
    explicit_entity: Optional[str] = None,
    explicit_slot: Optional[str] = None,
    explicit_value: Optional[str] = None,
    explicit_depends_on: Optional[List[str]] = None,
) -> ExtractedClaim:
    """Deterministically parse natural-language claim into structured slot/value/cues."""
    clean = _clean_text(content)
    lower = clean.lower()

    polarity = 1
    for pat in _NEGATION_PATTERNS:
        if re.search(pat, lower):
            polarity = -1
            break

    is_transition = any(re.search(p, lower) for p in _TRANSITION_PATTERNS)
    is_refinement = any(re.search(p, lower) for p in _REFINEMENT_PATTERNS)
    is_alternative = any(re.search(p, lower) for p in _ALTERNATIVE_PATTERNS)

    subject_source = re.sub(
        r"^(?:specifically|clarification|refinement|update|note)\s*[:,-]?\s*",
        "",
        clean,
        flags=re.IGNORECASE,
    )

    entity = explicit_entity.strip() if explicit_entity else ""
    value = explicit_value.strip() if explicit_value else ""
    verb_matched = ""

    depends_entities: List[str] = list(explicit_depends_on or [])
    dep_match = re.search(
        r"^([A-Za-z0-9][A-Za-z0-9 _.-]{1,48}?)\s+"
        r"(?:depends on|requires|relies on|connects to|backed by|calls)\s+"
        r"([A-Za-z0-9][A-Za-z0-9 _.-]{1,48}?)(?:\s+(?:for|in|when|with)\b.*)?$",
        subject_source,
        flags=re.IGNORECASE,
    )
    if dep_match:
        if not entity:
            entity = dep_match.group(1).strip()
        dep_target = dep_match.group(2).strip().rstrip(".,;")
        if dep_target and dep_target not in depends_entities:
            depends_entities.append(dep_target)
        if not value:
            value = dep_target

    if not entity or not value:
        svo_match = re.match(
            r"^([A-Za-z0-9][A-Za-z0-9 _./-]{1,48}?)\s+"
            r"(migrated to|upgraded to|downgraded to|switched to|moved to|transitioned to|"
            r"now uses|now runs on|now runs|also supports|also uses|uses|runs on|runs|"
            r"is hosted in|is located in|is set to|adjusted to|expanded to|capped at|"
            r"supports|has|is|are|does not use|does not support|does not have|no longer uses)\s+"
            r"(.+)$",
            subject_source,
            flags=re.IGNORECASE,
        )
        if svo_match:
            if not entity:
                entity = svo_match.group(1).strip()
            verb_matched = svo_match.group(2).strip().lower()
            if not value:
                value = svo_match.group(3).strip()
        else:
            if not entity:
                words = subject_source.split()
                entity = " ".join(words[:2]) if len(words) >= 2 else (words[0] if words else "Unknown")
            if not value:
                value = subject_source

    slot = explicit_slot.strip() if explicit_slot else _infer_slot(clean, value, verb_matched)
    if not explicit_entity:
        for attr_suffix in (
            "rate limit",
            "ttl",
            "timeout",
            "port",
            "region",
            "backup window",
            "backup schedule",
            "owner",
        ):
            if entity.lower().endswith(f" {attr_suffix}"):
                entity = entity[: -(len(attr_suffix) + 1)].strip()
                break

    if not explicit_value:
        value, _ = _extract_context_and_clean_value(clean, value)

    _, val_pol = _normalize_value(value)
    if val_pol == -1:
        polarity = -1

    keywords = sorted(
        {
            tok
            for tok in re.findall(r"[a-z0-9_.:-]+", lower)
            if len(tok) > 1 and tok not in _STOPWORDS
        }
    )

    return ExtractedClaim(
        entity=entity,
        slot=slot,
        value=value,
        polarity=polarity,
        is_transition=is_transition,
        is_refinement=is_refinement,
        is_alternative=is_alternative,
        depends_on_entities=depends_entities,
        keywords=keywords,
    )


def _text_similarity(a: str, b: str) -> float:
    return SequenceMatcher(None, _clean_text(a).lower(), _clean_text(b).lower()).ratio()


def _values_compatible(val_a: str, pol_a: int, val_b: str, pol_b: int) -> bool:
    norm_a, p_a = _normalize_value(val_a)
    norm_b, p_b = _normalize_value(val_b)
    eff_a = pol_a * p_a if p_a != 1 else pol_a
    eff_b = pol_b * p_b if p_b != 1 else pol_b
    return norm_a == norm_b and eff_a == eff_b


def _is_value_refinement(existing_val: str, incoming_val: str, claim: ExtractedClaim) -> bool:
    """Return True if incoming claim refines/elaborates existing value rather than replacing it."""
    norm_old, _ = _normalize_value(existing_val)
    norm_new, _ = _normalize_value(incoming_val)
    if claim.is_transition:
        return False
    if claim.is_refinement:
        return True
    if norm_old and norm_old in norm_new and len(norm_new) > len(norm_old) + 3:
        return True
    return False


class MemoryEngine:
    """Decision engine resolving REPLACE, MODIFY, COEXIST, and REJECT on ingestion."""

    def __init__(
        self,
        graph: Optional[MemoryGraph] = None,
        *,
        min_confidence_threshold: float = 0.30,
        llm_classifier: Optional[OptionalLLMClassifier] = None,
        ollama_model: Optional[str] = None,
    ) -> None:
        self.graph = graph or MemoryGraph()
        self.min_confidence_threshold = min_confidence_threshold
        env_ollama = os.environ.get("MEMORYMESH_OLLAMA_MODEL")
        resolved_model = ollama_model or env_ollama
        if llm_classifier is not None:
            self.llm_classifier = llm_classifier
        elif resolved_model:
            self.llm_classifier = make_ollama_classifier(model=resolved_model)
        else:
            self.llm_classifier = None

    def ingest(self, item: MemoryIngestInput) -> DecisionResult:
        """Evaluate an incoming memory claim against existing graph state and persist result."""
        now = utc_now()
        valid_from = normalize_dt(item.valid_from or item.timestamp or now)
        assert valid_from is not None
        prov_ts = normalize_dt(item.timestamp or valid_from)
        assert prov_ts is not None

        provenance = build_provenance(
            source_id=item.source_id,
            source_name=item.source_name,
            source_type=item.source_type,
            reliability=item.reliability,
            timestamp=prov_ts,
            evidence_snippet=item.evidence_snippet or item.content,
        )

        claim = extract_claim(
            item.content,
            explicit_entity=item.entity,
            explicit_slot=item.slot,
            explicit_value=item.value,
            explicit_depends_on=item.depends_on,
        )
        _, merged_context = _extract_context_and_clean_value(
            item.content, claim.value, item.context
        )

        conf_breakdown = compute_confidence(
            provenance,
            corroborations=0,
            temporal_fit=1.0,
            context_tags=merged_context,
            is_disputed=False,
        )

        candidate_node = MemoryNode(
            content=item.content.strip(),
            entity=claim.entity,
            slot=claim.slot,
            value=claim.value,
            polarity=claim.polarity,
            context=merged_context,
            valid_from=valid_from,
            valid_to=None,
            ingested_at=now,
            status=MemoryStatus.CURRENT,
            confidence=conf_breakdown.final_score,
            confidence_breakdown=conf_breakdown,
            provenance=provenance,
            metadata={
                **item.metadata,
                "keywords": claim.keywords,
            },
        )

        entity_nodes = self.graph.find_nodes_by_entity(claim.entity, include_rejected=False)
        same_slot_active = [
            n
            for n in entity_nodes
            if n.slot == claim.slot and n.status in (MemoryStatus.CURRENT, MemoryStatus.DISPUTED)
        ]
        same_slot_historical = [
            n
            for n in entity_nodes
            if n.slot == claim.slot and n.status == MemoryStatus.HISTORICAL
        ]

        overlapping_active = [
            n for n in same_slot_active if not contexts_disjoint(n.context, candidate_node.context)
        ]
        disjoint_active = [
            n for n in same_slot_active if contexts_disjoint(n.context, candidate_node.context)
        ]

        llm_hint: Optional[Dict[str, Any]] = None
        if self.llm_classifier is not None and overlapping_active:
            llm_hint = self.llm_classifier(item, overlapping_active)

        with self.graph.transaction():
            return self._ingest_in_tx(
                item=item,
                now=now,
                valid_from=valid_from,
                provenance=provenance,
                claim=claim,
                conf_breakdown=conf_breakdown,
                candidate_node=candidate_node,
                same_slot_historical=same_slot_historical,
                overlapping_active=overlapping_active,
                disjoint_active=disjoint_active,
                llm_hint=llm_hint,
            )

    def _ingest_in_tx(
        self,
        *,
        item: MemoryIngestInput,
        now: Any,
        valid_from: Any,
        provenance: Any,
        claim: ExtractedClaim,
        conf_breakdown: Any,
        candidate_node: MemoryNode,
        same_slot_historical: List[MemoryNode],
        overlapping_active: List[MemoryNode],
        disjoint_active: List[MemoryNode],
        llm_hint: Optional[Dict[str, Any]],
    ) -> DecisionResult:
        edges_created: List[MemoryEdge] = []
        conflicts_detected: List[ConflictRecord] = []
        affected_nodes: List[str] = []

        # ------------------------------------------------------------------
        # 1. REJECT: Low-confidence / unreliable noise
        # ------------------------------------------------------------------
        if conf_breakdown.final_score < self.min_confidence_threshold:
            candidate_node.status = MemoryStatus.REJECTED
            candidate_node.valid_to = valid_from
            rationale = (
                f"Rejected due to low confidence ({conf_breakdown.final_score:.2f} < "
                f"{self.min_confidence_threshold:.2f}) from {provenance.source_type.value} "
                f"source '{provenance.source_name}'."
            )
            record_mutation(
                candidate_node,
                action="REJECT",
                reason=rationale,
                new_status=MemoryStatus.REJECTED,
                timestamp=now,
            )
            self.graph.add_node(candidate_node)
            if overlapping_active:
                conf = ConflictRecord(
                    incoming_node_id=candidate_node.id,
                    existing_node_id=overlapping_active[0].id,
                    conflict_type="low_confidence",
                    resolution=DecisionType.REJECT,
                    severity="low",
                    explanation=rationale,
                    context=candidate_node.context,
                    detected_at=now,
                    resolved=True,
                )
                self.graph.add_conflict(conf)
                conflicts_detected.append(conf)

            return DecisionResult(
                decision=DecisionType.REJECT,
                node=candidate_node,
                affected_nodes=[],
                edges_created=[],
                conflicts_detected=conflicts_detected,
                confidence_breakdown=conf_breakdown,
                rationale=rationale,
                extracted_claim=claim,
            )

        # ------------------------------------------------------------------
        # 2. REJECT: Stale claim predating an already-established newer state
        # ------------------------------------------------------------------
        newer_active = [
            n for n in overlapping_active if n.valid_from > candidate_node.valid_from
        ]
        if newer_active:
            newest = max(newer_active, key=lambda n: n.valid_from)
            candidate_node.status = MemoryStatus.REJECTED
            candidate_node.valid_to = candidate_node.valid_from
            rationale = (
                f"Rejected stale claim (valid_from={candidate_node.valid_from.isoformat()}) "
                f"predating current memory '{newest.content}' "
                f"(valid_from={newest.valid_from.isoformat()})."
            )
            record_mutation(
                candidate_node,
                action="REJECT",
                reason=rationale,
                new_status=MemoryStatus.REJECTED,
                related_node_id=newest.id,
                timestamp=now,
            )
            self.graph.add_node(candidate_node)
            conf = ConflictRecord(
                incoming_node_id=candidate_node.id,
                existing_node_id=newest.id,
                conflict_type="stale",
                resolution=DecisionType.REJECT,
                severity="low",
                explanation=rationale,
                context=candidate_node.context,
                detected_at=now,
                resolved=True,
            )
            self.graph.add_conflict(conf)
            conflicts_detected.append(conf)
            return DecisionResult(
                decision=DecisionType.REJECT,
                node=candidate_node,
                affected_nodes=[newest.id],
                edges_created=[],
                conflicts_detected=conflicts_detected,
                confidence_breakdown=conf_breakdown,
                rationale=rationale,
                extracted_claim=claim,
            )

        for hist in same_slot_historical:
            if (
                not contexts_disjoint(hist.context, candidate_node.context)
                and _values_compatible(hist.value, hist.polarity, claim.value, claim.polarity)
                and hist.valid_to is not None
                and candidate_node.valid_from <= hist.valid_to
            ):
                candidate_node.status = MemoryStatus.REJECTED
                candidate_node.valid_to = candidate_node.valid_from
                rationale = (
                    f"Rejected outdated claim matching already-historical memory '{hist.content}' "
                    f"(superseded at {hist.valid_to.isoformat()})."
                )
                record_mutation(
                    candidate_node,
                    action="REJECT",
                    reason=rationale,
                    new_status=MemoryStatus.REJECTED,
                    related_node_id=hist.id,
                    timestamp=now,
                )
                self.graph.add_node(candidate_node)
                conf = ConflictRecord(
                    incoming_node_id=candidate_node.id,
                    existing_node_id=hist.id,
                    conflict_type="stale",
                    resolution=DecisionType.REJECT,
                    severity="low",
                    explanation=rationale,
                    context=candidate_node.context,
                    detected_at=now,
                    resolved=True,
                )
                self.graph.add_conflict(conf)
                conflicts_detected.append(conf)
                return DecisionResult(
                    decision=DecisionType.REJECT,
                    node=candidate_node,
                    affected_nodes=[hist.id],
                    edges_created=[],
                    conflicts_detected=conflicts_detected,
                    confidence_breakdown=conf_breakdown,
                    rationale=rationale,
                    extracted_claim=claim,
                )

        # ------------------------------------------------------------------
        # 3. REJECT: Redundant duplicate in overlapping context
        # ------------------------------------------------------------------
        for existing in overlapping_active:
            if (
                _values_compatible(existing.value, existing.polarity, claim.value, claim.polarity)
                and not _is_value_refinement(existing.value, claim.value, claim)
                and (
                    _text_similarity(existing.content, candidate_node.content) >= 0.72
                    or _values_compatible(existing.value, existing.polarity, claim.value, claim.polarity)
                )
            ):
                if claim.is_alternative:
                    continue
                candidate_node.status = MemoryStatus.REJECTED
                candidate_node.valid_to = valid_from
                rationale = (
                    f"Rejected redundant duplicate of existing current memory '{existing.content}' "
                    f"in overlapping context {existing.context or ['global']}."
                )
                record_mutation(
                    candidate_node,
                    action="REJECT",
                    reason=rationale,
                    new_status=MemoryStatus.REJECTED,
                    related_node_id=existing.id,
                    timestamp=now,
                )
                self.graph.add_node(candidate_node)
                conf = ConflictRecord(
                    incoming_node_id=candidate_node.id,
                    existing_node_id=existing.id,
                    conflict_type="duplicate",
                    resolution=DecisionType.REJECT,
                    severity="low",
                    explanation=rationale,
                    context=candidate_node.context,
                    detected_at=now,
                    resolved=True,
                )
                self.graph.add_conflict(conf)
                conflicts_detected.append(conf)
                return DecisionResult(
                    decision=DecisionType.REJECT,
                    node=candidate_node,
                    affected_nodes=[existing.id],
                    edges_created=[],
                    conflicts_detected=conflicts_detected,
                    confidence_breakdown=conf_breakdown,
                    rationale=rationale,
                    extracted_claim=claim,
                )

        # ------------------------------------------------------------------
        # Evaluate decisions against overlapping_active nodes
        # ------------------------------------------------------------------
        decision = DecisionType.COEXIST
        rationale = ""

        if overlapping_active:
            forced_decision = llm_hint.get("decision") if llm_hint else None

            refinement_targets = [
                n for n in overlapping_active if _is_value_refinement(n.value, claim.value, claim)
            ]
            if (refinement_targets or forced_decision == DecisionType.MODIFY.value) and not claim.is_transition:
                decision = DecisionType.MODIFY
                targets = refinement_targets or overlapping_active
                rationale = (
                    f"Modified/refined existing memory for {claim.entity} ({claim.slot}) "
                    f"with additional detail/parameters while preserving prior history."
                )
                record_mutation(
                    candidate_node,
                    action="CREATE_MODIFICATION",
                    reason=rationale,
                    new_status=MemoryStatus.CURRENT,
                    timestamp=now,
                )
                self.graph.add_node(candidate_node)
                for target in targets:
                    prev = target.status
                    target.status = MemoryStatus.HISTORICAL
                    target.valid_to = valid_from
                    record_mutation(
                        target,
                        action="MODIFIED",
                        reason=f"Refined by {candidate_node.id}: {candidate_node.content}",
                        previous_status=prev,
                        new_status=MemoryStatus.HISTORICAL,
                        related_node_id=candidate_node.id,
                        timestamp=now,
                    )
                    self.graph.update_node(target)
                    affected_nodes.append(target.id)

                    edge = MemoryEdge(
                        source_id=candidate_node.id,
                        target_id=target.id,
                        edge_type=EdgeType.MODIFIES,
                        weight=conf_breakdown.final_score,
                        context=candidate_node.context,
                        valid_from=valid_from,
                        rationale=rationale,
                        provenance=provenance,
                    )
                    self.graph.add_edge(edge)
                    edges_created.append(edge)
                    self._relink_dependents(target.id, candidate_node.id, edges_created)

                    conf = ConflictRecord(
                        incoming_node_id=candidate_node.id,
                        existing_node_id=target.id,
                        conflict_type="refinement",
                        resolution=DecisionType.MODIFY,
                        severity="low",
                        explanation=rationale,
                        context=candidate_node.context,
                        detected_at=now,
                        resolved=True,
                    )
                    self.graph.add_conflict(conf)
                    conflicts_detected.append(conf)

            elif claim.is_alternative and forced_decision != DecisionType.REPLACE.value:
                decision = DecisionType.COEXIST
                rationale = (
                    f"Coexisting alternative capability/configuration for {claim.entity} "
                    f"({claim.slot}); kept alongside existing current memory."
                )
                record_mutation(
                    candidate_node,
                    action="CREATE_COEXISTING_ALTERNATIVE",
                    reason=rationale,
                    new_status=MemoryStatus.CURRENT,
                    timestamp=now,
                )
                self.graph.add_node(candidate_node)
                for target in overlapping_active:
                    edge = MemoryEdge(
                        source_id=candidate_node.id,
                        target_id=target.id,
                        edge_type=EdgeType.COEXISTS_WITH,
                        weight=conf_breakdown.final_score,
                        context=candidate_node.context,
                        valid_from=valid_from,
                        rationale="Valid alternative claim in overlapping context",
                        provenance=provenance,
                    )
                    self.graph.add_edge(edge)
                    edges_created.append(edge)
                    affected_nodes.append(target.id)

            else:
                should_replace = self._should_replace(
                    candidate_node,
                    overlapping_active,
                    claim,
                    forced_decision=forced_decision,
                )
                if should_replace:
                    decision = DecisionType.REPLACE
                    rationale = (
                        f"Replaced prior memory for {claim.entity} ({claim.slot}) with newer/"
                        f"authoritative claim '{candidate_node.content}'."
                    )
                    record_mutation(
                        candidate_node,
                        action="CREATE_SUPERSESSION",
                        reason=rationale,
                        new_status=MemoryStatus.CURRENT,
                        timestamp=now,
                    )
                    self.graph.add_node(candidate_node)

                    for target in overlapping_active:
                        prev = target.status
                        target.status = MemoryStatus.HISTORICAL
                        target.valid_to = (
                            valid_from if valid_from >= target.valid_from else target.valid_from
                        )
                        record_mutation(
                            target,
                            action="SUPERSEDED",
                            reason=f"Superseded by {candidate_node.id}: {candidate_node.content}",
                            previous_status=prev,
                            new_status=MemoryStatus.HISTORICAL,
                            related_node_id=candidate_node.id,
                            timestamp=now,
                        )
                        self.graph.update_node(target)
                        affected_nodes.append(target.id)

                        edge = MemoryEdge(
                            source_id=candidate_node.id,
                            target_id=target.id,
                            edge_type=EdgeType.SUPERSEDES,
                            weight=conf_breakdown.final_score,
                            context=candidate_node.context,
                            valid_from=valid_from,
                            rationale=rationale,
                            provenance=provenance,
                        )
                        self.graph.add_edge(edge)
                        edges_created.append(edge)

                        self._relink_dependents(target.id, candidate_node.id, edges_created)

                        for open_conf in self.graph.list_conflicts(entity=claim.entity, unresolved_only=True):
                            if target.id in (open_conf.incoming_node_id, open_conf.existing_node_id):
                                open_conf.resolved = True
                                self.graph.update_conflict(open_conf)

                        conf = ConflictRecord(
                            incoming_node_id=candidate_node.id,
                            existing_node_id=target.id,
                            conflict_type="supersession",
                            resolution=DecisionType.REPLACE,
                            severity="medium",
                            explanation=rationale,
                            context=candidate_node.context,
                            detected_at=now,
                            resolved=True,
                        )
                        self.graph.add_conflict(conf)
                        conflicts_detected.append(conf)
                else:
                    decision = DecisionType.COEXIST
                    disputed_conf = compute_confidence(
                        provenance,
                        corroborations=0,
                        temporal_fit=0.85,
                        context_tags=candidate_node.context,
                        is_disputed=True,
                    )
                    candidate_node.status = MemoryStatus.DISPUTED
                    candidate_node.confidence = disputed_conf.final_score
                    candidate_node.confidence_breakdown = disputed_conf
                    conf_breakdown = disputed_conf

                    rationale = (
                        f"Coexisting contradiction detected for {claim.entity} ({claim.slot}): "
                        f"'{candidate_node.content}' clashes with active claim(s) without clear "
                        f"supersession; both marked DISPUTED pending authoritative resolution."
                    )
                    record_mutation(
                        candidate_node,
                        action="MARK_DISPUTED",
                        reason=rationale,
                        new_status=MemoryStatus.DISPUTED,
                        timestamp=now,
                    )
                    self.graph.add_node(candidate_node)

                    for target in overlapping_active:
                        prev = target.status
                        target_conf = compute_confidence(
                            target.provenance,
                            corroborations=len(target.corroborations),
                            temporal_fit=0.85,
                            context_tags=target.context,
                            is_disputed=True,
                        )
                        target.status = MemoryStatus.DISPUTED
                        target.confidence = target_conf.final_score
                        target.confidence_breakdown = target_conf
                        record_mutation(
                            target,
                            action="MARK_DISPUTED",
                            reason=f"Contradicted by {candidate_node.id}: {candidate_node.content}",
                            previous_status=prev,
                            new_status=MemoryStatus.DISPUTED,
                            related_node_id=candidate_node.id,
                            timestamp=now,
                        )
                        self.graph.update_node(target)
                        affected_nodes.append(target.id)

                        edge = MemoryEdge(
                            source_id=candidate_node.id,
                            target_id=target.id,
                            edge_type=EdgeType.CONTRADICTS,
                            weight=conf_breakdown.final_score,
                            context=candidate_node.context,
                            valid_from=valid_from,
                            rationale=rationale,
                            provenance=provenance,
                        )
                        self.graph.add_edge(edge)
                        edges_created.append(edge)

                        conf = ConflictRecord(
                            incoming_node_id=candidate_node.id,
                            existing_node_id=target.id,
                            conflict_type="contradiction",
                            resolution=DecisionType.COEXIST,
                            severity="high",
                            explanation=rationale,
                            context=candidate_node.context,
                            detected_at=now,
                            resolved=False,
                        )
                        self.graph.add_conflict(conf)
                        conflicts_detected.append(conf)

        else:
            if disjoint_active:
                decision = DecisionType.COEXIST
                rationale = (
                    f"Context-isolated COEXIST for {claim.entity} ({claim.slot}) in context "
                    f"{candidate_node.context}; preserved alongside distinct-context memories."
                )
                action_name = "CREATE_COEXISTING"
            else:
                decision = DecisionType.ADD
                rationale = (
                    f"Accepted new memory for {claim.entity} ({claim.slot}) in context "
                    f"{candidate_node.context or ['global']} as CURRENT."
                )
                action_name = "ADD"
            record_mutation(
                candidate_node,
                action=action_name,
                reason=rationale,
                new_status=MemoryStatus.CURRENT,
                timestamp=now,
            )
            self.graph.add_node(candidate_node)

            for d_node in disjoint_active:
                edge = MemoryEdge(
                    source_id=candidate_node.id,
                    target_id=d_node.id,
                    edge_type=EdgeType.COEXISTS_WITH,
                    weight=1.0,
                    context=candidate_node.context,
                    valid_from=valid_from,
                    rationale=f"Context-isolated scopes: {candidate_node.context} vs {d_node.context}",
                    provenance=provenance,
                )
                self.graph.add_edge(edge)
                edges_created.append(edge)
                affected_nodes.append(d_node.id)

        self._link_dependencies(candidate_node, claim, edges_created)

        return DecisionResult(
            decision=decision,
            node=candidate_node,
            affected_nodes=affected_nodes,
            edges_created=edges_created,
            conflicts_detected=conflicts_detected,
            confidence_breakdown=conf_breakdown,
            rationale=rationale,
            extracted_claim=claim,
        )

    def _should_replace(
        self,
        incoming: MemoryNode,
        existing_nodes: List[MemoryNode],
        claim: ExtractedClaim,
        *,
        forced_decision: Optional[str] = None,
    ) -> bool:
        if forced_decision == DecisionType.REPLACE.value:
            return True
        if forced_decision == DecisionType.COEXIST.value:
            return False

        # Resolving an existing dispute with an authoritative or high-reliability source
        has_disputed = any(n.status == MemoryStatus.DISPUTED for n in existing_nodes)
        if has_disputed and (
            incoming.provenance.source_type in _AUTHORITATIVE_SOURCES
            or incoming.provenance.reliability >= 0.85
        ):
            latest_ts = max(n.valid_from for n in existing_nodes)
            if incoming.valid_from >= latest_ts:
                return True

        # Explicit state-transition wording (e.g. "migrated to", "upgraded to")
        if claim.is_transition and incoming.confidence >= 0.50:
            if all(incoming.valid_from >= n.valid_from for n in existing_nodes):
                return True

        latest_existing = max(existing_nodes, key=lambda n: n.valid_from)
        if incoming.valid_from <= latest_existing.valid_from:
            return False

        in_rel = round(incoming.provenance.reliability, 4)
        ex_rel = round(latest_existing.provenance.reliability, 4)
        in_rank = _SOURCE_AUTHORITY_RANK.get(incoming.provenance.source_type, 1)
        ex_rank = _SOURCE_AUTHORITY_RANK.get(latest_existing.provenance.source_type, 1)

        # Rule A: Controlled same-source update with strictly later valid_from
        # and equal or higher reliability/confidence.
        if (
            _is_same_source(incoming.provenance, latest_existing.provenance)
            and in_rel >= ex_rel
            and incoming.confidence >= self.min_confidence_threshold
        ):
            return True

        # Rule B: Strictly more authoritative source with later valid_from
        if (
            in_rank > ex_rank
            and incoming.provenance.source_type in _AUTHORITATIVE_SOURCES
            and in_rel >= ex_rel - 0.05
        ):
            return True

        # Rule C: Clear multi-day temporal progression (>= 24h) from a comparably
        # reliable or authoritative source.
        time_delta_seconds = (incoming.valid_from - latest_existing.valid_from).total_seconds()
        if (
            time_delta_seconds >= 86400
            and round(incoming.confidence, 4) >= 0.50
            and (
                incoming.provenance.source_type in _AUTHORITATIVE_SOURCES
                or round(incoming.confidence, 4) >= round(latest_existing.confidence - 0.10, 4)
            )
        ):
            return True

        return False

    def _link_dependencies(
        self,
        node: MemoryNode,
        claim: ExtractedClaim,
        edges_created: List[MemoryEdge],
    ) -> None:
        seen_targets: set[str] = set()
        for dep_entity in claim.depends_on_entities:
            if dep_entity.strip().lower() == node.entity.strip().lower():
                continue
            target_nodes = [
                n
                for n in self.graph.find_nodes_by_entity(dep_entity, include_rejected=False)
                if n.status in (MemoryStatus.CURRENT, MemoryStatus.DISPUTED)
                and not contexts_disjoint(n.context, node.context)
            ]
            for target in target_nodes:
                if target.id in seen_targets:
                    continue
                seen_targets.add(target.id)
                edge = MemoryEdge(
                    source_id=node.id,
                    target_id=target.id,
                    edge_type=EdgeType.DEPENDS_ON,
                    weight=1.0,
                    context=node.context,
                    valid_from=node.valid_from,
                    rationale=f"{node.entity} depends on {target.entity}",
                    provenance=node.provenance,
                )
                self.graph.add_edge(edge)
                edges_created.append(edge)

    def _relink_dependents(
        self,
        old_target_id: str,
        new_target_id: str,
        edges_created: List[MemoryEdge],
    ) -> None:
        incoming_deps = self.graph.get_edges(
            node_id=old_target_id,
            edge_type=EdgeType.DEPENDS_ON,
            direction="in",
        )
        for dep_edge in incoming_deps:
            source_node = self.graph.get_node(dep_edge.source_id)
            if source_node is None or source_node.status not in (
                MemoryStatus.CURRENT,
                MemoryStatus.DISPUTED,
            ):
                continue
            already = any(
                e.target_id == new_target_id
                for e in self.graph.get_edges(
                    node_id=source_node.id, edge_type=EdgeType.DEPENDS_ON, direction="out"
                )
            )
            if not already:
                new_dep = MemoryEdge(
                    source_id=source_node.id,
                    target_id=new_target_id,
                    edge_type=EdgeType.DEPENDS_ON,
                    weight=dep_edge.weight,
                    context=source_node.context,
                    valid_from=source_node.valid_from,
                    rationale=f"Re-linked dependency after {old_target_id} superseded by {new_target_id}",
                    provenance=source_node.provenance,
                )
                self.graph.add_edge(new_dep)
                edges_created.append(new_dep)
