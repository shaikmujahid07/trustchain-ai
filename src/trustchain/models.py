"""Pydantic data models for TrustChain AI's audit trail, evidence graph, and feedback loop."""

from __future__ import annotations

from datetime import datetime, timezone
from enum import Enum
from typing import Any

from pydantic import BaseModel, Field


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


class DecisionType(str, Enum):
    APPROVE = "APPROVE"
    DENY = "DENY"
    REVIEW = "REVIEW"


class RuleStatus(str, Enum):
    PASSED = "PASSED"
    FAILED = "FAILED"
    INDETERMINATE = "INDETERMINATE"


class ConflictSeverity(str, Enum):
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    CRITICAL = "critical"


class ActualOutcome(str, Enum):
    REPAID = "REPAID"
    DEFAULTED = "DEFAULTED"
    FRAUD = "FRAUD"


class SourceProfile(BaseModel):
    """Tracks provenance reliability for an information source using a Beta prior."""

    source_id: str
    source_name: str
    source_category: str = "external"
    alpha: float = 8.0
    beta: float = 2.0
    total_evaluations: int = 0
    accurate_count: int = 0
    inaccurate_count: int = 0
    last_updated: datetime = Field(default_factory=utc_now)

    @property
    def trust_score(self) -> float:
        total = self.alpha + self.beta
        return round(self.alpha / total, 4) if total > 0 else 0.5


class EvidenceItem(BaseModel):
    """Single piece of evidence ingested for a decision case."""

    evidence_id: str
    source_id: str
    source_name: str | None = None
    field: str
    value: Any
    timestamp: datetime = Field(default_factory=utc_now)
    excerpt: str = ""
    verified: bool = False
    provenance_trust: float = 0.8


class DecisionCaseInput(BaseModel):
    """Input payload representing a case submitted to TrustChain AI."""

    case_id: str
    applicant_name: str = "Applicant"
    applicant_segment: str = "standard"  # Used for fairness & subgroup calibration self-audits
    domain: str = "credit_underwriting"
    evidence: list[EvidenceItem]
    context_notes: str = ""


class ConflictRecord(BaseModel):
    """Represents conflicting evidence reported by multiple sources for the same field."""

    conflict_id: str
    field: str
    evidence_ids: list[str]
    source_ids: list[str]
    values: list[Any]
    severity: ConflictSeverity
    delta_description: str
    resolved_value: Any
    winning_source_id: str
    confidence_penalty: float
    explanation: str


class MissingInfoItem(BaseModel):
    """Represents an expected evidence field that was not supplied."""

    field: str
    importance: str  # critical, high, medium
    reason: str
    uncertainty_penalty: float
    blocks_auto_approval: bool = False


class PolicyConstraintResult(BaseModel):
    """Evaluation result of a single deterministic policy/compliance rule."""

    rule_id: str
    rule_name: str
    expression: str
    status: RuleStatus
    actual_value: Any = None
    threshold: Any = None
    hard_gate: bool = True
    explanation: str


class UncertaintyBreakdown(BaseModel):
    """Transparent decomposition of model + epistemic + data uncertainty."""

    epistemic_uncertainty: float
    evidence_missing_penalty: float
    conflict_penalty: float
    ood_penalty: float = 0.0
    source_reliability_score: float
    calibration_temperature: float
    raw_model_confidence: float
    calibrated_confidence: float
    decision_margin: float


class ConformalInterval(BaseModel):
    """Split-conformal prediction interval and label set with finite-sample coverage guarantee."""

    coverage_level: float = 0.90
    lower_bound: float
    upper_bound: float
    prediction_set: list[str]
    is_ambiguous: bool


class AnomalyAudit(BaseModel):
    """Out-of-distribution and cross-field adversarial consistency audit."""

    ood_score: float
    is_anomalous: bool
    flags: list[str] = Field(default_factory=list)


class RecourseAction(BaseModel):
    """Single actionable change required to move a DENY/REVIEW case toward APPROVE."""

    field: str
    current_value: Any
    target_value: Any
    action_type: str  # verify_evidence, reduce_debt, increase_income, reduce_loan, resolve_conflict
    description: str


class CounterfactualRecourse(BaseModel):
    """Minimal recourse plan showing how an applicant or reviewer can flip DENY/REVIEW to APPROVE."""

    achievable: bool
    current_decision: DecisionType
    projected_decision: DecisionType
    projected_approval_probability: float
    actions: list[RecourseAction] = Field(default_factory=list)
    summary: str


class FairnessDriftReport(BaseModel):
    """System-wide self-audit for subgroup fairness parity and rolling calibration drift."""

    total_decisions: int
    total_with_outcomes: int
    disparate_impact_ratio: float | None = None
    fairness_status: str  # PASS, WARNING, ALERT, INSUFFICIENT_DATA
    segment_metrics: dict[str, dict[str, Any]] = Field(default_factory=dict)
    recent_brier_score: float | None = None
    baseline_brier_score: float | None = None
    drift_status: str  # STABLE, DRIFT_DETECTED, INSUFFICIENT_DATA
    retrain_recommended: bool = False
    recommendations: list[str] = Field(default_factory=list)


class GraphNode(BaseModel):
    id: str
    node_type: str  # source, evidence, conflict, missing, rule, decision
    label: str
    metadata: dict[str, Any] = Field(default_factory=dict)


class GraphEdge(BaseModel):
    source: str
    target: str
    relation: str  # PROVIDED, SUPPORTS, CONTRADICTS, RESOLVED_TO, MISSING_FOR, EVALUATES, LEADS_TO
    weight: float = 1.0
    metadata: dict[str, Any] = Field(default_factory=dict)


class EvidenceGraph(BaseModel):
    nodes: list[GraphNode]
    edges: list[GraphEdge]


class ReasoningStep(BaseModel):
    step_number: int
    stage: str
    summary: str
    details: dict[str, Any] = Field(default_factory=dict)
    impact_on_confidence: float = 0.0


class TrustUpdate(BaseModel):
    source_id: str
    previous_trust: float
    new_trust: float
    reason: str


class ErrorAttribution(BaseModel):
    """Post-decision self-audit explaining outcome alignment and parameter updates."""

    outcome_match: str  # CORRECT, FALSE_POSITIVE, FALSE_NEGATIVE, REVIEW_RESOLVED
    brier_score: float
    calibration_error: float
    primary_cause: str
    attributed_sources: list[str] = Field(default_factory=list)
    missing_info_impact: str = "none"
    conflict_impact: str = "none"
    previous_temperature: float
    new_temperature: float
    trust_updates: list[TrustUpdate] = Field(default_factory=list)
    narrative: str


class PostDecisionOutcome(BaseModel):
    actual_outcome: ActualOutcome
    recorded_at: datetime = Field(default_factory=utc_now)
    notes: str = ""
    ground_truth_values: dict[str, Any] = Field(default_factory=dict)
    error_attribution: ErrorAttribution | None = None


class OutcomeSubmission(BaseModel):
    actual_outcome: ActualOutcome
    notes: str = ""
    ground_truth_values: dict[str, Any] = Field(default_factory=dict)


class AuditTrail(BaseModel):
    """Complete machine-readable self-auditing decision trace."""

    decision_id: str
    case_id: str
    applicant_name: str
    applicant_segment: str = "standard"
    domain: str
    created_at: datetime = Field(default_factory=utc_now)
    decision: DecisionType
    predicted_approval_probability: float
    confidence: float
    risk_score: float
    resolved_features: dict[str, Any]
    evidence_used: list[EvidenceItem]
    conflicts_detected: list[ConflictRecord]
    missing_information: list[MissingInfoItem]
    policy_constraints: list[PolicyConstraintResult]
    uncertainty: UncertaintyBreakdown
    conformal_interval: ConformalInterval | None = None
    anomaly_audit: AnomalyAudit | None = None
    counterfactual_recourse: CounterfactualRecourse | None = None
    reasoning_path: list[ReasoningStep]
    evidence_graph: EvidenceGraph
    executive_summary: str = ""
    llm_audit_narrative: str | None = None
    post_decision_outcome: PostDecisionOutcome | None = None
