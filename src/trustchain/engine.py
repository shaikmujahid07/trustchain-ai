"""Core TrustChain AI decision, audit trail, counterfactual recourse, and self-calibration engine."""

from __future__ import annotations

import math
import uuid
from pathlib import Path

from trustchain.counterfactuals import compute_counterfactual_recourse
from trustchain.evidence_analyzer import analyze_evidence
from trustchain.fairness_drift import compute_fairness_and_drift_report
from trustchain.feedback import process_outcome_feedback
from trustchain.graph_builder import build_evidence_graph
from trustchain.llm_explainer import generate_optional_llm_narrative
from trustchain.ml_model import RiskEnsembleModel
from trustchain.models import (
    ActualOutcome,
    AuditTrail,
    DecisionCaseInput,
    DecisionType,
    FairnessDriftReport,
    OutcomeSubmission,
    ReasoningStep,
    RuleStatus,
    UncertaintyBreakdown,
)
from trustchain.policy_engine import evaluate_policies
from trustchain.provenance import ProvenanceRegistry
from trustchain.store import TrustChainStore


def _temperature_scale_confidence(raw_conf: float, temperature: float) -> float:
    """Apply Platt/temperature scaling to map raw confidence into calibrated probability."""
    clipped = min(max(raw_conf, 0.01), 0.99)
    logit = math.log(clipped / (1.0 - clipped))
    scaled_logit = logit / max(temperature, 0.25)
    scaled = 1.0 / (1.0 + math.exp(-scaled_logit))
    return round(min(max(scaled, 0.01), 0.99), 4)


class TrustChainEngine:
    """Self-auditing AI decision engine with conformal intervals, OOD guard, counterfactuals, and feedback."""

    def __init__(self, db_path: str | Path = "trustchain.db") -> None:
        self.store = TrustChainStore(db_path=db_path)
        self.registry = ProvenanceRegistry(self.store.load_source_profiles())
        self.calibration_temperature: float = self.store.get_float_state("calibration_temperature", 1.0)
        cache_dir = None if str(db_path) == ":memory:" else Path(db_path).resolve().parent / ".model_cache"
        self.model = RiskEnsembleModel(cache_dir=cache_dir)
        self.store.save_source_profiles(self.registry.list_profiles())

    def evaluate_case(
        self,
        case: DecisionCaseInput,
        llm_api_key: str | None = None,
        llm_provider: str | None = None,
    ) -> AuditTrail:
        """Execute full auditable decision pipeline and persist the resulting trace."""
        decision_id = f"dec_{uuid.uuid4().hex[:10]}"
        reasoning_path: list[ReasoningStep] = []

        # Step 1: Evidence ingestion, provenance enrichment, conflict & gap detection
        enriched_evidence, conflicts, missing_info, resolved_features = analyze_evidence(
            case.evidence, self.registry
        )
        avg_trust = (
            sum(e.provenance_trust for e in enriched_evidence) / len(enriched_evidence)
            if enriched_evidence
            else 0.5
        )
        total_conflict_penalty = min(sum(c.confidence_penalty for c in conflicts), 0.45)
        total_missing_penalty = min(sum(m.uncertainty_penalty for m in missing_info), 0.45)

        reasoning_path.append(
            ReasoningStep(
                step_number=1,
                stage="Evidence & Provenance Ingestion",
                summary=(
                    f"Ingested {len(enriched_evidence)} evidence items from "
                    f"{len({e.source_id for e in enriched_evidence})} sources (avg trust={avg_trust:.2f})."
                ),
                details={
                    "sources": list({e.source_id for e in enriched_evidence}),
                    "resolved_features": resolved_features,
                },
                impact_on_confidence=0.0,
            )
        )

        # Step 2: Conflict & Missing Information Audit
        reasoning_path.append(
            ReasoningStep(
                step_number=2,
                stage="Conflict & Completeness Audit",
                summary=(
                    f"Detected {len(conflicts)} conflict(s) (penalty -{total_conflict_penalty:.2f}) and "
                    f"{len(missing_info)} missing field(s) (penalty -{total_missing_penalty:.2f})."
                ),
                details={
                    "conflicts": [c.field for c in conflicts],
                    "missing": [m.field for m in missing_info],
                },
                impact_on_confidence=-round(total_conflict_penalty + total_missing_penalty, 4),
            )
        )

        # Step 3: Risk Ensemble, Conformal Prediction & OOD Anomaly Audit
        approval_prob, epistemic_unc, feature_contribs, conformal, anomaly_audit = self.model.score_case(
            resolved_features=resolved_features,
            conflict_penalty=total_conflict_penalty,
            avg_source_trust=avg_trust,
        )
        ood_penalty = 0.14 if anomaly_audit.is_anomalous else 0.0

        # Step 4: 12-Rule Policy Constraint Verification (uses OOD & conflict compound gates)
        policy_results = evaluate_policies(
            resolved_features,
            conflict_penalty=total_conflict_penalty,
            ood_score=anomaly_audit.ood_score,
        )
        hard_failures = [r for r in policy_results if r.hard_gate and r.status == RuleStatus.FAILED]
        soft_failures = [r for r in policy_results if not r.hard_gate and r.status == RuleStatus.FAILED]
        indeterminate_rules = [r for r in policy_results if r.status == RuleStatus.INDETERMINATE]

        reasoning_path.append(
            ReasoningStep(
                step_number=3,
                stage="Policy Constraint Check (12 Rules)",
                summary=(
                    f"Evaluated {len(policy_results)} rules: "
                    f"{len(hard_failures)} hard failure(s), {len(soft_failures)} soft warning(s), "
                    f"{len(indeterminate_rules)} indeterminate."
                ),
                details={
                    "hard_failures": [r.rule_id for r in hard_failures],
                    "soft_failures": [r.rule_id for r in soft_failures],
                },
                impact_on_confidence=-round(0.04 * len(soft_failures), 4),
            )
        )

        decision_margin = round(abs(approval_prob - 0.5) * 2.0, 4)
        base_model_conf = 0.50 + 0.45 * decision_margin - 0.25 * epistemic_unc
        trust_adjustment = (avg_trust - 0.75) * 0.20
        soft_rule_penalty = 0.04 * len(soft_failures)
        raw_confidence = min(
            max(
                base_model_conf
                + trust_adjustment
                - total_conflict_penalty
                - total_missing_penalty
                - soft_rule_penalty
                - ood_penalty,
                0.05,
            ),
            0.98,
        )
        if hard_failures and total_conflict_penalty < 0.25 and not anomaly_audit.is_anomalous:
            raw_confidence = max(raw_confidence, 0.88 - total_missing_penalty * 0.3)

        calibrated_confidence = _temperature_scale_confidence(raw_confidence, self.calibration_temperature)

        reasoning_path.append(
            ReasoningStep(
                step_number=4,
                stage="Ensemble, Conformal Interval & OOD Audit",
                summary=(
                    f"P(repay)={approval_prob:.2%} | 90% Conformal=[{conformal.lower_bound:.2%}, {conformal.upper_bound:.2%}] "
                    f"(set={conformal.prediction_set}) | OOD={anomaly_audit.ood_score:.2f} | "
                    f"Calibrated conf={calibrated_confidence:.2%} (T={self.calibration_temperature:.2f})."
                ),
                details={
                    "feature_contributions": feature_contribs,
                    "ood_flags": anomaly_audit.flags,
                },
                impact_on_confidence=round(calibrated_confidence - raw_confidence - ood_penalty, 4),
            )
        )

        # Step 5: Final Decision Gate
        blocking_missing = [m for m in missing_info if m.blocks_auto_approval]
        if hard_failures:
            decision = DecisionType.DENY
            gate_reason = f"Blocked by hard policy violation(s): {', '.join(r.rule_id for r in hard_failures)}."
        elif blocking_missing:
            decision = DecisionType.REVIEW
            gate_reason = f"Escalated to REVIEW due to missing blocking fields: {', '.join(m.field for m in blocking_missing)}."
        elif anomaly_audit.is_anomalous:
            decision = DecisionType.REVIEW
            gate_reason = f"Escalated to REVIEW due to Out-of-Distribution / anomaly flags (OOD={anomaly_audit.ood_score:.2f})."
        elif total_conflict_penalty >= 0.18:
            decision = DecisionType.REVIEW
            gate_reason = "Escalated to REVIEW due to high-severity conflicting evidence."
        elif calibrated_confidence < 0.58 or (0.42 <= approval_prob <= 0.58) or (conformal.is_ambiguous and calibrated_confidence < 0.65):
            decision = DecisionType.REVIEW
            gate_reason = "Escalated to REVIEW due to low confidence, borderline risk, or ambiguous conformal set."
        elif approval_prob >= 0.58:
            decision = DecisionType.APPROVE
            gate_reason = "All hard policies passed with high calibrated repayment confidence."
        else:
            decision = DecisionType.DENY
            gate_reason = "Predicted default risk exceeds acceptable underwriting threshold."

        reasoning_path.append(
            ReasoningStep(
                step_number=5,
                stage="Final Decision Gate",
                summary=f"Decision={decision.value} | {gate_reason}",
                details={"decision": decision.value, "calibrated_confidence": calibrated_confidence},
                impact_on_confidence=0.0,
            )
        )

        # Step 6: Counterfactual Recourse ("Minimum Fix to Approve")
        recourse = compute_counterfactual_recourse(
            decision=decision,
            approval_prob=approval_prob,
            resolved_features=resolved_features,
            conflicts=conflicts,
            missing_info=missing_info,
            policy_results=policy_results,
            model=self.model,
            avg_trust=avg_trust,
        )
        if recourse is not None:
            reasoning_path.append(
                ReasoningStep(
                    step_number=6,
                    stage="Counterfactual Recourse Synthesis",
                    summary=recourse.summary,
                    details={"achievable": recourse.achievable, "num_actions": len(recourse.actions)},
                    impact_on_confidence=0.0,
                )
            )

        uncertainty = UncertaintyBreakdown(
            epistemic_uncertainty=epistemic_unc,
            evidence_missing_penalty=round(total_missing_penalty, 4),
            conflict_penalty=round(total_conflict_penalty, 4),
            ood_penalty=round(ood_penalty, 4),
            source_reliability_score=round(avg_trust, 4),
            calibration_temperature=round(self.calibration_temperature, 4),
            raw_model_confidence=round(raw_confidence, 4),
            calibrated_confidence=calibrated_confidence,
            decision_margin=decision_margin,
        )

        evidence_graph = build_evidence_graph(
            decision_id=decision_id,
            decision=decision,
            confidence=calibrated_confidence,
            evidence=enriched_evidence,
            conflicts=conflicts,
            missing_info=missing_info,
            policy_results=policy_results,
            approval_prob=approval_prob,
        )

        summary = (
            f"Decision {decision.value} for {case.applicant_name} (Case {case.case_id}) with "
            f"{calibrated_confidence:.1%} calibrated confidence and {approval_prob:.1%} repayment probability "
            f"(90% Conformal [{conformal.lower_bound:.1%}, {conformal.upper_bound:.1%}]). {gate_reason}"
        )

        audit = AuditTrail(
            decision_id=decision_id,
            case_id=case.case_id,
            applicant_name=case.applicant_name,
            applicant_segment=case.applicant_segment,
            domain=case.domain,
            decision=decision,
            predicted_approval_probability=approval_prob,
            confidence=calibrated_confidence,
            risk_score=round(1.0 - approval_prob, 4),
            resolved_features=resolved_features,
            evidence_used=enriched_evidence,
            conflicts_detected=conflicts,
            missing_information=missing_info,
            policy_constraints=policy_results,
            uncertainty=uncertainty,
            conformal_interval=conformal,
            anomaly_audit=anomaly_audit,
            counterfactual_recourse=recourse,
            reasoning_path=reasoning_path,
            evidence_graph=evidence_graph,
            executive_summary=summary,
        )

        audit.llm_audit_narrative = generate_optional_llm_narrative(
            audit, api_key=llm_api_key, provider=llm_provider
        )
        self.store.save_decision(audit)
        return audit

    def record_outcome(self, decision_id: str, submission: OutcomeSubmission) -> AuditTrail:
        """Compare predicted vs actual outcome, attribute error, update online model + trust + calibration."""
        audit = self.store.get_decision(decision_id)
        if audit is None:
            raise KeyError(f"Decision '{decision_id}' not found.")

        outcome_record, new_temp = process_outcome_feedback(
            audit=audit,
            submission=submission,
            registry=self.registry,
            current_temperature=self.calibration_temperature,
        )
        self.calibration_temperature = new_temp

        # Online SGD model weight update from verified outcome
        actual_y = 1 if submission.actual_outcome == ActualOutcome.REPAID else 0
        self.model.online_update(
            resolved_features=audit.resolved_features,
            conflict_penalty=audit.uncertainty.conflict_penalty,
            avg_source_trust=audit.uncertainty.source_reliability_score,
            actual_y=actual_y,
        )

        audit.post_decision_outcome = outcome_record
        audit.reasoning_path.append(
            ReasoningStep(
                step_number=len(audit.reasoning_path) + 1,
                stage="Post-Decision Outcome, Attribution & Online Retrain",
                summary=(
                    outcome_record.error_attribution.narrative
                    if outcome_record.error_attribution
                    else "Outcome recorded."
                ),
                details={
                    "actual_outcome": submission.actual_outcome.value,
                    "new_temperature": new_temp,
                    "online_updates_count": self.model.online_updates_count,
                },
                impact_on_confidence=0.0,
            )
        )

        self.store.set_float_state("calibration_temperature", new_temp)
        self.store.save_source_profiles(self.registry.list_profiles())
        self.store.save_decision(audit)
        return audit

    def get_fairness_drift_report(self) -> FairnessDriftReport:
        decisions = self.store.list_decisions(limit=500)
        return compute_fairness_and_drift_report(decisions)

    def get_metrics(self) -> dict:
        """Compute global system self-audit, calibration, and fairness summary metrics."""
        decisions = self.store.list_decisions(limit=500)
        audited = [d for d in decisions if d.post_decision_outcome is not None]

        brier_scores = [
            d.post_decision_outcome.error_attribution.brier_score
            for d in audited
            if d.post_decision_outcome and d.post_decision_outcome.error_attribution
        ]
        cal_errors = [
            d.post_decision_outcome.error_attribution.calibration_error
            for d in audited
            if d.post_decision_outcome and d.post_decision_outcome.error_attribution
        ]
        correct_decisions = sum(
            1
            for d in audited
            if d.post_decision_outcome
            and (
                (d.decision == DecisionType.APPROVE and d.post_decision_outcome.actual_outcome == ActualOutcome.REPAID)
                or (
                    d.decision == DecisionType.DENY
                    and d.post_decision_outcome.actual_outcome in {ActualOutcome.DEFAULTED, ActualOutcome.FRAUD}
                )
            )
        )
        non_review_audited = [d for d in audited if d.decision != DecisionType.REVIEW]
        fairness_report = compute_fairness_and_drift_report(decisions)

        return {
            "total_decisions": len(decisions),
            "outcomes_recorded": len(audited),
            "non_review_accuracy": round(correct_decisions / len(non_review_audited), 4)
            if non_review_audited
            else None,
            "avg_brier_score": round(sum(brier_scores) / len(brier_scores), 4) if brier_scores else None,
            "avg_calibration_error": round(sum(cal_errors) / len(cal_errors), 4) if cal_errors else None,
            "calibration_temperature": round(self.calibration_temperature, 4),
            "model_training_accuracy": round(self.model.training_accuracy, 4),
            "online_updates_count": self.model.online_updates_count,
            "fairness_status": fairness_report.fairness_status,
            "drift_status": fairness_report.drift_status,
            "source_profiles": [p.model_dump() for p in self.registry.list_profiles()],
        }
