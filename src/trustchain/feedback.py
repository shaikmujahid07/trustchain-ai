"""Post-decision outcome comparison, error attribution, and confidence calibration."""

from __future__ import annotations

from typing import Any

from trustchain.models import (
    ActualOutcome,
    AuditTrail,
    DecisionType,
    ErrorAttribution,
    OutcomeSubmission,
    PostDecisionOutcome,
    TrustUpdate,
)
from trustchain.provenance import ProvenanceRegistry


def _values_match(reported: Any, truth: Any) -> bool:
    if isinstance(truth, bool) or isinstance(reported, bool):
        return str(reported).strip().lower() == str(truth).strip().lower()
    try:
        r_num = float(reported)
        t_num = float(truth)
        denom = max(abs(t_num), 1.0)
        return abs(r_num - t_num) / denom <= 0.05
    except (TypeError, ValueError):
        return str(reported).strip().lower() == str(truth).strip().lower()


def process_outcome_feedback(
    audit: AuditTrail,
    submission: OutcomeSubmission,
    registry: ProvenanceRegistry,
    current_temperature: float,
) -> tuple[PostDecisionOutcome, float]:
    """Compare predicted outcome against ground truth, attribute errors, and calibrate future trust/confidence."""
    actual_is_good = submission.actual_outcome == ActualOutcome.REPAID
    actual_y = 1.0 if actual_is_good else 0.0

    brier_score = round((audit.predicted_approval_probability - actual_y) ** 2, 4)

    if audit.decision == DecisionType.APPROVE:
        outcome_match = "CORRECT" if actual_is_good else "FALSE_POSITIVE"
    elif audit.decision == DecisionType.DENY:
        outcome_match = "CORRECT" if not actual_is_good else "FALSE_NEGATIVE"
    else:
        outcome_match = "REVIEW_RESOLVED"

    # Evaluate prediction correctness for calibration error
    prob_correct = (audit.predicted_approval_probability >= 0.5) == actual_is_good
    calibration_error = round(abs(audit.confidence - (1.0 if prob_correct else 0.0)), 4)

    trust_updates: list[TrustUpdate] = []
    attributed_sources: list[str] = []

    # 1. Ground-truth field comparison per evidence item (most precise attribution)
    if submission.ground_truth_values:
        seen_source_accuracy: dict[str, list[bool]] = {}
        for item in audit.evidence_used:
            if item.field in submission.ground_truth_values:
                truth_val = submission.ground_truth_values[item.field]
                is_accurate = _values_match(item.value, truth_val)
                seen_source_accuracy.setdefault(item.source_id, []).append(is_accurate)

        for source_id, checks in seen_source_accuracy.items():
            all_ok = all(checks)
            weight = 2.0 if (not all_ok and outcome_match == "FALSE_POSITIVE") else 1.4
            reason = (
                "Matched verified ground-truth values in post-decision audit."
                if all_ok
                else "Diverged from verified ground-truth values in post-decision audit."
            )
            update = registry.update_trust(source_id, accurate=all_ok, weight=weight, reason=reason)
            trust_updates.append(update)
            if not all_ok:
                attributed_sources.append(source_id)
    else:
        # 2. Outcome-based attribution when field-level ground truth is unavailable
        if outcome_match == "FALSE_POSITIVE":
            # Penalize unverified sources and losing sources in conflicts; reward sources that warned
            conflict_winners = {c.winning_source_id for c in audit.conflicts_detected}
            for item in audit.evidence_used:
                if item.source_id in attributed_sources:
                    continue
                if not item.verified and item.source_id not in conflict_winners:
                    update = registry.update_trust(
                        item.source_id,
                        accurate=False,
                        weight=1.6,
                        reason="Unverified source contributed to a False Positive approval.",
                    )
                    trust_updates.append(update)
                    attributed_sources.append(item.source_id)
        elif outcome_match == "CORRECT":
            seen: set[str] = set()
            for item in audit.evidence_used:
                if item.source_id not in seen:
                    seen.add(item.source_id)
                    trust_updates.append(
                        registry.update_trust(
                            item.source_id,
                            accurate=True,
                            weight=0.6,
                            reason="Decision outcome matched prediction; minor positive reinforcement.",
                        )
                    )

    # Determine primary error attribution cause
    missing_impact = "none"
    if audit.missing_information:
        missing_names = ", ".join(m.field for m in audit.missing_information)
        missing_impact = f"Missing fields ({missing_names}) reduced visibility prior to outcome."

    conflict_impact = "none"
    if audit.conflicts_detected:
        conflict_fields = ", ".join(c.field for c in audit.conflicts_detected)
        conflict_impact = f"Conflicting evidence on ({conflict_fields}) signaled data unreliability."

    if outcome_match == "CORRECT":
        primary_cause = "Prediction and policy gates aligned with actual outcome."
    elif attributed_sources:
        primary_cause = f"Inaccurate or misleading evidence from: {', '.join(attributed_sources)}."
    elif audit.missing_information:
        primary_cause = "Decision made with missing critical/high-importance information."
    elif audit.conflicts_detected:
        primary_cause = "Unresolved or severe inter-source conflict masked true risk."
    else:
        primary_cause = "Model miscalibration near decision boundary."

    # Update confidence calibration temperature T
    new_temp = current_temperature
    if not prob_correct:
        # Overconfident mistake -> raise temperature to soften future confidence
        delta = 0.08 + 0.18 * audit.confidence
        new_temp = min(2.5, round(current_temperature + delta, 4))
    elif outcome_match == "CORRECT" and brier_score < 0.12:
        # Well-calibrated correct outcome -> gently relax toward 1.0
        new_temp = round(current_temperature + 0.15 * (1.0 - current_temperature), 4)

    narrative = (
        f"Outcome '{submission.actual_outcome.value}' recorded ({outcome_match}). "
        f"Brier score={brier_score:.4f}, calibration error={calibration_error:.4f}. "
        f"Primary attribution: {primary_cause} "
        f"Calibration temperature adjusted {current_temperature:.3f} -> {new_temp:.3f}."
    )

    attribution = ErrorAttribution(
        outcome_match=outcome_match,
        brier_score=brier_score,
        calibration_error=calibration_error,
        primary_cause=primary_cause,
        attributed_sources=attributed_sources,
        missing_info_impact=missing_impact,
        conflict_impact=conflict_impact,
        previous_temperature=round(current_temperature, 4),
        new_temperature=new_temp,
        trust_updates=trust_updates,
        narrative=narrative,
    )

    outcome_record = PostDecisionOutcome(
        actual_outcome=submission.actual_outcome,
        notes=submission.notes,
        ground_truth_values=submission.ground_truth_values,
        error_attribution=attribution,
    )
    return outcome_record, new_temp
