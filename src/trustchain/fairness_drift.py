"""System-level self-audit for subgroup fairness parity (4/5ths rule) and rolling calibration drift."""

from __future__ import annotations

from collections import defaultdict
from typing import Any

from trustchain.models import ActualOutcome, AuditTrail, DecisionType, FairnessDriftReport


def compute_fairness_and_drift_report(decisions: list[AuditTrail]) -> FairnessDriftReport:
    """Audit subgroup approval parity and rolling Brier-score drift across stored decisions."""
    if not decisions:
        return FairnessDriftReport(
            total_decisions=0,
            total_with_outcomes=0,
            fairness_status="INSUFFICIENT_DATA",
            drift_status="INSUFFICIENT_DATA",
            recommendations=["Evaluate cases and record outcomes to enable fairness and drift monitoring."],
        )

    # Chronological order (oldest -> newest)
    ordered = sorted(decisions, key=lambda d: d.created_at)
    seg_groups: dict[str, list[AuditTrail]] = defaultdict(list)
    for d in ordered:
        seg_groups[d.applicant_segment or "standard"].append(d)

    segment_metrics: dict[str, dict[str, Any]] = {}
    comparable_approval_rates: list[float] = []

    for seg, items in seg_groups.items():
        n = len(items)
        approvals = sum(1 for i in items if i.decision == DecisionType.APPROVE)
        reviews = sum(1 for i in items if i.decision == DecisionType.REVIEW)
        denies = sum(1 for i in items if i.decision == DecisionType.DENY)
        approval_rate = round(approvals / n, 4)

        audited = [i for i in items if i.post_decision_outcome is not None]
        correct = sum(
            1
            for i in audited
            if i.post_decision_outcome
            and (
                (i.decision == DecisionType.APPROVE and i.post_decision_outcome.actual_outcome == ActualOutcome.REPAID)
                or (
                    i.decision == DecisionType.DENY
                    and i.post_decision_outcome.actual_outcome in {ActualOutcome.DEFAULTED, ActualOutcome.FRAUD}
                )
            )
        )
        non_rev = [i for i in audited if i.decision != DecisionType.REVIEW]
        segment_metrics[seg] = {
            "count": n,
            "approval_rate": approval_rate,
            "review_rate": round(reviews / n, 4),
            "deny_rate": round(denies / n, 4),
            "avg_confidence": round(sum(i.confidence for i in items) / n, 4),
            "audited_accuracy": round(correct / len(non_rev), 4) if non_rev else None,
        }
        if n >= 2:
            comparable_approval_rates.append(approval_rate)

    # Disparate Impact Ratio (min approval rate / max approval rate across segments with >= 2 cases)
    di_ratio: float | None = None
    fairness_status = "INSUFFICIENT_DATA"
    recommendations: list[str] = []

    if len(comparable_approval_rates) >= 2:
        max_r = max(comparable_approval_rates)
        min_r = min(comparable_approval_rates)
        di_ratio = round(min_r / max_r, 4) if max_r > 0 else 1.0
        if di_ratio >= 0.80:
            fairness_status = "PASS"
        elif di_ratio >= 0.65:
            fairness_status = "WARNING"
            recommendations.append(
                f"Disparate Impact Ratio ({di_ratio:.2f}) is below 0.80 guideline; inspect subgroup policy thresholds."
            )
        else:
            fairness_status = "ALERT"
            recommendations.append(
                f"Severe subgroup disparity detected (DI={di_ratio:.2f} < 0.65); audit policy & feature weights."
            )
    else:
        recommendations.append("Need >= 2 cases in at least 2 applicant segments for Disparate Impact parity checks.")

    # Rolling Brier-score drift analysis
    audited_all = [
        d
        for d in ordered
        if d.post_decision_outcome is not None and d.post_decision_outcome.error_attribution is not None
    ]
    baseline_brier: float | None = None
    recent_brier: float | None = None
    drift_status = "INSUFFICIENT_DATA"
    retrain_recommended = False

    if len(audited_all) >= 4:
        mid = len(audited_all) // 2
        early_scores = [d.post_decision_outcome.error_attribution.brier_score for d in audited_all[:mid]]
        late_scores = [d.post_decision_outcome.error_attribution.brier_score for d in audited_all[mid:]]
        baseline_brier = round(sum(early_scores) / len(early_scores), 4)
        recent_brier = round(sum(late_scores) / len(late_scores), 4)

        if (recent_brier - baseline_brier) > 0.06 or recent_brier > 0.22:
            drift_status = "DRIFT_DETECTED"
            retrain_recommended = True
            recommendations.append(
                f"Calibration drift detected (Brier {baseline_brier:.3f} -> {recent_brier:.3f}); online model update/retrain recommended."
            )
        else:
            drift_status = "STABLE"
    elif audited_all:
        scores = [d.post_decision_outcome.error_attribution.brier_score for d in audited_all]
        recent_brier = round(sum(scores) / len(scores), 4)
        baseline_brier = recent_brier
        drift_status = "STABLE"

    if not recommendations:
        recommendations.append("Fairness parity and calibration stability are within healthy thresholds.")

    return FairnessDriftReport(
        total_decisions=len(ordered),
        total_with_outcomes=len(audited_all),
        disparate_impact_ratio=di_ratio,
        fairness_status=fairness_status,
        segment_metrics=segment_metrics,
        recent_brier_score=recent_brier,
        baseline_brier_score=baseline_brier,
        drift_status=drift_status,
        retrain_recommended=retrain_recommended,
        recommendations=recommendations,
    )
