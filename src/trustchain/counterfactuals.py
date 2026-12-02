"""Counterfactual Recourse Engine: computes minimal actionable fixes to reach APPROVE."""

from __future__ import annotations

from typing import Any

from trustchain.ml_model import RiskEnsembleModel
from trustchain.models import (
    ConflictRecord,
    CounterfactualRecourse,
    DecisionType,
    MissingInfoItem,
    PolicyConstraintResult,
    RecourseAction,
    RuleStatus,
)
from trustchain.policy_engine import evaluate_policies


def _to_float(val: Any, default: float = 0.0) -> float:
    try:
        return float(val)
    except (TypeError, ValueError):
        return default


def compute_counterfactual_recourse(
    decision: DecisionType,
    approval_prob: float,
    resolved_features: dict[str, Any],
    conflicts: list[ConflictRecord],
    missing_info: list[MissingInfoItem],
    policy_results: list[PolicyConstraintResult],
    model: RiskEnsembleModel,
    avg_trust: float,
) -> CounterfactualRecourse | None:
    """Compute minimal counterfactual changes needed to flip DENY or REVIEW to APPROVE."""
    if decision == DecisionType.APPROVE:
        return None

    actions: list[RecourseAction] = []
    sim = dict(resolved_features)

    # Check immutable compliance blockers first
    failed_ids = {r.rule_id for r in policy_results if r.status == RuleStatus.FAILED}
    if "POL-002" in failed_ids:
        return CounterfactualRecourse(
            achievable=False,
            current_decision=decision,
            projected_decision=DecisionType.DENY,
            projected_approval_probability=approval_prob,
            actions=[],
            summary="No automated recourse available: active sanctions/fraud watchlist hit (POL-002) is non-overridable.",
        )
    if "POL-008" in failed_ids:
        return CounterfactualRecourse(
            achievable=False,
            current_decision=decision,
            projected_decision=DecisionType.DENY,
            projected_approval_probability=approval_prob,
            actions=[],
            summary="No automated recourse available: multiple prior defaults (POL-008) cannot be remediated automatically.",
        )

    # 1. Resolve missing blocking evidence
    for miss in missing_info:
        if miss.blocks_auto_approval:
            default_target = True if miss.field == "identity_verified" else (
                False if miss.field == "watchlist_hit" else "Verified Value Required"
            )
            if miss.field == "credit_score":
                sim["credit_score"] = 660.0
                default_target = ">= 660"
            elif miss.field == "annual_income":
                sim["annual_income"] = 75000.0
                default_target = "Verified Income"
            elif miss.field == "monthly_debt":
                sim["monthly_debt"] = 1500.0
                default_target = "Verified Debt"
            elif miss.field == "requested_amount":
                sim["requested_amount"] = 20000.0
                default_target = "Specified Amount"
            elif miss.field == "identity_verified":
                sim["identity_verified"] = True
            elif miss.field == "watchlist_hit":
                sim["watchlist_hit"] = False

            actions.append(
                RecourseAction(
                    field=miss.field,
                    current_value=None,
                    target_value=default_target,
                    action_type="verify_evidence",
                    description=f"Supply verified '{miss.field}' ({miss.reason})",
                )
            )

    # 2. Resolve severe evidence conflicts
    sim_conflict_penalty = sum(c.confidence_penalty for c in conflicts)
    if sim_conflict_penalty >= 0.18 or "POL-011" in failed_ids:
        for c in conflicts:
            actions.append(
                RecourseAction(
                    field=c.field,
                    current_value=c.values,
                    target_value=c.resolved_value,
                    action_type="resolve_conflict",
                    description=f"Confirm '{c.field}' via authoritative record to clear {c.severity.value} conflict.",
                )
            )
        sim_conflict_penalty = 0.0

    # 3. Satisfy hard financial policy thresholds
    income = max(_to_float(sim.get("annual_income"), 60000.0), 1.0)
    if "POL-010" in failed_ids:
        sim["annual_income"] = 26000.0
        income = 26000.0
        actions.append(
            RecourseAction(
                field="annual_income",
                current_value=resolved_features.get("annual_income"),
                target_value=26000,
                action_type="increase_income",
                description="Document verified annual income of at least $24,000–$26,000 (e.g., co-signer or secondary income).",
            )
        )

    if "POL-009" in failed_ids:
        sim["requested_amount"] = 140000.0
        actions.append(
            RecourseAction(
                field="requested_amount",
                current_value=resolved_features.get("requested_amount"),
                target_value=140000,
                action_type="reduce_loan",
                description="Reduce requested unsecured loan below $150,000 cap (POL-009).",
            )
        )

    if "POL-003" in failed_ids:
        cur_score = _to_float(sim.get("credit_score"), 550.0)
        sim["credit_score"] = 600.0
        actions.append(
            RecourseAction(
                field="credit_score",
                current_value=cur_score,
                target_value=600,
                action_type="improve_credit",
                description="Improve credit score to >= 580 (recommended 600+) before reapplying.",
            )
        )

    # Recompute DTI / LTI
    monthly_debt = _to_float(sim.get("monthly_debt"), 1500.0)
    dti = (monthly_debt * 12.0) / income
    if "POL-004" in failed_ids or dti > 0.45:
        target_monthly = round((0.40 * income) / 12.0, 0)
        sim["monthly_debt"] = target_monthly
        sim["debt_to_income"] = round((target_monthly * 12.0) / income, 4)
        actions.append(
            RecourseAction(
                field="monthly_debt",
                current_value=resolved_features.get("monthly_debt"),
                target_value=target_monthly,
                action_type="reduce_debt",
                description=f"Reduce monthly debt obligations from ${monthly_debt:,.0f} to <= ${target_monthly:,.0f} (DTI <= 40%).",
            )
        )
    else:
        sim["debt_to_income"] = round(dti, 4)

    req_amt = _to_float(sim.get("requested_amount"), 25000.0)
    sim["loan_to_income"] = round(req_amt / income, 4)

    # 4. If ML model probability is still below approval threshold (0.58), search minimal loan reduction
    proj_prob, _, _, _, proj_anom = model.score_case(sim, sim_conflict_penalty, max(avg_trust, 0.80))
    if proj_prob < 0.58 and req_amt > 5000:
        for frac in [0.85, 0.70, 0.55, 0.40]:
            candidate_amt = round(max(5000.0, req_amt * frac), -2)
            sim["requested_amount"] = candidate_amt
            sim["loan_to_income"] = round(candidate_amt / income, 4)
            proj_prob, _, _, _, proj_anom = model.score_case(sim, sim_conflict_penalty, max(avg_trust, 0.80))
            if proj_prob >= 0.58:
                actions.append(
                    RecourseAction(
                        field="requested_amount",
                        current_value=req_amt,
                        target_value=candidate_amt,
                        action_type="reduce_loan",
                        description=f"Lower requested loan from ${req_amt:,.0f} to ${candidate_amt:,.0f} to boost repayment probability to {proj_prob:.1%}.",
                    )
                )
                break

    proj_policies = evaluate_policies(sim, conflict_penalty=sim_conflict_penalty, ood_score=proj_anom.ood_score)
    proj_hard_fail = any(r.hard_gate and r.status == RuleStatus.FAILED for r in proj_policies)
    achievable = (not proj_hard_fail) and (proj_prob >= 0.58)
    projected_decision = DecisionType.APPROVE if achievable else DecisionType.REVIEW

    summary = (
        f"Applying {len(actions)} minimal action(s) projects {projected_decision.value} "
        f"(repayment probability {approval_prob:.1%} -> {proj_prob:.1%})."
        if actions
        else f"Manual underwriter review needed; projected probability {proj_prob:.1%}."
    )

    return CounterfactualRecourse(
        achievable=achievable,
        current_decision=decision,
        projected_decision=projected_decision,
        projected_approval_probability=round(proj_prob, 4),
        actions=actions,
        summary=summary,
    )
