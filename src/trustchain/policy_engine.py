"""Deterministic policy, exposure, consistency, and anomaly constraint evaluator (12 rules)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable

from trustchain.models import PolicyConstraintResult, RuleStatus


@dataclass(frozen=True)
class PolicyRuleSpec:
    rule_id: str
    rule_name: str
    field: str
    expression: str
    threshold: Any
    hard_gate: bool
    evaluator: Callable[[Any], bool]
    pass_msg: str
    fail_msg: str


def _as_bool(val: Any) -> bool | None:
    if isinstance(val, bool):
        return val
    if isinstance(val, str):
        low = val.strip().lower()
        if low in {"true", "yes", "1"}:
            return True
        if low in {"false", "no", "0"}:
            return False
    return None


def _as_float(val: Any) -> float | None:
    if isinstance(val, bool):
        return None
    try:
        return float(val)
    except (TypeError, ValueError):
        return None


POLICY_RULES: list[PolicyRuleSpec] = [
    PolicyRuleSpec(
        rule_id="POL-001",
        rule_name="KYC Identity Verification",
        field="identity_verified",
        expression="identity_verified == True",
        threshold=True,
        hard_gate=True,
        evaluator=lambda v: _as_bool(v) is True,
        pass_msg="Applicant identity verified by KYC.",
        fail_msg="Applicant identity failed verification.",
    ),
    PolicyRuleSpec(
        rule_id="POL-002",
        rule_name="Sanctions & Fraud Watchlist",
        field="watchlist_hit",
        expression="watchlist_hit == False",
        threshold=False,
        hard_gate=True,
        evaluator=lambda v: _as_bool(v) is False,
        pass_msg="No sanctions or fraud watchlist matches.",
        fail_msg="Active fraud or sanctions watchlist hit detected.",
    ),
    PolicyRuleSpec(
        rule_id="POL-003",
        rule_name="Minimum Credit Score",
        field="credit_score",
        expression="credit_score >= 580",
        threshold=580,
        hard_gate=True,
        evaluator=lambda v: (_as_float(v) or -1) >= 580,
        pass_msg="Credit score meets minimum underwriting threshold.",
        fail_msg="Credit score is below minimum underwriting floor (580).",
    ),
    PolicyRuleSpec(
        rule_id="POL-004",
        rule_name="Debt-to-Income Ceiling",
        field="debt_to_income",
        expression="debt_to_income <= 0.45",
        threshold=0.45,
        hard_gate=True,
        evaluator=lambda v: (_as_float(v) if _as_float(v) is not None else 999.0) <= 0.45,
        pass_msg="Debt-to-Income ratio is within sustainable policy limit.",
        fail_msg="Debt-to-Income ratio exceeds 45% hard policy ceiling.",
    ),
    PolicyRuleSpec(
        rule_id="POL-005",
        rule_name="Loan-to-Income Exposure",
        field="loan_to_income",
        expression="loan_to_income <= 0.80",
        threshold=0.80,
        hard_gate=False,
        evaluator=lambda v: (_as_float(v) if _as_float(v) is not None else 999.0) <= 0.80,
        pass_msg="Requested exposure is proportional to annual income.",
        fail_msg="Requested loan exceeds 80% of annual income (elevated exposure).",
    ),
    PolicyRuleSpec(
        rule_id="POL-006",
        rule_name="Employment Tenure Stability",
        field="employment_years",
        expression="employment_years >= 1.0",
        threshold=1.0,
        hard_gate=False,
        evaluator=lambda v: (_as_float(v) if _as_float(v) is not None else -1.0) >= 1.0,
        pass_msg="Employment tenure meets stability guideline (>= 1 year).",
        fail_msg="Short employment tenure (< 1 year) increases income volatility.",
    ),
    PolicyRuleSpec(
        rule_id="POL-007",
        rule_name="Minimum Liquidity Buffer",
        field="liquidity_months",
        expression="liquidity_months >= 1.5",
        threshold=1.5,
        hard_gate=False,
        evaluator=lambda v: (_as_float(v) if _as_float(v) is not None else -1.0) >= 1.5,
        pass_msg="Cash reserve covers >= 1.5 months of debt obligations.",
        fail_msg="Thin liquidity buffer (< 1.5 months reserve).",
    ),
    PolicyRuleSpec(
        rule_id="POL-008",
        rule_name="Prior Defaults Limit",
        field="prior_defaults",
        expression="prior_defaults <= 1",
        threshold=1,
        hard_gate=True,
        evaluator=lambda v: (_as_float(v) if _as_float(v) is not None else 0.0) <= 1.0,
        pass_msg="Historical default count within acceptable limit.",
        fail_msg="Multiple prior defaults (>= 2) violate credit policy.",
    ),
    PolicyRuleSpec(
        rule_id="POL-009",
        rule_name="Maximum Exposure Cap",
        field="requested_amount",
        expression="requested_amount <= 150000",
        threshold=150000,
        hard_gate=True,
        evaluator=lambda v: (_as_float(v) if _as_float(v) is not None else 999999.0) <= 150000.0,
        pass_msg="Requested amount within unsecured program cap ($150k).",
        fail_msg="Requested amount exceeds $150,000 unsecured policy cap.",
    ),
    PolicyRuleSpec(
        rule_id="POL-010",
        rule_name="Minimum Annual Income Floor",
        field="annual_income",
        expression="annual_income >= 24000",
        threshold=24000,
        hard_gate=True,
        evaluator=lambda v: (_as_float(v) if _as_float(v) is not None else -1.0) >= 24000.0,
        pass_msg="Verified annual income meets minimum $24,000 threshold.",
        fail_msg="Verified annual income is below $24,000 minimum threshold.",
    ),
    PolicyRuleSpec(
        rule_id="POL-011",
        rule_name="Conflict-Adjusted Risk Gate",
        field="compound_conflict_risk",
        expression="not (conflict_penalty >= 0.18 and credit_score < 720)",
        threshold=False,
        hard_gate=False,
        evaluator=lambda v: _as_bool(v) is False,
        pass_msg="No severe evidence conflict paired with sub-prime credit.",
        fail_msg="High-severity evidence conflict combined with credit score < 720 (triggers manual audit).",
    ),
    PolicyRuleSpec(
        rule_id="POL-012",
        rule_name="Out-of-Distribution Anomaly Guard",
        field="ood_score",
        expression="ood_score <= 0.72",
        threshold=0.72,
        hard_gate=False,
        evaluator=lambda v: (_as_float(v) if _as_float(v) is not None else 0.0) <= 0.72,
        pass_msg="Application profile sits within normal distribution bounds.",
        fail_msg="Anomalous/OOD feature profile detected; human audit advised.",
    ),
]


RULE_FIELD_MAP = {spec.rule_id: spec.field for spec in POLICY_RULES}


def evaluate_policies(
    resolved_features: dict[str, Any],
    conflict_penalty: float = 0.0,
    ood_score: float = 0.0,
) -> list[PolicyConstraintResult]:
    """Evaluate all 12 policy constraints against resolved canonical evidence & risk signals."""
    eval_ctx = dict(resolved_features)
    credit_val = _as_float(eval_ctx.get("credit_score"))
    eval_ctx["compound_conflict_risk"] = bool(
        conflict_penalty >= 0.18 and (credit_val is None or credit_val < 720)
    )
    eval_ctx["ood_score"] = round(ood_score, 4)

    results: list[PolicyConstraintResult] = []
    for spec in POLICY_RULES:
        val = eval_ctx.get(spec.field)
        if val is None:
            results.append(
                PolicyConstraintResult(
                    rule_id=spec.rule_id,
                    rule_name=spec.rule_name,
                    expression=spec.expression,
                    status=RuleStatus.INDETERMINATE,
                    actual_value=None,
                    threshold=spec.threshold,
                    hard_gate=spec.hard_gate,
                    explanation=f"Cannot evaluate {spec.rule_name}: '{spec.field}' is missing.",
                )
            )
            continue

        passed = spec.evaluator(val)
        results.append(
            PolicyConstraintResult(
                rule_id=spec.rule_id,
                rule_name=spec.rule_name,
                expression=spec.expression,
                status=RuleStatus.PASSED if passed else RuleStatus.FAILED,
                actual_value=val,
                threshold=spec.threshold,
                hard_gate=spec.hard_gate,
                explanation=spec.pass_msg if passed else spec.fail_msg,
            )
        )
    return results
