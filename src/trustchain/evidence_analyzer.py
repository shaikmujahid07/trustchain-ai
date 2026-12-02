"""Evidence ingestion, conflict detection, resolution, and missing-info analysis."""

from __future__ import annotations

from collections import defaultdict
from typing import Any

from trustchain.models import ConflictRecord, ConflictSeverity, EvidenceItem, MissingInfoItem
from trustchain.provenance import ProvenanceRegistry


EXPECTED_FIELDS: dict[str, dict[str, Any]] = {
    "credit_score": {
        "importance": "critical",
        "penalty": 0.18,
        "blocks_auto_approval": True,
        "reason": "Core creditworthiness indicator required by lending policy.",
    },
    "annual_income": {
        "importance": "critical",
        "penalty": 0.16,
        "blocks_auto_approval": True,
        "reason": "Required to compute Debt-to-Income (DTI) and repayment capacity.",
    },
    "monthly_debt": {
        "importance": "high",
        "penalty": 0.12,
        "blocks_auto_approval": True,
        "reason": "Required to calculate debt service burden.",
    },
    "requested_amount": {
        "importance": "critical",
        "penalty": 0.15,
        "blocks_auto_approval": True,
        "reason": "Loan size must be evaluated against income and exposure limits.",
    },
    "identity_verified": {
        "importance": "critical",
        "penalty": 0.20,
        "blocks_auto_approval": True,
        "reason": "KYC/AML compliance forbids automatic approval without verified identity.",
    },
    "watchlist_hit": {
        "importance": "high",
        "penalty": 0.14,
        "blocks_auto_approval": True,
        "reason": "Sanctions/fraud screening must complete before approval.",
    },
    "employment_years": {
        "importance": "medium",
        "penalty": 0.06,
        "blocks_auto_approval": False,
        "reason": "Measures income stability over time.",
    },
    "bank_balance": {
        "importance": "medium",
        "penalty": 0.06,
        "blocks_auto_approval": False,
        "reason": "Liquidity reserve cushions temporary income shocks.",
    },
}

NUMERIC_FIELDS = {
    "credit_score",
    "annual_income",
    "monthly_debt",
    "requested_amount",
    "employment_years",
    "bank_balance",
    "prior_defaults",
}


def _to_float(val: Any) -> float | None:
    if isinstance(val, bool):
        return None
    try:
        return float(val)
    except (TypeError, ValueError):
        return None


def _score_evidence_authority(item: EvidenceItem, registry: ProvenanceRegistry) -> float:
    base_trust = registry.get_trust(item.source_id)
    verified_bonus = 0.08 if item.verified else 0.0
    return base_trust + verified_bonus


def analyze_evidence(
    raw_evidence: list[EvidenceItem],
    registry: ProvenanceRegistry,
) -> tuple[list[EvidenceItem], list[ConflictRecord], list[MissingInfoItem], dict[str, Any]]:
    """Enrich evidence with provenance, detect conflicts & gaps, and resolve canonical features."""
    enriched: list[EvidenceItem] = []
    grouped: dict[str, list[EvidenceItem]] = defaultdict(list)

    for item in raw_evidence:
        profile = registry.get_or_create(item.source_id, item.source_name)
        enriched_item = item.model_copy(
            update={
                "source_name": item.source_name or profile.source_name,
                "provenance_trust": profile.trust_score,
            }
        )
        enriched.append(enriched_item)
        grouped[enriched_item.field].append(enriched_item)

    conflicts: list[ConflictRecord] = []
    resolved_features: dict[str, Any] = {}

    for field, items in grouped.items():
        ranked = sorted(items, key=lambda x: _score_evidence_authority(x, registry), reverse=True)
        winner = ranked[0]
        resolved_features[field] = winner.value

        if len(items) < 2:
            continue

        conflict = _detect_field_conflict(field, ranked, winner)
        if conflict is not None:
            conflicts.append(conflict)

    missing_items: list[MissingInfoItem] = []
    for field, spec in EXPECTED_FIELDS.items():
        if field not in resolved_features or resolved_features[field] is None:
            missing_items.append(
                MissingInfoItem(
                    field=field,
                    importance=spec["importance"],
                    reason=spec["reason"],
                    uncertainty_penalty=spec["penalty"],
                    blocks_auto_approval=spec["blocks_auto_approval"],
                )
            )

    # Derived financial ratios when base values are present
    annual_income = _to_float(resolved_features.get("annual_income"))
    monthly_debt = _to_float(resolved_features.get("monthly_debt"))
    requested_amount = _to_float(resolved_features.get("requested_amount"))
    bank_balance = _to_float(resolved_features.get("bank_balance"))

    if annual_income and annual_income > 0 and monthly_debt is not None:
        resolved_features["debt_to_income"] = round((monthly_debt * 12.0) / annual_income, 4)
    if annual_income and annual_income > 0 and requested_amount is not None:
        resolved_features["loan_to_income"] = round(requested_amount / annual_income, 4)
    if monthly_debt and monthly_debt > 0 and bank_balance is not None:
        resolved_features["liquidity_months"] = round(bank_balance / max(monthly_debt, 500.0), 2)

    return enriched, conflicts, missing_items, resolved_features


def _detect_field_conflict(
    field: str,
    ranked_items: list[EvidenceItem],
    winner: EvidenceItem,
) -> ConflictRecord | None:
    values = [item.value for item in ranked_items]

    if field in NUMERIC_FIELDS:
        nums = [_to_float(v) for v in values]
        if any(n is None for n in nums):
            return None
        num_vals = [n for n in nums if n is not None]
        hi, lo = max(num_vals), min(num_vals)
        denom = max(abs(hi), 1.0)
        rel_diff = (hi - lo) / denom
        if rel_diff <= 0.05:
            return None

        if rel_diff <= 0.15:
            severity, penalty = ConflictSeverity.LOW, 0.04
        elif rel_diff <= 0.35:
            severity, penalty = ConflictSeverity.MEDIUM, 0.10
        elif rel_diff <= 0.60:
            severity, penalty = ConflictSeverity.HIGH, 0.18
        else:
            severity, penalty = ConflictSeverity.CRITICAL, 0.28

        delta_desc = f"{rel_diff * 100:.1f}% divergence across sources (range {lo:g} to {hi:g})"
    else:
        normalized = {str(v).strip().lower() for v in values}
        if len(normalized) <= 1:
            return None
        if field in {"watchlist_hit", "identity_verified"}:
            severity, penalty = ConflictSeverity.CRITICAL, 0.30
        else:
            severity, penalty = ConflictSeverity.HIGH, 0.16
        delta_desc = f"Categorical mismatch: {', '.join(str(v) for v in values)}"

    return ConflictRecord(
        conflict_id=f"conflict_{field}",
        field=field,
        evidence_ids=[i.evidence_id for i in ranked_items],
        source_ids=[i.source_id for i in ranked_items],
        values=values,
        severity=severity,
        delta_description=delta_desc,
        resolved_value=winner.value,
        winning_source_id=winner.source_id,
        confidence_penalty=penalty,
        explanation=(
            f"Resolved '{field}' to {winner.value!r} from '{winner.source_id}' "
            f"(trust={winner.provenance_trust:.2f}, verified={winner.verified})."
        ),
    )
