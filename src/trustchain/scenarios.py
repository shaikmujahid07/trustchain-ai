"""Built-in benchmark scenarios and self-auditing feedback simulation."""

from __future__ import annotations

from trustchain.engine import TrustChainEngine
from trustchain.models import ActualOutcome, DecisionCaseInput, EvidenceItem, OutcomeSubmission


def get_demo_scenarios() -> dict[str, DecisionCaseInput]:
    """Return curated realistic cases highlighting conflicts, missing evidence, policies, anomalies, and approvals."""
    return {
        "CASE-101: Clean Low-Risk Approval": DecisionCaseInput(
            case_id="CASE-101",
            applicant_name="Aarav Mehta",
            applicant_segment="prime",
            evidence=[
                EvidenceItem(evidence_id="e1", source_id="credit_bureau_api", field="credit_score", value=775, verified=True),
                EvidenceItem(evidence_id="e2", source_id="irs_tax_transcript", field="annual_income", value=118000, verified=True),
                EvidenceItem(evidence_id="e3", source_id="applicant_self_report", field="annual_income", value=120000, verified=False),
                EvidenceItem(evidence_id="e4", source_id="credit_bureau_api", field="monthly_debt", value=1950, verified=True),
                EvidenceItem(evidence_id="e5", source_id="applicant_self_report", field="requested_amount", value=30000, verified=False),
                EvidenceItem(evidence_id="e6", source_id="bank_open_banking", field="bank_balance", value=42000, verified=True),
                EvidenceItem(evidence_id="e7", source_id="irs_tax_transcript", field="employment_years", value=6.5, verified=True),
                EvidenceItem(evidence_id="e8", source_id="fraud_watchlist_api", field="watchlist_hit", value=False, verified=True),
                EvidenceItem(evidence_id="e9", source_id="credit_bureau_api", field="identity_verified", value=True, verified=True),
                EvidenceItem(evidence_id="e10", source_id="credit_bureau_api", field="prior_defaults", value=0, verified=True),
            ],
            context_notes="Consistent verified bureau, IRS, and banking records.",
        ),
        "CASE-102: Conflicting Income (Self-Report vs IRS)": DecisionCaseInput(
            case_id="CASE-102",
            applicant_name="Jordan Vance",
            applicant_segment="gig_worker",
            evidence=[
                EvidenceItem(evidence_id="e1", source_id="credit_bureau_api", field="credit_score", value=690, verified=True),
                EvidenceItem(evidence_id="e2", source_id="applicant_self_report", field="annual_income", value=145000, verified=False),
                EvidenceItem(evidence_id="e3", source_id="irs_tax_transcript", field="annual_income", value=58000, verified=True),
                EvidenceItem(evidence_id="e4", source_id="credit_bureau_api", field="monthly_debt", value=1600, verified=True),
                EvidenceItem(evidence_id="e5", source_id="applicant_self_report", field="requested_amount", value=40000, verified=False),
                EvidenceItem(evidence_id="e6", source_id="bank_open_banking", field="bank_balance", value=5500, verified=True),
                EvidenceItem(evidence_id="e7", source_id="irs_tax_transcript", field="employment_years", value=3.0, verified=True),
                EvidenceItem(evidence_id="e8", source_id="fraud_watchlist_api", field="watchlist_hit", value=False, verified=True),
                EvidenceItem(evidence_id="e9", source_id="credit_bureau_api", field="identity_verified", value=True, verified=True),
            ],
            context_notes="Applicant self-reported 2.5x higher income than IRS transcript.",
        ),
        "CASE-103: Missing Critical KYC & Bureau Score": DecisionCaseInput(
            case_id="CASE-103",
            applicant_name="Maya Lin",
            applicant_segment="thin_file",
            evidence=[
                EvidenceItem(evidence_id="e1", source_id="irs_tax_transcript", field="annual_income", value=95000, verified=True),
                EvidenceItem(evidence_id="e2", source_id="bank_open_banking", field="monthly_debt", value=1400, verified=True),
                EvidenceItem(evidence_id="e3", source_id="applicant_self_report", field="requested_amount", value=22000, verified=False),
                EvidenceItem(evidence_id="e4", source_id="bank_open_banking", field="bank_balance", value=18000, verified=True),
                EvidenceItem(evidence_id="e5", source_id="fraud_watchlist_api", field="watchlist_hit", value=False, verified=True),
            ],
            context_notes="Credit Bureau API timed out; KYC identity check incomplete.",
        ),
        "CASE-104: Hard Policy Violation (Excessive DTI)": DecisionCaseInput(
            case_id="CASE-104",
            applicant_name="Marcus Cole",
            applicant_segment="small_business",
            evidence=[
                EvidenceItem(evidence_id="e1", source_id="credit_bureau_api", field="credit_score", value=640, verified=True),
                EvidenceItem(evidence_id="e2", source_id="irs_tax_transcript", field="annual_income", value=60000, verified=True),
                EvidenceItem(evidence_id="e3", source_id="credit_bureau_api", field="monthly_debt", value=2950, verified=True),
                EvidenceItem(evidence_id="e4", source_id="applicant_self_report", field="requested_amount", value=25000, verified=False),
                EvidenceItem(evidence_id="e5", source_id="bank_open_banking", field="bank_balance", value=2200, verified=True),
                EvidenceItem(evidence_id="e6", source_id="irs_tax_transcript", field="employment_years", value=4.0, verified=True),
                EvidenceItem(evidence_id="e7", source_id="fraud_watchlist_api", field="watchlist_hit", value=False, verified=True),
                EvidenceItem(evidence_id="e8", source_id="credit_bureau_api", field="identity_verified", value=True, verified=True),
            ],
            context_notes="DTI is 59% (exceeds 45% hard policy ceiling); recourse calculates exact debt reduction.",
        ),
        "CASE-105: Anomalous Profile (Impossible Tenure & OOD)": DecisionCaseInput(
            case_id="CASE-105",
            applicant_name="Devon Mercer",
            applicant_segment="thin_file",
            evidence=[
                EvidenceItem(evidence_id="e1", source_id="credit_bureau_api", field="credit_score", value=740, verified=True),
                EvidenceItem(evidence_id="e2", source_id="irs_tax_transcript", field="annual_income", value=42000, verified=True),
                EvidenceItem(evidence_id="e3", source_id="credit_bureau_api", field="monthly_debt", value=900, verified=True),
                EvidenceItem(evidence_id="e4", source_id="applicant_self_report", field="requested_amount", value=145000, verified=False),
                EvidenceItem(evidence_id="e5", source_id="bank_open_banking", field="bank_balance", value=9000, verified=True),
                EvidenceItem(evidence_id="e6", source_id="applicant_self_report", field="employment_years", value=15.0, verified=False),
                EvidenceItem(evidence_id="e7", source_id="credit_bureau_api", field="applicant_age", value=20, verified=True),
                EvidenceItem(evidence_id="e8", source_id="fraud_watchlist_api", field="watchlist_hit", value=False, verified=True),
                EvidenceItem(evidence_id="e9", source_id="credit_bureau_api", field="identity_verified", value=True, verified=True),
            ],
            context_notes="Claims 15 years of employment at age 20 with 3.45x Loan-to-Income ratio.",
        ),
    }


def run_feedback_loop_demo(engine: TrustChainEngine) -> list[dict]:
    """Demonstrate TrustChain learning from post-decision outcomes when a source degrades."""
    timeline: list[dict] = []

    for idx, (reported_inc, true_inc) in enumerate([(130000, 52000), (125000, 48000)], start=1):
        case = DecisionCaseInput(
            case_id=f"SIM-FEEDBACK-{idx}",
            applicant_name=f"Sim Applicant {idx}",
            applicant_segment="gig_worker",
            evidence=[
                EvidenceItem(evidence_id=f"s{idx}_1", source_id="credit_bureau_api", field="credit_score", value=695, verified=True),
                EvidenceItem(evidence_id=f"s{idx}_2", source_id="uploaded_pdf_ocr", field="annual_income", value=reported_inc, verified=False),
                EvidenceItem(evidence_id=f"s{idx}_3", source_id="credit_bureau_api", field="monthly_debt", value=2400, verified=True),
                EvidenceItem(evidence_id=f"s{idx}_4", source_id="applicant_self_report", field="requested_amount", value=32000, verified=False),
                EvidenceItem(evidence_id=f"s{idx}_5", source_id="bank_open_banking", field="bank_balance", value=4000, verified=True),
                EvidenceItem(evidence_id=f"s{idx}_6", source_id="fraud_watchlist_api", field="watchlist_hit", value=False, verified=True),
                EvidenceItem(evidence_id=f"s{idx}_7", source_id="credit_bureau_api", field="identity_verified", value=True, verified=True),
                EvidenceItem(evidence_id=f"s{idx}_8", source_id="uploaded_pdf_ocr", field="employment_years", value=5.0, verified=False),
            ],
        )
        audit = engine.evaluate_case(case)
        ocr_trust_before = engine.registry.get_trust("uploaded_pdf_ocr")
        updated = engine.record_outcome(
            audit.decision_id,
            OutcomeSubmission(
                actual_outcome=ActualOutcome.DEFAULTED,
                notes="Post-default audit uncovered doctored paystub PDF.",
                ground_truth_values={"annual_income": true_inc, "employment_years": 1.0},
            ),
        )
        ocr_trust_after = engine.registry.get_trust("uploaded_pdf_ocr")
        timeline.append(
            {
                "case_id": case.case_id,
                "decision": audit.decision.value,
                "confidence": audit.confidence,
                "actual_outcome": "DEFAULTED",
                "ocr_trust_before": ocr_trust_before,
                "ocr_trust_after": ocr_trust_after,
                "calibration_temp": engine.calibration_temperature,
                "attribution": updated.post_decision_outcome.error_attribution.primary_cause
                if updated.post_decision_outcome and updated.post_decision_outcome.error_attribution
                else "",
            }
        )

    return timeline
