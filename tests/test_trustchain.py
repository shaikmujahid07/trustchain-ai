"""Automated tests for TrustChain AI engine, calibration, and FastAPI endpoints."""

from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

import trustchain.api as api_module
from trustchain.engine import TrustChainEngine
from trustchain.ml_model import _generate_training_data
from trustchain.models import ActualOutcome, DecisionType, OutcomeSubmission, RuleStatus
from trustchain.scenarios import get_demo_scenarios, run_feedback_loop_demo


def test_clean_approval_audit_trail(tmp_path: Path) -> None:
    engine = TrustChainEngine(db_path=tmp_path / "test.db")
    scenarios = get_demo_scenarios()
    audit = engine.evaluate_case(scenarios["CASE-101: Clean Low-Risk Approval"])

    assert audit.decision == DecisionType.APPROVE
    assert audit.confidence >= 0.65
    assert audit.conflicts_detected == []
    assert audit.missing_information == []
    assert len(audit.policy_constraints) == 12
    assert all(r.status == RuleStatus.PASSED for r in audit.policy_constraints)
    assert audit.conformal_interval is not None
    assert audit.conformal_interval.lower_bound <= audit.predicted_approval_probability <= audit.conformal_interval.upper_bound
    assert audit.anomaly_audit is not None and not audit.anomaly_audit.is_anomalous
    assert audit.counterfactual_recourse is None
    assert len(audit.evidence_graph.nodes) >= 10
    assert len(audit.evidence_graph.edges) >= 10


def test_conflict_detection_and_provenance_resolution(tmp_path: Path) -> None:
    engine = TrustChainEngine(db_path=tmp_path / "test.db")
    scenarios = get_demo_scenarios()
    audit = engine.evaluate_case(scenarios["CASE-102: Conflicting Income (Self-Report vs IRS)"])

    assert len(audit.conflicts_detected) == 1
    conflict = audit.conflicts_detected[0]
    assert conflict.field == "annual_income"
    assert conflict.winning_source_id == "irs_tax_transcript"
    assert conflict.resolved_value == 58000
    assert audit.decision == DecisionType.REVIEW
    assert audit.uncertainty.conflict_penalty >= 0.18


def test_missing_critical_info_blocks_auto_approval(tmp_path: Path) -> None:
    engine = TrustChainEngine(db_path=tmp_path / "test.db")
    scenarios = get_demo_scenarios()
    audit = engine.evaluate_case(scenarios["CASE-103: Missing Critical KYC & Bureau Score"])

    missing_fields = {m.field for m in audit.missing_information}
    assert {"credit_score", "identity_verified"}.issubset(missing_fields)
    assert audit.decision == DecisionType.REVIEW
    assert any(r.status == RuleStatus.INDETERMINATE for r in audit.policy_constraints)


def test_hard_policy_violation_triggers_deny(tmp_path: Path) -> None:
    engine = TrustChainEngine(db_path=tmp_path / "test.db")
    scenarios = get_demo_scenarios()
    audit = engine.evaluate_case(scenarios["CASE-104: Hard Policy Violation (Excessive DTI)"])

    assert audit.decision == DecisionType.DENY
    dti_rule = next(r for r in audit.policy_constraints if r.rule_id == "POL-004")
    assert dti_rule.status == RuleStatus.FAILED


def test_outcome_feedback_updates_source_trust_and_temperature(tmp_path: Path) -> None:
    engine = TrustChainEngine(db_path=tmp_path / "test.db")
    initial_ocr_trust = engine.registry.get_trust("uploaded_pdf_ocr")

    timeline = run_feedback_loop_demo(engine)
    final_ocr_trust = engine.registry.get_trust("uploaded_pdf_ocr")

    assert len(timeline) == 2
    assert final_ocr_trust < initial_ocr_trust
    assert engine.calibration_temperature > 1.0
    metrics = engine.get_metrics()
    assert metrics["outcomes_recorded"] == 2
    assert metrics["avg_brier_score"] is not None


def test_ensemble_held_out_accuracy(tmp_path: Path) -> None:
    engine = TrustChainEngine(db_path=tmp_path / "test.db")
    X_test, y_test = _generate_training_data(n_samples=600, seed=999)
    preds = engine.model.predict_batch(X_test)
    acc = float((preds == y_test).mean())
    assert acc >= 0.78


def test_fastapi_end_to_end(tmp_path: Path, monkeypatch) -> None:
    test_engine = TrustChainEngine(db_path=tmp_path / "api_test.db")
    monkeypatch.setattr(api_module, "engine", test_engine)
    client = TestClient(api_module.app)
    health = client.get("/health")
    assert health.status_code == 200
    assert health.json()["status"] == "ok"

    scenarios = get_demo_scenarios()
    case_payload = scenarios["CASE-101: Clean Low-Risk Approval"].model_dump(mode="json")
    res = client.post("/api/v1/decisions", json=case_payload)
    assert res.status_code == 200
    decision_id = res.json()["decision_id"]

    outcome_res = client.post(
        f"/api/v1/decisions/{decision_id}/outcome",
        json=OutcomeSubmission(actual_outcome=ActualOutcome.REPAID, notes="Paid on time").model_dump(mode="json"),
    )
    assert outcome_res.status_code == 200
    assert outcome_res.json()["post_decision_outcome"]["error_attribution"]["outcome_match"] == "CORRECT"

    fairness_res = client.get("/api/v1/fairness-drift")
    assert fairness_res.status_code == 200
    assert fairness_res.json()["total_decisions"] == 1


def test_ood_anomaly_guard_flags_impossible_tenure(tmp_path: Path) -> None:
    engine = TrustChainEngine(db_path=tmp_path / "test.db")
    scenarios = get_demo_scenarios()
    audit = engine.evaluate_case(scenarios["CASE-105: Anomalous Profile (Impossible Tenure & OOD)"])

    assert audit.anomaly_audit is not None
    assert audit.anomaly_audit.is_anomalous is True
    assert any("tenure" in f.lower() or "exposure" in f.lower() for f in audit.anomaly_audit.flags)
    assert audit.decision == DecisionType.REVIEW


def test_counterfactual_recourse_for_deny_and_immutable_blocker(tmp_path: Path) -> None:
    engine = TrustChainEngine(db_path=tmp_path / "test.db")
    scenarios = get_demo_scenarios()

    # Excessive DTI case should produce an actionable debt-reduction plan
    deny_audit = engine.evaluate_case(scenarios["CASE-104: Hard Policy Violation (Excessive DTI)"])
    assert deny_audit.counterfactual_recourse is not None
    assert len(deny_audit.counterfactual_recourse.actions) >= 1
    assert any(a.field == "monthly_debt" for a in deny_audit.counterfactual_recourse.actions)

    # Watchlist hit cannot be overridden automatically
    from trustchain.models import DecisionCaseInput, EvidenceItem

    watchlist_case = DecisionCaseInput(
        case_id="CASE-WATCHLIST",
        applicant_name="Blocked User",
        evidence=[
            EvidenceItem(evidence_id="w1", source_id="credit_bureau_api", field="credit_score", value=760, verified=True),
            EvidenceItem(evidence_id="w2", source_id="irs_tax_transcript", field="annual_income", value=95000, verified=True),
            EvidenceItem(evidence_id="w3", source_id="credit_bureau_api", field="monthly_debt", value=1000, verified=True),
            EvidenceItem(evidence_id="w4", source_id="applicant_self_report", field="requested_amount", value=20000, verified=False),
            EvidenceItem(evidence_id="w5", source_id="fraud_watchlist_api", field="watchlist_hit", value=True, verified=True),
            EvidenceItem(evidence_id="w6", source_id="credit_bureau_api", field="identity_verified", value=True, verified=True),
        ],
    )
    wl_audit = engine.evaluate_case(watchlist_case)
    assert wl_audit.decision == DecisionType.DENY
    assert wl_audit.counterfactual_recourse is not None
    assert wl_audit.counterfactual_recourse.achievable is False


def test_conformal_empirical_coverage_and_online_retrain(tmp_path: Path) -> None:
    engine = TrustChainEngine(db_path=tmp_path / "test.db")
    X_test, y_test = _generate_training_data(n_samples=300, seed=1234)
    probs = engine.model._raw_ensemble_proba(X_test)
    covered = 0
    for p, y in zip(probs, y_test):
        ci = engine.model.conformal_interval_for_prob(float(p))
        label = "REPAID" if int(y) == 1 else "DEFAULTED"
        if label in ci.prediction_set:
            covered += 1
    empirical_coverage = covered / len(y_test)
    assert empirical_coverage >= 0.85

    # Verify model cache exists and reloads cleanly, and online update increments counter
    cache_file = tmp_path / ".model_cache" / "risk_ensemble_v2.joblib"
    assert cache_file.exists()
    scenarios = get_demo_scenarios()
    a1 = engine.evaluate_case(scenarios["CASE-101: Clean Low-Risk Approval"])
    engine.record_outcome(a1.decision_id, OutcomeSubmission(actual_outcome=ActualOutcome.REPAID))
    assert engine.model.online_updates_count == 1

    reloaded_engine = TrustChainEngine(db_path=tmp_path / "test.db")
    assert reloaded_engine.store.get_decision(a1.decision_id) is not None


def test_fairness_and_drift_self_audit(tmp_path: Path) -> None:
    engine = TrustChainEngine(db_path=tmp_path / "test.db")
    scenarios = get_demo_scenarios()
    # Evaluate multiple segments including repeated prime & thin_file cases
    for i in range(2):
        c_prime = scenarios["CASE-101: Clean Low-Risk Approval"].model_copy(update={"case_id": f"P-{i}"})
        a = engine.evaluate_case(c_prime)
        engine.record_outcome(a.decision_id, OutcomeSubmission(actual_outcome=ActualOutcome.REPAID))

        c_thin = scenarios["CASE-103: Missing Critical KYC & Bureau Score"].model_copy(update={"case_id": f"T-{i}"})
        b = engine.evaluate_case(c_thin)
        engine.record_outcome(b.decision_id, OutcomeSubmission(actual_outcome=ActualOutcome.DEFAULTED))

    report = engine.get_fairness_drift_report()
    assert report.total_decisions == 4
    assert report.total_with_outcomes == 4
    assert report.disparate_impact_ratio is not None
    assert "prime" in report.segment_metrics
    assert "thin_file" in report.segment_metrics

