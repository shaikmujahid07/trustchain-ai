"""FastAPI service exposing TrustChain AI's self-auditing decision and feedback APIs."""

from __future__ import annotations

import os
from pathlib import Path

from fastapi import FastAPI, Header, HTTPException

from trustchain.engine import TrustChainEngine
from trustchain.models import AuditTrail, DecisionCaseInput, FairnessDriftReport, OutcomeSubmission
from trustchain.scenarios import get_demo_scenarios, run_feedback_loop_demo

DB_PATH = Path(os.getenv("TRUSTCHAIN_DB_PATH", "trustchain.db"))

app = FastAPI(
    title="TrustChain AI",
    description="Self-Auditing AI Decision Engine with Evidence Graph, Provenance Tracking, and Outcome Calibration",
    version="0.1.0",
)

engine = TrustChainEngine(db_path=DB_PATH)


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok", "service": "trustchain-ai"}


@app.post("/api/v1/decisions", response_model=AuditTrail)
def create_decision(
    case: DecisionCaseInput,
    x_llm_key: str | None = Header(default=None),
    x_llm_provider: str | None = Header(default=None),
) -> AuditTrail:
    return engine.evaluate_case(case, llm_api_key=x_llm_key, llm_provider=x_llm_provider)


@app.get("/api/v1/decisions", response_model=list[AuditTrail])
def list_decisions(limit: int = 50) -> list[AuditTrail]:
    return engine.store.list_decisions(limit=limit)


@app.get("/api/v1/decisions/{decision_id}", response_model=AuditTrail)
def get_decision(decision_id: str) -> AuditTrail:
    audit = engine.store.get_decision(decision_id)
    if not audit:
        raise HTTPException(status_code=404, detail=f"Decision '{decision_id}' not found.")
    return audit


@app.post("/api/v1/decisions/{decision_id}/outcome", response_model=AuditTrail)
def submit_outcome(decision_id: str, submission: OutcomeSubmission) -> AuditTrail:
    try:
        return engine.record_outcome(decision_id, submission)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@app.get("/api/v1/sources")
def list_sources() -> list[dict]:
    return [p.model_dump() for p in engine.registry.list_profiles()]


@app.get("/api/v1/metrics")
def get_metrics() -> dict:
    return engine.get_metrics()


@app.get("/api/v1/fairness-drift", response_model=FairnessDriftReport)
def get_fairness_drift() -> FairnessDriftReport:
    return engine.get_fairness_drift_report()


@app.get("/api/v1/scenarios")
def list_scenarios() -> dict[str, DecisionCaseInput]:
    return get_demo_scenarios()


@app.post("/api/v1/simulate-feedback")
def simulate_feedback() -> dict:
    timeline = run_feedback_loop_demo(engine)
    return {"timeline": timeline, "metrics": engine.get_metrics()}
