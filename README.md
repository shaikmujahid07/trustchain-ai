# TrustChain AI — Extended Self-Auditing AI Decision Engine (SNH-AI-05)

**Live Demo:** https://trustchain-ai-f4mpmzcxndhnji8og4eknm.streamlit.app/

TrustChain AI is a self-auditing AI decision engine that goes beyond `APPROVE` / `DENY` by generating a complete, machine-readable technical audit trail plus **proactive recourse, formal conformal coverage guarantees, anomaly detection, and fairness/drift self-audits**:

`Evidence Used → Provenance & Conflicts → Missing Info → 12 Policy Constraints → Conformal Uncertainty & OOD Guard → Decision → Counterfactual Recourse → Post-Decision Outcome, Online Retrain & Fairness/Drift Audit`

## Core + Extended Capabilities
1. **Source Provenance Registry (`src/trustchain/provenance.py`)**: Tracks per-source `Beta(alpha, beta)` trust priors that evolve dynamically as ground-truth outcomes arrive.
2. **Conflict & Missing Info Analyzer (`src/trustchain/evidence_analyzer.py`)**: Detects numeric/categorical conflicts across sources, resolves them by authority and verification status, and blocks auto-approval on missing critical fields.
3. **12 Deterministic & Compound Policy Gates (`src/trustchain/policy_engine.py`)**: Evaluates KYC, watchlist, credit score, DTI, LTI, tenure, liquidity, prior defaults, exposure caps, income floor, conflict-risk compound gate, and OOD anomaly thresholds.
4. **Calibrated Ensemble + Split Conformal Prediction + OOD Guard (`src/trustchain/ml_model.py`)**:
   - Cached via `joblib` for fast startup.
   - Provides 90% finite-sample Split Conformal prediction intervals & ambiguity sets.
   - IsolationForest + cross-field sanity checks (e.g., impossible employment tenure vs. age) flag anomalous/adversarial inputs.
   - Online `SGDClassifier` adapter updates incrementally as verified outcomes arrive.
5. **Counterfactual Recourse Engine (`src/trustchain/counterfactuals.py`)**: Computes the minimal actionable fixes (e.g., exact monthly debt reduction or missing verification) required to flip `DENY` or `REVIEW` to `APPROVE`.
6. **System-Wide Fairness Parity & Drift Self-Auditor (`src/trustchain/fairness_drift.py`)**: Monitors subgroup Disparate Impact Ratio (4/5ths rule) and rolling Brier score calibration drift, triggering retrain recommendations automatically.
7. **FastAPI + 5-Tab Streamlit Dashboard (`src/trustchain/api.py`, `app.py`)**: Full REST API (`/api/v1/decisions`, `/api/v1/fairness-drift`, `/api/v1/metrics`, etc.) and interactive dashboard with Plotly evidence graphs.

## Quick Start

```powershell
cd C:\Users\shaik\.gemini\antigravity\scratch\trustchain-ai

# Run automated tests
.\.venv\Scripts\python.exe -m pytest -v

# Launch Streamlit Dashboard
.\.venv\Scripts\streamlit.exe run app.py

# Launch FastAPI Server (Swagger UI at http://127.0.0.1:8000/docs)
.\.venv\Scripts\uvicorn.exe trustchain.api:app --app-dir src --reload --port 8000
```
