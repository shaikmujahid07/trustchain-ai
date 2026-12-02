"""Interactive Streamlit dashboard for TrustChain AI."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import networkx as nx
import plotly.graph_objects as go
import streamlit as st

SRC_DIR = Path(__file__).resolve().parent / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from trustchain.engine import TrustChainEngine  # noqa: E402
from trustchain.models import (  # noqa: E402
    ActualOutcome,
    AuditTrail,
    DecisionCaseInput,
    DecisionType,
    EvidenceItem,
    OutcomeSubmission,
)
from trustchain.scenarios import get_demo_scenarios, run_feedback_loop_demo  # noqa: E402


st.set_page_config(page_title="TrustChain AI — Self-Auditing Decision Engine", layout="wide")


@st.cache_resource
def get_engine() -> TrustChainEngine:
    return TrustChainEngine(db_path=Path(__file__).resolve().parent / "trustchain.db")


engine = get_engine()


def render_evidence_graph(audit: AuditTrail) -> go.Figure:
    """Render the machine-readable EvidenceGraph as an interactive layered Plotly network."""
    g = nx.DiGraph()
    for node in audit.evidence_graph.nodes:
        g.add_node(node.id, node_type=node.node_type, label=node.label)
    for edge in audit.evidence_graph.edges:
        g.add_edge(edge.source, edge.target, relation=edge.relation)

    layer_x = {
        "source": 0.0,
        "evidence": 1.6,
        "conflict": 3.2,
        "missing": 3.2,
        "model": 3.2,
        "rule": 4.8,
        "decision": 6.4,
    }
    buckets: dict[float, list[str]] = {}
    for nid, data in g.nodes(data=True):
        x = layer_x.get(data.get("node_type", "evidence"), 2.0)
        buckets.setdefault(x, []).append(nid)

    pos: dict[str, tuple[float, float]] = {}
    for x, nids in buckets.items():
        n = len(nids)
        for idx, nid in enumerate(nids):
            y = (n - 1) / 2.0 - idx
            pos[nid] = (x, y)

    edge_x, edge_y = [], []
    for u, v in g.edges():
        x0, y0 = pos[u]
        x1, y1 = pos[v]
        edge_x.extend([x0, x1, None])
        edge_y.extend([y0, y1, None])

    edge_trace = go.Scatter(
        x=edge_x,
        y=edge_y,
        line=dict(width=1.2, color="#64748b"),
        hoverinfo="none",
        mode="lines",
    )

    color_map = {
        "source": "#38bdf8",
        "evidence": "#a78bfa",
        "conflict": "#f97316",
        "missing": "#eab308",
        "model": "#22d3ee",
        "rule": "#34d399",
        "decision": "#f43f5e" if audit.decision == DecisionType.DENY else (
            "#f59e0b" if audit.decision == DecisionType.REVIEW else "#10b981"
        ),
    }

    node_x, node_y, node_text, node_colors, hover_text = [], [], [], [], []
    for nid, data in g.nodes(data=True):
        x, y = pos[nid]
        node_x.append(x)
        node_y.append(y)
        ntype = data.get("node_type", "evidence")
        lbl = data.get("label", nid)
        short = lbl if len(lbl) <= 28 else lbl[:25] + "..."
        node_text.append(short)
        hover_text.append(f"[{ntype.upper()}] {lbl}")
        node_colors.append(color_map.get(ntype, "#cbd5e1"))

    node_trace = go.Scatter(
        x=node_x,
        y=node_y,
        mode="markers+text",
        text=node_text,
        textposition="top center",
        hovertext=hover_text,
        hoverinfo="text",
        marker=dict(size=18, color=node_colors, line=dict(width=1.5, color="#0f172a")),
    )

    fig = go.Figure(data=[edge_trace, node_trace])
    fig.update_layout(
        showlegend=False,
        height=480,
        margin=dict(l=20, r=20, t=25, b=20),
        xaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
        yaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
        plot_bgcolor="rgba(15, 23, 42, 0.03)",
    )
    return fig


def render_audit_trail(audit: AuditTrail) -> None:
    color_badge = {
        DecisionType.APPROVE: "🟢 **APPROVE**",
        DecisionType.REVIEW: "🟡 **REVIEW (ESCALATED)**",
        DecisionType.DENY: "🔴 **DENY**",
    }[audit.decision]

    st.subheader(f"Decision Audit: {audit.case_id} — {color_badge}")
    st.caption(f"Decision ID: `{audit.decision_id}` | Applicant: **{audit.applicant_name}** | {audit.executive_summary}")

    if audit.llm_audit_narrative:
        st.info(f"**LLM Executive Memo:** {audit.llm_audit_narrative}")

    m1, m2, m3, m4, m5 = st.columns(5)
    m1.metric("Decision", audit.decision.value)
    m2.metric("Calibrated Confidence", f"{audit.confidence:.1%}")
    m3.metric("Repayment Probability", f"{audit.predicted_approval_probability:.1%}")
    if audit.conformal_interval:
        ci = audit.conformal_interval
        m4.metric(f"{int(ci.coverage_level * 100)}% Conformal Bounds", f"[{ci.lower_bound:.0%}, {ci.upper_bound:.0%}]")
    else:
        m4.metric("Source Reliability Avg", f"{audit.uncertainty.source_reliability_score:.2f}")
    if audit.anomaly_audit:
        m5.metric("OOD Anomaly Score", f"{audit.anomaly_audit.ood_score:.2f}", delta="ALERT" if audit.anomaly_audit.is_anomalous else "Normal")
    else:
        m5.metric("Source Reliability Avg", f"{audit.uncertainty.source_reliability_score:.2f}")

    if audit.anomaly_audit and audit.anomaly_audit.is_anomalous:
        st.error(
            "**Out-of-Distribution / Consistency Anomaly Guard Triggered:** "
            + (" | ".join(audit.anomaly_audit.flags) if audit.anomaly_audit.flags else "Profile outside normal manifold.")
        )

    if audit.counterfactual_recourse:
        rec = audit.counterfactual_recourse
        with st.container(border=True):
            st.markdown(f"#### Counterfactual Recourse ('Minimum Fix to Approve') — Projected: `{rec.projected_decision.value}` ({rec.projected_approval_probability:.1%})")
            st.write(rec.summary)
            if rec.actions:
                st.dataframe(
                    [
                        {
                            "Field": a.field,
                            "Current": str(a.current_value),
                            "Target": str(a.target_value),
                            "Action": a.description,
                        }
                        for a in rec.actions
                    ],
                    use_container_width=True,
                    hide_index=True,
                )

    c_left, c_right = st.columns([1.2, 1])
    with c_left:
        st.markdown("#### Evidence Graph (`Sources → Evidence → Policies / Conflicts → Decision`)")
        st.plotly_chart(render_evidence_graph(audit), use_container_width=True)

    with c_right:
        st.markdown("#### Uncertainty & Penalty Decomposition")
        unc = audit.uncertainty
        bar_fig = go.Figure(
            go.Bar(
                x=[
                    unc.raw_model_confidence,
                    unc.calibrated_confidence,
                    unc.epistemic_uncertainty,
                    unc.conflict_penalty,
                    unc.evidence_missing_penalty,
                    unc.ood_penalty,
                ],
                y=[
                    "Raw Confidence",
                    "Calibrated Confidence",
                    "Epistemic Uncertainty",
                    "Conflict Penalty",
                    "Missing Info Penalty",
                    "OOD Penalty",
                ],
                orientation="h",
                marker_color=["#60a5fa", "#10b981", "#a78bfa", "#f97316", "#eab308", "#f43f5e"],
            )
        )
        bar_fig.update_layout(height=280, margin=dict(l=10, r=10, t=10, b=10), xaxis=dict(range=[0, 1]))
        st.plotly_chart(bar_fig, use_container_width=True)

        st.markdown("#### Policy Constraints")
        st.dataframe(
            [
                {
                    "Rule": f"{r.rule_id} ({r.rule_name})",
                    "Status": r.status.value,
                    "Actual": str(r.actual_value),
                    "Threshold": str(r.threshold),
                    "Gate": "Hard" if r.hard_gate else "Soft",
                }
                for r in audit.policy_constraints
            ],
            use_container_width=True,
            hide_index=True,
        )

    c1, c2 = st.columns(2)
    with c1:
        st.markdown("#### Conflicting Evidence Detected")
        if audit.conflicts_detected:
            for conf in audit.conflicts_detected:
                st.warning(
                    f"**{conf.field}** (`{conf.severity.value}`, penalty `-{conf.confidence_penalty:.2f}`): "
                    f"{conf.delta_description} — {conf.explanation}"
                )
        else:
            st.success("No conflicting evidence detected across sources.")

    with c2:
        st.markdown("#### Missing Information")
        if audit.missing_information:
            for miss in audit.missing_information:
                st.warning(
                    f"**{miss.field}** (`{miss.importance}`, penalty `-{miss.uncertainty_penalty:.2f}`): "
                    f"{miss.reason}"
                )
        else:
            st.success("All required evidence fields present.")

    st.markdown("#### Step-by-Step Reasoning Path")
    for step in audit.reasoning_path:
        st.markdown(f"**Step {step.step_number} — {step.stage}:** {step.summary}")

    with st.expander("Machine-Readable JSON Audit Trail"):
        st.download_button(
            "Download JSON Audit Trail",
            data=audit.model_dump_json(indent=2),
            file_name=f"{audit.decision_id}_audit.json",
            mime="application/json",
        )
        st.json(json.loads(audit.model_dump_json()))


st.title("TrustChain AI — Self-Auditing AI Decision Engine")
st.caption("SNH-AI-05 Extended | 12 Policy Gates • Conformal Prediction • OOD Guard • Counterfactual Recourse • Fairness & Drift Audit")

with st.sidebar:
    st.header("System Status")
    metrics = engine.get_metrics()
    st.metric("Total Decisions", metrics["total_decisions"])
    st.metric("Calibration Temp (T)", f"{metrics['calibration_temperature']:.3f}")
    st.metric("Model Train Accuracy", f"{metrics['model_training_accuracy']:.1%}")
    st.metric("Online Model Updates", metrics.get("online_updates_count", 0))
    if metrics["avg_brier_score"] is not None:
        st.metric("Avg Brier Score", f"{metrics['avg_brier_score']:.4f}")
    st.divider()
    st.subheader("Optional LLM Narrative")
    llm_provider = st.selectbox("Provider", ["None", "gemini", "openai"])
    llm_key = st.text_input("API Key (optional)", type="password")

tab_eval, tab_feedback, tab_metrics, tab_fairness, tab_history = st.tabs(
    [
        "1. Evaluate Case",
        "2. Outcome Feedback",
        "3. Provenance & Calibration",
        "4. Fairness & Drift Audit",
        "5. Audit History",
    ]
)

with tab_eval:
    scenarios = get_demo_scenarios()
    mode = st.radio("Input Mode", ["Pre-built Scenarios", "Custom Case Builder"], horizontal=True)

    if mode == "Pre-built Scenarios":
        selected_name = st.selectbox("Choose Scenario", list(scenarios.keys()))
        case_obj = scenarios[selected_name]
        st.dataframe(
            [
                {
                    "Source": e.source_id,
                    "Field": e.field,
                    "Value": str(e.value),
                    "Verified": e.verified,
                }
                for e in case_obj.evidence
            ],
            use_container_width=True,
            hide_index=True,
        )
        if st.button("Run TrustChain Audit", type="primary"):
            audit = engine.evaluate_case(
                case_obj,
                llm_api_key=llm_key or None,
                llm_provider=None if llm_provider == "None" else llm_provider,
            )
            st.session_state["latest_audit"] = audit
    else:
        col_a, col_b, col_c = st.columns(3)
        custom_id = col_a.text_input("Case ID", "CASE-CUSTOM-01")
        custom_name = col_b.text_input("Applicant Name", "Elena Rostova")
        credit_score = col_c.number_input("Credit Score (Bureau API)", 300, 850, 720)

        col_d, col_e, col_f = st.columns(3)
        irs_income = col_d.number_input("IRS Verified Income ($)", 0, 1000000, 85000)
        self_income = col_e.number_input("Self-Reported Income ($)", 0, 1000000, 140000)
        monthly_debt = col_f.number_input("Monthly Debt ($)", 0, 50000, 1800)

        col_g, col_h, col_i, col_j = st.columns(4)
        req_amt = col_g.number_input("Requested Loan ($)", 1000, 500000, 28000)
        app_age = col_h.number_input("Applicant Age", 18, 90, 32)
        emp_years = col_i.number_input("Employment Years", 0.0, 50.0, 4.0)
        app_seg = col_j.selectbox("Applicant Segment", ["prime", "standard", "thin_file", "gig_worker", "small_business"])

        col_k, col_l = st.columns(2)
        omit_kyc = col_k.checkbox("Simulate Missing KYC Identity", value=False)
        watchlist_hit = col_l.checkbox("Simulate Fraud Watchlist Hit", value=False)

        if st.button("Evaluate Custom Case", type="primary"):
            ev = [
                EvidenceItem(evidence_id="c1", source_id="credit_bureau_api", field="credit_score", value=int(credit_score), verified=True),
                EvidenceItem(evidence_id="c2", source_id="irs_tax_transcript", field="annual_income", value=int(irs_income), verified=True),
                EvidenceItem(evidence_id="c3", source_id="applicant_self_report", field="annual_income", value=int(self_income), verified=False),
                EvidenceItem(evidence_id="c4", source_id="credit_bureau_api", field="monthly_debt", value=int(monthly_debt), verified=True),
                EvidenceItem(evidence_id="c5", source_id="applicant_self_report", field="requested_amount", value=int(req_amt), verified=False),
                EvidenceItem(evidence_id="c6", source_id="bank_open_banking", field="bank_balance", value=16000, verified=True),
                EvidenceItem(evidence_id="c7", source_id="irs_tax_transcript", field="employment_years", value=float(emp_years), verified=True),
                EvidenceItem(evidence_id="c8", source_id="fraud_watchlist_api", field="watchlist_hit", value=bool(watchlist_hit), verified=True),
                EvidenceItem(evidence_id="c9", source_id="credit_bureau_api", field="applicant_age", value=int(app_age), verified=True),
            ]
            if not omit_kyc:
                ev.append(EvidenceItem(evidence_id="c10", source_id="credit_bureau_api", field="identity_verified", value=True, verified=True))
            custom_case = DecisionCaseInput(
                case_id=custom_id,
                applicant_name=custom_name,
                applicant_segment=app_seg,
                evidence=ev,
            )
            audit = engine.evaluate_case(
                custom_case,
                llm_api_key=llm_key or None,
                llm_provider=None if llm_provider == "None" else llm_provider,
            )
            st.session_state["latest_audit"] = audit

    if "latest_audit" in st.session_state:
        st.divider()
        render_audit_trail(st.session_state["latest_audit"])

with tab_feedback:
    st.markdown("### Submit Post-Decision Ground Truth Outcome")
    decisions = engine.store.list_decisions(limit=50)
    if not decisions:
        st.info("Evaluate a case in Tab 1 first so you can record its real-world outcome here.")
    else:
        options = {f"{d.decision_id} | {d.case_id} ({d.decision.value}, conf {d.confidence:.1%})": d for d in decisions}
        chosen_label = st.selectbox("Select Decision to Audit", list(options.keys()))
        chosen = options[chosen_label]

        actual_out = st.selectbox("Actual Outcome", [o.value for o in ActualOutcome])
        notes = st.text_input("Audit Notes", "Post-origination verification completed.")
        gt_income = st.number_input("Verified Ground-Truth Annual Income (optional, 0 = skip)", 0, 1000000, 0)

        if st.button("Record Outcome & Update Calibration", type="primary"):
            gt = {"annual_income": int(gt_income)} if gt_income > 0 else {}
            updated = engine.record_outcome(
                chosen.decision_id,
                OutcomeSubmission(actual_outcome=ActualOutcome(actual_out), notes=notes, ground_truth_values=gt),
            )
            st.session_state["latest_audit"] = updated
            attr = updated.post_decision_outcome.error_attribution
            st.success(attr.narrative)
            if attr.trust_updates:
                st.markdown("#### Source Provenance Trust Updates")
                st.dataframe([u.model_dump() for u in attr.trust_updates], use_container_width=True, hide_index=True)

with tab_metrics:
    st.markdown("### Source Provenance Registry & Self-Audit Calibration")
    if st.button("Run Closed-Loop Self-Audit Simulation (Degraded PDF OCR)"):
        timeline = run_feedback_loop_demo(engine)
        st.success("Simulation complete: TrustChain caught inaccurate PDF OCR evidence and updated source trust & temperature.")
        st.dataframe(timeline, use_container_width=True, hide_index=True)

    fresh_metrics = engine.get_metrics()
    profiles = fresh_metrics["source_profiles"]
    st.dataframe(
        [
            {
                "Source ID": p["source_id"],
                "Name": p["source_name"],
                "Trust Score": round(p["alpha"] / (p["alpha"] + p["beta"]), 4),
                "Accurate": p["accurate_count"],
                "Inaccurate": p["inaccurate_count"],
                "Evaluations": p["total_evaluations"],
            }
            for p in profiles
        ],
        use_container_width=True,
        hide_index=True,
    )

with tab_fairness:
    st.markdown("### System-Wide Fairness Parity (4/5ths Rule) & Calibration Drift Audit")
    report = engine.get_fairness_drift_report()
    f1, f2, f3, f4 = st.columns(4)
    f1.metric("Fairness Status", report.fairness_status)
    f2.metric("Disparate Impact Ratio", f"{report.disparate_impact_ratio:.2f}" if report.disparate_impact_ratio is not None else "N/A")
    f3.metric("Drift Status", report.drift_status)
    f4.metric("Retrain Recommended", "YES" if report.retrain_recommended else "NO")

    for rec_msg in report.recommendations:
        st.info(rec_msg)

    if report.segment_metrics:
        st.markdown("#### Subgroup Decision & Accuracy Breakdown")
        seg_rows = [
            {
                "Segment": seg,
                "Cases": m["count"],
                "Approval Rate": f"{m['approval_rate']:.1%}",
                "Review Rate": f"{m['review_rate']:.1%}",
                "Deny Rate": f"{m['deny_rate']:.1%}",
                "Avg Confidence": f"{m['avg_confidence']:.1%}",
                "Audited Accuracy": f"{m['audited_accuracy']:.1%}" if m["audited_accuracy"] is not None else "N/A",
            }
            for seg, m in report.segment_metrics.items()
        ]
        st.dataframe(seg_rows, use_container_width=True, hide_index=True)

with tab_history:
    st.markdown("### Stored Decision Audit Trails")
    all_decs = engine.store.list_decisions(limit=50)
    if not all_decs:
        st.info("No stored decisions yet.")
    else:
        st.dataframe(
            [
                {
                    "Decision ID": d.decision_id,
                    "Case ID": d.case_id,
                    "Applicant": d.applicant_name,
                    "Decision": d.decision.value,
                    "Confidence": f"{d.confidence:.1%}",
                    "Repayment Prob": f"{d.predicted_approval_probability:.1%}",
                    "Outcome": d.post_decision_outcome.actual_outcome.value if d.post_decision_outcome else "Pending",
                }
                for d in all_decs
            ],
            use_container_width=True,
            hide_index=True,
        )
