"""Builds a structured, machine-readable Evidence Graph using NetworkX."""

from __future__ import annotations

import networkx as nx

from trustchain.models import (
    ConflictRecord,
    DecisionType,
    EvidenceGraph,
    EvidenceItem,
    GraphEdge,
    GraphNode,
    MissingInfoItem,
    PolicyConstraintResult,
)
from trustchain.policy_engine import RULE_FIELD_MAP


def build_evidence_graph(
    decision_id: str,
    decision: DecisionType,
    confidence: float,
    evidence: list[EvidenceItem],
    conflicts: list[ConflictRecord],
    missing_info: list[MissingInfoItem],
    policy_results: list[PolicyConstraintResult],
    approval_prob: float,
) -> EvidenceGraph:
    """Construct an auditable directed graph from sources through evidence/rules to decision."""
    graph = nx.DiGraph()

    decision_node_id = f"decision:{decision_id}"
    graph.add_node(
        decision_node_id,
        node_type="decision",
        label=f"{decision.value} ({confidence * 100:.1f}% conf)",
        metadata={"decision": decision.value, "confidence": confidence, "approval_prob": approval_prob},
    )

    ml_node_id = "model:risk_ensemble"
    graph.add_node(
        ml_node_id,
        node_type="model",
        label=f"Risk Ensemble (P_repay={approval_prob:.2f})",
        metadata={"approval_prob": approval_prob},
    )
    graph.add_edge(ml_node_id, decision_node_id, relation="SCORES", weight=round(approval_prob, 3))

    seen_sources: set[str] = set()
    field_to_ev_ids: dict[str, list[str]] = {}

    for item in evidence:
        src_node_id = f"source:{item.source_id}"
        if item.source_id not in seen_sources:
            seen_sources.add(item.source_id)
            graph.add_node(
                src_node_id,
                node_type="source",
                label=f"{item.source_name or item.source_id} (trust {item.provenance_trust:.2f})",
                metadata={"source_id": item.source_id, "trust": item.provenance_trust},
            )

        ev_node_id = f"evidence:{item.evidence_id}"
        graph.add_node(
            ev_node_id,
            node_type="evidence",
            label=f"{item.field} = {item.value}",
            metadata={"field": item.field, "value": item.value, "verified": item.verified},
        )
        graph.add_edge(src_node_id, ev_node_id, relation="PROVIDED", weight=item.provenance_trust)
        graph.add_edge(ev_node_id, ml_node_id, relation="INFORMS", weight=item.provenance_trust)
        field_to_ev_ids.setdefault(item.field, []).append(ev_node_id)

    for conflict in conflicts:
        conf_node_id = f"conflict:{conflict.conflict_id}"
        graph.add_node(
            conf_node_id,
            node_type="conflict",
            label=f"CONFLICT: {conflict.field} ({conflict.severity.value})",
            metadata={"severity": conflict.severity.value, "penalty": conflict.confidence_penalty},
        )
        for ev_id in conflict.evidence_ids:
            ev_node_id = f"evidence:{ev_id}"
            if ev_node_id in graph:
                graph.add_edge(ev_node_id, conf_node_id, relation="CONTRADICTS", weight=conflict.confidence_penalty)
        graph.add_edge(conf_node_id, decision_node_id, relation="PENALIZES", weight=conflict.confidence_penalty)

    missing_fields = {m.field: m for m in missing_info}
    for miss in missing_info:
        miss_node_id = f"missing:{miss.field}"
        graph.add_node(
            miss_node_id,
            node_type="missing",
            label=f"MISSING: {miss.field} ({miss.importance})",
            metadata={"importance": miss.importance, "penalty": miss.uncertainty_penalty},
        )
        graph.add_edge(miss_node_id, decision_node_id, relation="REDUCES_CONFIDENCE", weight=miss.uncertainty_penalty)

    for rule in policy_results:
        rule_node_id = f"rule:{rule.rule_id}"
        graph.add_node(
            rule_node_id,
            node_type="rule",
            label=f"{rule.rule_id}: {rule.status.value}",
            metadata={"status": rule.status.value, "hard_gate": rule.hard_gate, "rule_name": rule.rule_name},
        )
        target_field = RULE_FIELD_MAP.get(rule.rule_id, "")
        for ev_node_id in field_to_ev_ids.get(target_field, []):
            graph.add_edge(ev_node_id, rule_node_id, relation="EVALUATED_BY", weight=1.0)
        if target_field in missing_fields:
            graph.add_edge(f"missing:{target_field}", rule_node_id, relation="BLOCKS_EVAL", weight=1.0)
        graph.add_edge(rule_node_id, decision_node_id, relation="GOVERNS", weight=1.0 if rule.hard_gate else 0.5)

    nodes = [
        GraphNode(id=nid, node_type=data["node_type"], label=data["label"], metadata=data.get("metadata", {}))
        for nid, data in graph.nodes(data=True)
    ]
    edges = [
        GraphEdge(
            source=u,
            target=v,
            relation=data["relation"],
            weight=float(data.get("weight", 1.0)),
            metadata={k: val for k, val in data.items() if k not in {"relation", "weight"}},
        )
        for u, v, data in graph.edges(data=True)
    ]
    return EvidenceGraph(nodes=nodes, edges=edges)
