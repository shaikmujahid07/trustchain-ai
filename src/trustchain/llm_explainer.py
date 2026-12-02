"""Optional LLM narrative generator (Gemini or OpenAI REST API); gracefully skips if no key is set."""

from __future__ import annotations

import os
from typing import Any

import httpx

from trustchain.models import AuditTrail


def generate_optional_llm_narrative(audit: AuditTrail, api_key: str | None = None, provider: str | None = None) -> str | None:
    """Optionally enrich the deterministic audit trail with an LLM-written executive memo."""
    gemini_key = api_key if provider == "gemini" else os.getenv("GEMINI_API_KEY")
    openai_key = api_key if provider == "openai" else os.getenv("OPENAI_API_KEY")

    if not gemini_key and not openai_key:
        return None

    prompt = _build_audit_prompt(audit)

    try:
        if gemini_key:
            url = f"https://generativelanguage.googleapis.com/v1beta/models/gemini-2.0-flash:generateContent?key={gemini_key}"
            payload: dict[str, Any] = {"contents": [{"parts": [{"text": prompt}]}]}
            resp = httpx.post(url, json=payload, timeout=12.0)
            resp.raise_for_status()
            data = resp.json()
            return data["candidates"][0]["content"]["parts"][0]["text"].strip()

        if openai_key:
            url = "https://api.openai.com/v1/chat/completions"
            headers = {"Authorization": f"Bearer {openai_key}"}
            payload = {
                "model": "gpt-4o-mini",
                "messages": [{"role": "user", "content": prompt}],
                "temperature": 0.2,
                "max_tokens": 250,
            }
            resp = httpx.post(url, headers=headers, json=payload, timeout=12.0)
            resp.raise_for_status()
            return resp.json()["choices"][0]["message"]["content"].strip()
    except Exception:
        return None

    return None


def _build_audit_prompt(audit: AuditTrail) -> str:
    conflicts_str = "; ".join(f"{c.field}: {c.delta_description}" for c in audit.conflicts_detected) or "None"
    missing_str = ", ".join(m.field for m in audit.missing_information) or "None"
    failed_rules = ", ".join(r.rule_name for r in audit.policy_constraints if r.status.value == "FAILED") or "None"
    return (
        "Write a concise 3-sentence internal risk audit summary for the following AI decision trace. "
        "State only the facts below.\n"
        f"Case: {audit.case_id} ({audit.applicant_name})\n"
        f"Decision: {audit.decision.value} | Confidence: {audit.confidence:.2%} | "
        f"Repayment Probability: {audit.predicted_approval_probability:.2%}\n"
        f"Conflicts: {conflicts_str}\n"
        f"Missing Info: {missing_str}\n"
        f"Failed Policies: {failed_rules}\n"
    )
