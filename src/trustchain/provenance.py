"""Source provenance registry and Bayesian trust tracking."""

from __future__ import annotations

from trustchain.models import SourceProfile, TrustUpdate, utc_now


DEFAULT_SOURCES: list[dict] = [
    {
        "source_id": "credit_bureau_api",
        "source_name": "Experian/Equifax Bureau API",
        "source_category": "verified_api",
        "alpha": 18.0,
        "beta": 2.0,
    },
    {
        "source_id": "irs_tax_transcript",
        "source_name": "IRS Verified Tax Transcript",
        "source_category": "government_record",
        "alpha": 19.0,
        "beta": 1.0,
    },
    {
        "source_id": "bank_open_banking",
        "source_name": "Open Banking Live Feed",
        "source_category": "verified_api",
        "alpha": 17.0,
        "beta": 3.0,
    },
    {
        "source_id": "fraud_watchlist_api",
        "source_name": "OFAC & Fraud Watchlist API",
        "source_category": "compliance_api",
        "alpha": 19.0,
        "beta": 1.0,
    },
    {
        "source_id": "uploaded_pdf_ocr",
        "source_name": "Applicant Uploaded PDF (OCR)",
        "source_category": "document_ocr",
        "alpha": 7.0,
        "beta": 3.0,
    },
    {
        "source_id": "applicant_self_report",
        "source_name": "Applicant Self-Reported Form",
        "source_category": "self_reported",
        "alpha": 6.0,
        "beta": 4.0,
    },
]


class ProvenanceRegistry:
    """Maintains source trust scores using Beta(alpha, beta) distributions."""

    def __init__(self, profiles: dict[str, SourceProfile] | None = None) -> None:
        self.profiles: dict[str, SourceProfile] = {}
        if profiles:
            self.profiles.update(profiles)
        for src in DEFAULT_SOURCES:
            if src["source_id"] not in self.profiles:
                self.profiles[src["source_id"]] = SourceProfile(**src)

    def get_or_create(self, source_id: str, source_name: str | None = None) -> SourceProfile:
        if source_id not in self.profiles:
            self.profiles[source_id] = SourceProfile(
                source_id=source_id,
                source_name=source_name or source_id.replace("_", " ").title(),
                source_category="custom",
                alpha=7.0,
                beta=3.0,
            )
        return self.profiles[source_id]

    def get_trust(self, source_id: str) -> float:
        return self.get_or_create(source_id).trust_score

    def update_trust(
        self,
        source_id: str,
        accurate: bool,
        weight: float = 1.5,
        reason: str = "",
    ) -> TrustUpdate:
        profile = self.get_or_create(source_id)
        prev_trust = profile.trust_score
        profile.total_evaluations += 1
        if accurate:
            profile.alpha += weight
            profile.accurate_count += 1
        else:
            profile.beta += weight
            profile.inaccurate_count += 1
        profile.last_updated = utc_now()
        return TrustUpdate(
            source_id=source_id,
            previous_trust=prev_trust,
            new_trust=profile.trust_score,
            reason=reason or ("Source corroborated actual outcome" if accurate else "Source contradicted actual outcome"),
        )

    def list_profiles(self) -> list[SourceProfile]:
        return sorted(self.profiles.values(), key=lambda p: p.trust_score, reverse=True)
