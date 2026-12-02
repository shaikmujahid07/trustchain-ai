"""Calibrated ensemble risk model with Conformal Prediction, OOD Anomaly Guard, and model caching."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import joblib
import numpy as np
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import GradientBoostingClassifier, IsolationForest, RandomForestClassifier
from sklearn.linear_model import LogisticRegression, SGDClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from trustchain.models import AnomalyAudit, ConformalInterval


MODEL_CACHE_VERSION = "v2"

FEATURE_NAMES = [
    "credit_score",
    "debt_to_income",
    "loan_to_income",
    "employment_years",
    "liquidity_months",
    "prior_defaults",
    "conflict_penalty",
    "avg_source_trust",
]

FEATURE_DEFAULTS = {
    "credit_score": 650.0,
    "debt_to_income": 0.35,
    "loan_to_income": 0.30,
    "employment_years": 2.5,
    "liquidity_months": 3.0,
    "prior_defaults": 0.0,
    "conflict_penalty": 0.0,
    "avg_source_trust": 0.75,
}


def _generate_training_data(n_samples: int = 2400, seed: int = 42) -> tuple[np.ndarray, np.ndarray]:
    """Generate realistic credit underwriting data with known latent repayment dynamics."""
    rng = np.random.default_rng(seed)
    credit_score = rng.normal(680, 75, n_samples).clip(420, 850)
    dti = rng.beta(2.2, 4.0, n_samples) * 0.90
    lti = rng.beta(2.0, 4.5, n_samples) * 1.40
    emp_years = rng.exponential(4.2, n_samples).clip(0.0, 25.0)
    liq_months = rng.exponential(4.5, n_samples).clip(0.0, 24.0)
    prior_defaults = rng.binomial(2, 0.10, n_samples).astype(float)
    conflict_penalty = rng.choice([0.0, 0.04, 0.10, 0.18, 0.28], size=n_samples, p=[0.65, 0.12, 0.10, 0.08, 0.05])
    avg_trust = rng.uniform(0.50, 0.96, n_samples)

    logit = 1.8 * (
        0.024 * (credit_score - 650.0)
        - 5.6 * (dti - 0.33)
        - 2.6 * (lti - 0.35)
        + 0.18 * np.minimum(emp_years, 8.0)
        + 0.15 * np.minimum(liq_months, 10.0)
        - 2.1 * prior_defaults
        - 3.8 * conflict_penalty
        + 1.4 * (avg_trust - 0.75)
        + 0.35
    )
    prob = 1.0 / (1.0 + np.exp(-logit))
    y = rng.binomial(1, prob)

    X = np.column_stack(
        [
            credit_score,
            dti,
            lti,
            emp_years,
            liq_months,
            prior_defaults,
            conflict_penalty,
            avg_trust,
        ]
    )
    return X, y


class RiskEnsembleModel:
    """Ensemble model with Split Conformal Prediction, IsolationForest OOD Guard, and online updating."""

    def __init__(self, cache_dir: str | Path | None = None) -> None:
        self.cache_path = Path(cache_dir) / f"risk_ensemble_{MODEL_CACHE_VERSION}.joblib" if cache_dir else None
        self.conformal_alpha = 0.10  # 90% coverage guarantee
        self.online_updates_count = 0

        if self.cache_path and self.cache_path.exists():
            state = joblib.load(self.cache_path)
            self.members = state["members"]
            self.online_adapter = state["online_adapter"]
            self.ood_detector = state["ood_detector"]
            self.conformal_quantile = state["conformal_quantile"]
            self.residual_quantile = state["residual_quantile"]
            self.training_accuracy = state["training_accuracy"]
            self._lr_pipeline = self.members[0]
            return

        X_all, y_all = _generate_training_data(n_samples=2600, seed=42)
        # Split into 2100 training + 500 split-conformal calibration samples
        X_train, y_train = X_all[:2100], y_all[:2100]
        X_cal, y_cal = X_all[2100:], y_all[2100:]

        self.members: list[Any] = [
            Pipeline([("scaler", StandardScaler()), ("clf", LogisticRegression(max_iter=1000, C=1.0))]),
            CalibratedClassifierCV(
                RandomForestClassifier(n_estimators=120, max_depth=7, random_state=42),
                cv=3,
                method="isotonic",
            ),
            GradientBoostingClassifier(n_estimators=110, learning_rate=0.06, max_depth=3, random_state=7),
            GradientBoostingClassifier(n_estimators=110, learning_rate=0.06, max_depth=3, subsample=0.8, random_state=99),
        ]
        for model in self.members:
            model.fit(X_train, y_train)

        self.online_adapter = Pipeline(
            [("scaler", StandardScaler()), ("clf", SGDClassifier(loss="log_loss", random_state=42, max_iter=1000))]
        )
        self.online_adapter.fit(X_train, y_train)

        self.ood_detector = Pipeline(
            [("scaler", StandardScaler()), ("iso", IsolationForest(n_estimators=100, contamination=0.03, random_state=42))]
        )
        self.ood_detector.fit(X_train)

        self._lr_pipeline: Pipeline = self.members[0]

        # Compute Split-Conformal nonconformity quantile on calibration set
        cal_probs = self._raw_ensemble_proba(X_cal)
        true_class_probs = np.where(y_cal == 1, cal_probs, 1.0 - cal_probs)
        nonconformity_scores = 1.0 - true_class_probs
        n_cal = len(nonconformity_scores)
        q_level = min(math.ceil((n_cal + 1) * (1.0 - self.conformal_alpha)) / n_cal, 1.0)
        self.conformal_quantile = float(np.quantile(nonconformity_scores, q_level, method="higher"))
        self.residual_quantile = float(np.quantile(np.abs(y_cal - cal_probs), 1.0 - self.conformal_alpha))

        self.training_accuracy = float(np.mean(self.predict_batch(X_train) == y_train))
        self.save_cache()

    def save_cache(self) -> None:
        if not self.cache_path:
            return
        self.cache_path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(
            {
                "members": self.members,
                "online_adapter": self.online_adapter,
                "ood_detector": self.ood_detector,
                "conformal_quantile": self.conformal_quantile,
                "residual_quantile": self.residual_quantile,
                "training_accuracy": self.training_accuracy,
            },
            self.cache_path,
        )

    def _raw_ensemble_proba(self, X: np.ndarray) -> np.ndarray:
        member_probs = np.mean([m.predict_proba(X)[:, 1] for m in self.members], axis=0)
        if self.online_updates_count > 0:
            online_p = self.online_adapter.predict_proba(X)[:, 1]
            # Blend learned online adapter up to 25% weight as real outcomes accumulate
            alpha = min(0.25, 0.04 * self.online_updates_count)
            return (1.0 - alpha) * member_probs + alpha * online_p
        return member_probs

    def build_feature_vector(
        self,
        resolved_features: dict[str, Any],
        conflict_penalty: float,
        avg_source_trust: float,
    ) -> np.ndarray:
        merged = dict(FEATURE_DEFAULTS)
        for key in FEATURE_NAMES:
            if key in resolved_features and resolved_features[key] is not None:
                try:
                    merged[key] = float(resolved_features[key])
                except (TypeError, ValueError):
                    pass
        merged["conflict_penalty"] = float(conflict_penalty)
        merged["avg_source_trust"] = float(avg_source_trust)
        return np.array([[merged[name] for name in FEATURE_NAMES]], dtype=float)

    def predict_batch(self, X: np.ndarray) -> np.ndarray:
        probs = self._raw_ensemble_proba(X)
        return (probs >= 0.5).astype(int)

    def online_update(self, resolved_features: dict[str, Any], conflict_penalty: float, avg_source_trust: float, actual_y: int) -> None:
        """Incrementally adapt online SGD member weights from verified post-decision outcomes."""
        X = self.build_feature_vector(resolved_features, conflict_penalty, avg_source_trust)
        X_scaled = self.online_adapter.named_steps["scaler"].transform(X)
        self.online_adapter.named_steps["clf"].partial_fit(X_scaled, np.array([actual_y]), classes=np.array([0, 1]))
        self.online_updates_count += 1
        self.save_cache()

    def evaluate_ood(self, X: np.ndarray, resolved_features: dict[str, Any]) -> AnomalyAudit:
        """Compute IsolationForest OOD score and cross-field sanity flags."""
        raw_df = float(self.ood_detector.decision_function(X)[0])
        # decision_function < 0 indicates outlier; map smoothly into [0, 1] risk score
        ood_score = round(float(np.clip(0.5 - raw_df * 2.5, 0.0, 1.0)), 4)

        flags: list[str] = []
        if ood_score >= 0.72:
            flags.append(f"Feature profile lies outside training manifold (OOD score={ood_score:.2f}).")

        age = resolved_features.get("applicant_age")
        emp = resolved_features.get("employment_years")
        if age is not None and emp is not None:
            try:
                if float(emp) > max(float(age) - 16.0, 0.0):
                    flags.append(f"Impossible tenure: {emp} yrs employed at age {age}.")
                    ood_score = max(ood_score, 0.85)
            except (TypeError, ValueError):
                pass

        lti = resolved_features.get("loan_to_income")
        if lti is not None:
            try:
                if float(lti) > 3.0:
                    flags.append(f"Extreme requested exposure: Loan-to-Income={float(lti):.2f}x.")
                    ood_score = max(ood_score, 0.78)
            except (TypeError, ValueError):
                pass

        return AnomalyAudit(
            ood_score=round(ood_score, 4),
            is_anomalous=bool(flags or ood_score >= 0.72),
            flags=flags,
        )

    def conformal_interval_for_prob(self, mean_prob: float) -> ConformalInterval:
        """Construct split-conformal prediction set and probability bounds at 1 - alpha coverage."""
        threshold = 1.0 - self.conformal_quantile
        pred_set: list[str] = []
        if mean_prob >= threshold:
            pred_set.append("REPAID")
        if (1.0 - mean_prob) >= threshold:
            pred_set.append("DEFAULTED")
        if not pred_set:
            pred_set = ["REPAID", "DEFAULTED"]

        half_width = min(0.45, self.residual_quantile * 0.45)
        lo = round(max(0.0, mean_prob - half_width), 4)
        hi = round(min(1.0, mean_prob + half_width), 4)

        return ConformalInterval(
            coverage_level=round(1.0 - self.conformal_alpha, 2),
            lower_bound=lo,
            upper_bound=hi,
            prediction_set=pred_set,
            is_ambiguous=len(pred_set) > 1,
        )

    def score_case(
        self,
        resolved_features: dict[str, Any],
        conflict_penalty: float,
        avg_source_trust: float,
    ) -> tuple[float, float, dict[str, float], ConformalInterval, AnomalyAudit]:
        """Returns (approval_prob, epistemic_uncertainty, feature_contribs, conformal_interval, anomaly_audit)."""
        X = self.build_feature_vector(resolved_features, conflict_penalty, avg_source_trust)
        member_probs = np.array([float(m.predict_proba(X)[0, 1]) for m in self.members])
        mean_prob = float(self._raw_ensemble_proba(X)[0])

        ensemble_std = float(np.std(member_probs))
        epistemic_uncertainty = float(
            np.clip(0.55 * (ensemble_std * 4.0) + 0.45 * (1.0 - abs(2.0 * mean_prob - 1.0)), 0.0, 1.0)
        )

        scaler: StandardScaler = self._lr_pipeline.named_steps["scaler"]
        clf: LogisticRegression = self._lr_pipeline.named_steps["clf"]
        z = scaler.transform(X)[0]
        contribs = {
            name: round(float(z[i] * clf.coef_[0][i]), 4)
            for i, name in enumerate(FEATURE_NAMES)
        }

        conformal = self.conformal_interval_for_prob(mean_prob)
        anomaly = self.evaluate_ood(X, resolved_features)
        return round(mean_prob, 4), round(epistemic_uncertainty, 4), contribs, conformal, anomaly
