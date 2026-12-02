"""
Module 6 - Quote Divergence Forecaster (Module 2 of the project;
KPI 1, next delivery after the Build Stall Predictor)

Question: before the quotes come back, can we tell which builds will
receive wildly divergent quotes?

In KnowYi's framing (WHY-HARDWARE-QUOTES-DIVERGE), a wide quote spread
is not only a pricing signal, it can be an ambiguity signal: each
supplier filled the gaps in the package differently. A build whose
quotes are about to diverge is a build whose unresolved questions are
about to become visible as money. Flagging it at intake means the team
can close those questions BEFORE suppliers price their own assumptions
into the build.

Target: severe divergence = quote_spread_pct >= 40 across the quotes
received (15.4% of the practice data). The spread itself is never used
as a feature; the model only sees what is known at intake.

Inputs: data/builds_raw.csv (rows whose quote spread was never recorded
are dropped - an unrecorded spread cannot be labelled).
Outputs: reports/quote_divergence_metrics.json,
         models/quote_divergence_model.joblib
"""

import json
import joblib
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parent.parent
SEVERE_SPREAD_PCT = 40.0

INTAKE_ITEMS = ["has_cad", "has_drawings", "has_bom", "has_prototype",
                "has_photos", "has_requirements_doc"]
KEY_ITEMS = ["has_cad", "has_drawings", "has_bom"]


def load_frame() -> pd.DataFrame:
    df = pd.read_csv(ROOT / "data" / "builds_raw.csv")
    df = df.dropna(subset=["quote_spread_pct"]).copy()
    df["severe_divergence"] = (df["quote_spread_pct"] >= SEVERE_SPREAD_PCT).astype(int)

    df["completeness_score"] = df[INTAKE_ITEMS].mean(axis=1)
    df["missing_key_items"] = len(KEY_ITEMS) - df[KEY_ITEMS].sum(axis=1)
    df["lead_pressure"] = df["quantity"] / df["requested_lead_days"].clip(lower=1) / 12.0
    df["log_quantity"] = np.log1p(df["quantity"])
    df["decision_reply_days"] = df["decision_reply_days"].fillna(df["decision_reply_days"].median())

    df = pd.get_dummies(df, columns=["sector", "program_type"], prefix=["sector", "prog"])
    return df


FEATURES_BASE = ["completeness_score", "missing_key_items", "lead_pressure",
                 "log_quantity", "bom_lines", "quantity", "requested_lead_days",
                 "suppliers_quoted", "design_revisions", "decision_reply_days"]


def main() -> None:
    df = load_frame()
    feature_cols = FEATURES_BASE + [c for c in df.columns if c.startswith(("sector_", "prog_"))]
    X, y = df[feature_cols], df["severe_divergence"]

    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    cv = StratifiedKFold(5, shuffle=True, random_state=42)

    baseline = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
    cv_pred = cross_val_predict(baseline, X, y, cv=cv, method="predict_proba")[:, 1]
    baseline.fit(X_tr, y_tr)
    base_test = baseline.predict_proba(X_te)[:, 1]

    forest = RandomForestClassifier(n_estimators=300, random_state=42, n_jobs=-1)
    cv_pred_rf = cross_val_predict(forest, X, y, cv=cv, method="predict_proba")[:, 1]
    forest.fit(X_tr, y_tr)
    rf_test = forest.predict_proba(X_te)[:, 1]

    importances = sorted(zip(feature_cols, forest.feature_importances_),
                         key=lambda t: t[1], reverse=True)

    metrics = {
        "n_rows_labelled": int(len(df)),
        "severe_divergence_rate": round(float(y.mean()), 4),
        "threshold_pct": SEVERE_SPREAD_PCT,
        "baseline_logistic": {
            "cv_auc": round(float(roc_auc_score(y, cv_pred)), 4),
            "test_auc": round(float(roc_auc_score(y_te, base_test)), 4),
            "test_accuracy": round(float(accuracy_score(y_te, base_test > 0.5)), 4),
        },
        "improved_random_forest": {
            "cv_auc": round(float(roc_auc_score(y, cv_pred_rf)), 4),
            "test_auc": round(float(roc_auc_score(y_te, rf_test)), 4),
            "test_accuracy": round(float(accuracy_score(y_te, rf_test > 0.5)), 4),
        },
        "top_features": {k: round(float(v), 4) for k, v in importances[:8]},
    }

    (ROOT / "reports").mkdir(exist_ok=True)
    (ROOT / "models").mkdir(exist_ok=True)
    (ROOT / "reports" / "quote_divergence_metrics.json").write_text(json.dumps(metrics, indent=2))
    joblib.dump({"model": forest, "columns": feature_cols},
                ROOT / "models" / "quote_divergence_model.joblib")

    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
