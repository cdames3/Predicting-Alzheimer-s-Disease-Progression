"""Model and data services shared by every page of the Streamlit app.

All pages import from here, so the model is trained once per app process
(st.cache_resource) and every page uses the same model, cut-off, training
reference, database and validation rules.
"""

from __future__ import annotations

import ast
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_curve
from sklearn.model_selection import PredefinedSplit, cross_val_predict

from src import config
from src.monitoring.store import IntakeStore
from src.monitoring.validation import AnomalyDetector, validate_batch

ROOT = Path(__file__).resolve().parents[2]
LIVE_DIR = ROOT / "data" / "live"          # keep out of git: holds patient-level data
INCOMING_DIR = LIVE_DIR / "incoming"
DB_PATH = LIVE_DIR / "app.db"
LATEST_REPORT = LIVE_DIR / "latest_monitoring_report.json"

# Inputs the model uses: the 18 metadata features (asf dropped, it duplicates etiv)
FEATURES = list(config.MODEL_METADATA_FEATURES)
TARGET = config.TARGET_COLUMN
DEMO_SOURCE = "demo-app"   # source_site of results saved from the demo page


# ------------------------------------------------------------------ settings
def app_settings() -> dict:
    """Values from .streamlit/secrets.toml, section [monitoring] (all optional)."""
    try:
        settings = dict(st.secrets["monitoring"])
    except Exception:
        settings = {}
    sources = set(settings.get("allowed_sources", []))
    return {
        "admins": dict(settings.get("users", {})),          # team accounts: name -> password
        "allowed_sources": (sources | {DEMO_SOURCE}) if sources else None,
        "refresh_seconds": int(settings.get("refresh_seconds", 60)),
    }


# ------------------------------------------------------------------ model
@st.cache_resource  # train once when the app starts, not on every click
def train_model():
    """Train the best model from our tuning (gradient boosting, metadata-only)."""
    df = pd.read_csv(config.ML_READY_CSV)
    train = df[df["split"] == "train"]  # training patients only; test set stays untouched

    # Exact best settings found by Optuna (reports/03_modeling/tuning_results.csv), so the
    # app and the reports always use the same model
    tuned = pd.read_csv(config.TUNING_RESULTS_CSV).query(
        "feature_set == 'metadata-only' and model == 'gradient_boosting'")
    params = ast.literal_eval(tuned["best_params"].iloc[0])
    model = HistGradientBoostingClassifier(
        **params,
        class_weight="balanced",          # same 6:1 weighting used in tuning
        random_state=config.RANDOM_STATE,
    )
    model.fit(train[FEATURES], train[TARGET])
    return model, train


@st.cache_resource  # computed once
def reference_risks():
    """Out-of-fold risk scores for the training pairs: each pair is scored by a model
    that never saw that patient, so comparisons against them are fair."""
    model, train = train_model()
    cv = PredefinedSplit(train["cv_fold"])
    return cross_val_predict(model, train[FEATURES], train[TARGET],
                             cv=cv, method="predict_proba")[:, 1]


@st.cache_resource  # computed once
def screening_threshold():
    """Cut-off chosen on the training out-of-fold risks with Youden's J (best
    sensitivity + specificity), the same rule as src/models/final_evaluation.py."""
    _, train = train_model()
    fpr, tpr, thresholds = roc_curve(train[TARGET], reference_risks())
    finite = np.isfinite(thresholds)
    return float(thresholds[finite][np.argmax((tpr - fpr)[finite])])


@st.cache_resource  # computed once
def baseline_recall():
    """Training out-of-fold recall at the screening cut-off (for the recall alert)."""
    _, train = train_model()
    y = train[TARGET].to_numpy()
    flagged = reference_risks() >= screening_threshold()
    return float((flagged & (y == 1)).sum() / max((y == 1).sum(), 1))


@st.cache_resource  # computed once
def anomaly_detector():
    """Isolation forest fit on the training patients, used to flag unusual new rows."""
    _, train = train_model()
    return AnomalyDetector(FEATURES, random_state=config.RANDOM_STATE).fit(train)


def predict_risk(rows: pd.DataFrame) -> np.ndarray:
    model, _ = train_model()
    return model.predict_proba(rows[FEATURES])[:, 1]


# ------------------------------------------------------------------ data intake
@st.cache_resource
def get_store() -> IntakeStore:
    return IntakeStore(DB_PATH, FEATURES, TARGET)


def process_batch(raw: pd.DataFrame, origin: str, filename: str, uploaded_by: str):
    """Validate new rows, score the ones that passed, and save everything.

    Used by every way data enters the app (CSV upload, folder intake, results saved
    from the demo), so all data goes through the same checks.
    Returns (batch_id, validated rows with a 'row_uid' and 'risk' column).
    """
    _, train = train_model()
    store = get_store()
    validated = validate_batch(raw, FEATURES, reference=train, history=store.history(),
                               detector=anomaly_detector(),
                               allowed_sources=app_settings()["allowed_sources"])
    usable = validated["validation_status"] != "rejected"
    risks = pd.Series(np.nan, index=validated.index)
    if usable.any():
        risks[usable] = predict_risk(validated.loc[usable])
    validated["risk"] = risks
    batch_id = store.add_batch(validated, risks.to_numpy(), uploaded_by, origin, filename)
    validated["row_uid"] = [f"{batch_id}-{i}" for i in range(len(validated))]
    return batch_id, validated
