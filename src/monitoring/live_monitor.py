"""Live monitoring for new data arriving through the Streamlit app.

Runs the six checks of the monitoring table (report Table 9 / slide 21) on the data
received so far. The statistics come from src/monitoring/drift.py (same PSI, same
permutation noise threshold, same KS and binomial tests, same thresholds), so the
app and the offline report always agree. This module only adds what a live setting
needs on top:

* data quality restricted to the model's inputs (new visits carry no MRI QC columns)
* "waiting" states: drift needs a minimum batch size, and performance, calibration
  and fairness need outcomes, which arrive one to two years after the visit
* a separate calibration check (Brier vs. predicting the base rate) and the
  "recall below baseline" rule from Table 9

    data quality   missing or out-of-range values            runs as soon as data arrives
    feature drift  PSI beyond noise, or KS p < 0.01          runs from 20 rows
    label drift    decline rate vs. training (binomial test) needs outcomes
    performance    ROC-AUC < 0.60 or recall below baseline   needs outcomes
    calibration    Brier worse than the base rate            needs outcomes
    fairness       ROC-AUC gap > 0.10 (sex, age band)        needs outcomes
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import brier_score_loss

from src.monitoring import drift

MIN_ROWS_FOR_DRIFT = 20             # PSI on fewer rows is mostly noise
MIN_LABELED_FOR_PERFORMANCE = 20

THRESHOLDS = {
    "psi_warn": drift.PSI_WARN, "psi_alert": drift.PSI_ALERT,
    "psi_null_quantile": drift.PSI_NULL_QUANTILE, "ks_alpha": drift.KS_ALPHA,
    "min_roc_auc": drift.MIN_ROC_AUC, "max_subgroup_auc_gap": drift.MAX_SUBGROUP_AUC_GAP,
    "min_rows_for_drift": MIN_ROWS_FOR_DRIFT,
    "min_labeled_for_performance": MIN_LABELED_FOR_PERFORMANCE,
}

# What to do when a check raises an alert (report Section 5.4, monitoring process)
ACTIONS = {
    "data_quality": "Do not score this data until the source fixes it.",
    "feature_drift": "Model owner reviews the drifted inputs; harmonize them if the cause "
                     "is known (e.g. different MRI software), otherwise plan retraining.",
    "label_drift": "The population changed; recalibrate the risk scores.",
    "performance": "Retrain on the new data and re-run the evaluation before updating the app.",
    "calibration": "Recalibrate (Platt scaling or isotonic regression).",
    "fairness": "Investigate the weaker subgroup before further use; retrain if it persists.",
}


def attach_labels(batch: pd.DataFrame, target: str) -> pd.DataFrame:
    """Use the target column if present; otherwise derive it from ``cdr_next``.

    Rows without an outcome yet keep NaN: they count for drift but not performance.
    """
    df = batch.copy()
    if target in df.columns:
        df[target] = pd.to_numeric(df[target], errors="coerce")
    elif "cdr_next" in df.columns:
        nxt = pd.to_numeric(df["cdr_next"], errors="coerce")
        df[target] = np.where(nxt.notna(), (nxt > df["cdr"]).astype(float), np.nan)
    else:
        df[target] = np.nan
    return df


def live_data_quality(batch: pd.DataFrame, features: list[str]) -> dict:
    """drift.data_quality expects MRI QC columns that new visits do not have, so
    this version checks only the model inputs, with the same ranges."""
    missing_columns = [c for c in features if c not in batch.columns]
    present = [c for c in features if c in batch.columns]
    out_of_range = {c: int((~batch[c].between(*drift.VALID_RANGES[c])).sum())
                    for c in drift.VALID_RANGES if c in batch.columns}
    report = {
        "rows": int(len(batch)),
        "patients": int(batch["subject_id"].nunique()) if "subject_id" in batch else None,
        "missing_columns": missing_columns,
        "missing_values": {c: int(n) for c, n in batch[present].isna().sum().items() if n},
        "out_of_range": {c: n for c, n in out_of_range.items() if n},
    }
    report["status"] = ("alert" if missing_columns or report["missing_values"]
                        or report["out_of_range"] else "ok")
    return report


def _waiting(have: int, need: int, what: str) -> dict:
    return {"status": "waiting", "have": have, "need": need, "note": f"needs {need}+ {what}"}


def run_monitoring(reference: pd.DataFrame, batch: pd.DataFrame, features: list[str],
                   target: str, model=None, threshold: float = 0.5,
                   recall_baseline: float | None = None, scope: str = "live") -> dict:
    """Run all six checks on ``batch`` against the training ``reference``."""
    batch = attach_labels(batch, target).reset_index(drop=True)
    labeled = batch[target].notna()
    checks: dict[str, dict] = {}

    checks["data_quality"] = live_data_quality(batch, features)

    if len(batch) >= MIN_ROWS_FOR_DRIFT:
        table = drift.feature_drift(reference, batch, features)
        counts = table["status"].value_counts()
        checks["feature_drift"] = {
            "summary": {k: int(counts.get(k, 0)) for k in ("ok", "warn", "alert")},
            "features": table.to_dict(orient="records"),
            "status": ("alert" if counts.get("alert", 0) else
                       "warn" if counts.get("warn", 0) else "ok"),
        }
    else:
        checks["feature_drift"] = _waiting(len(batch), MIN_ROWS_FOR_DRIFT, "rows")

    n_lab = int(labeled.sum())
    if n_lab >= MIN_LABELED_FOR_PERFORMANCE:
        checks["label_drift"] = drift.label_drift(batch.loc[labeled, target],
                                                  float(reference[target].mean()))
    else:
        checks["label_drift"] = _waiting(n_lab, MIN_LABELED_FOR_PERFORMANCE, "rows with outcomes")

    if model is not None:
        checks.update(_outcome_checks(batch[labeled], model, features, target, threshold,
                                      float(reference[target].mean()), recall_baseline))

    statuses = {name: c["status"] for name, c in checks.items()}
    return {
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "reference": {"split": "train", "rows": int(len(reference))},
        "batch": {"scope": scope, "rows": int(len(batch)), "labeled_rows": n_lab},
        "thresholds": THRESHOLDS,
        "checks": checks,
        "overall_status": ("alert" if "alert" in statuses.values() else
                           "warn" if "warn" in statuses.values() else "ok"),
        "alerts": [n for n, s in statuses.items() if s == "alert"],
        "actions": {n: ACTIONS[n] for n, s in statuses.items() if s == "alert"},
    }


def _outcome_checks(labeled: pd.DataFrame, model, features, target, threshold,
                    base_rate, recall_baseline) -> dict:
    """Performance, calibration and fairness, once enough outcomes are known."""
    n = len(labeled)
    y = labeled[target].to_numpy(dtype=int)
    if n < MIN_LABELED_FOR_PERFORMANCE or len(np.unique(y)) < 2:
        w = _waiting(n, MIN_LABELED_FOR_PERFORMANCE, "rows with outcomes, both declined and stable")
        return {"performance": w, "calibration": dict(w), "fairness": dict(w)}

    probs = model.predict_proba(labeled[features])[:, 1]
    groups = pd.DataFrame({"sex": labeled["sex_male"].map({1: "male", 0: "female"}).to_numpy(),
                           "age_band": drift.age_band(labeled["age"]).to_numpy()})
    perf = drift.model_performance(y, probs, groups, threshold=threshold)

    low_auc = perf["roc_auc"] < drift.MIN_ROC_AUC
    low_recall = recall_baseline is not None and perf["recall"] < recall_baseline
    performance = {k: perf[k] for k in ("roc_auc", "pr_auc", "recall", "predicted_positive_rate",
                                        "observed_positive_rate")}
    performance.update({"labeled_rows": n, "cutoff": round(threshold, 3),
                        "recall_baseline": recall_baseline,
                        "status": "alert" if low_auc or low_recall else "ok"})

    brier = float(brier_score_loss(y, probs))
    base_brier = float(np.mean((y - base_rate) ** 2))
    calibration = {"brier": round(brier, 4), "base_rate_brier": round(base_brier, 4),
                   "table": perf["calibration"],
                   "status": "alert" if brier > base_brier else "ok"}

    gap = perf["max_subgroup_auc_gap"]
    fairness = {"subgroups": perf["subgroups"], "max_gap": gap,
                "status": ("waiting" if gap is None else
                           "alert" if gap > drift.MAX_SUBGROUP_AUC_GAP else "ok")}
    return {"performance": performance, "calibration": calibration, "fairness": fairness}


def save_report(report: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2, default=str) + "\n")
