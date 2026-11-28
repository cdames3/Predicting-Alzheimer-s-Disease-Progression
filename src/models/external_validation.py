"""External validation and monitoring of the locked clinical-data model on OASIS-3.

The models are trained on the OASIS-2 training patients exactly as in
``src.models.final_evaluation`` (tuned hyperparameters, no refit on OASIS-3,
no threshold change) and scored once on OASIS-3, a different cohort that no
step has used. Only models that need no OASIS-2-specific input are scored:
the metadata-only models (the CNNs and the ``mri_csf_proxy`` feature need
the raw OASIS-2 scans).

Two versions of OASIS-3 are scored (see ``src.data.make_oasis3_dataset``):
``raw`` (FreeSurfer eTIV / nWBV as computed) and ``harmonized`` (eTIV and
nWBV rescaled to the OASIS-2 training mean and SD, without labels).

Reported, per model and version:
* ROC-AUC (primary) and PR-AUC with 95% participant-level bootstrap CIs,
  Brier score vs. the base-rate Brier, recall / precision / share flagged at
  0.5 and at the Youden threshold chosen on the OASIS-2 training folds.
* For the selected model: ROC-AUC by sex, age band and CDR at visit t, a
  5-bin calibration table, label drift (decline rate vs. OASIS-2), and
  feature drift (PSI with permutation threshold, KS test) of every input.

Outputs (aggregates only; per-participant predictions stay in data/interim/
under the OASIS-3 data-use terms):
    reports/04_evaluation/external_oasis3_results.csv
    reports/04_evaluation/external_oasis3_drift.csv
    reports/04_evaluation/external_oasis3_report.json
    reports/04_evaluation/figures/21_external_oasis3.png

Usage:
    python -m src.data.make_oasis3_dataset     # once, after downloading OASIS-3
    python -m src.models.external_validation
"""

import json
from datetime import datetime, timezone

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import (average_precision_score, brier_score_loss, precision_score,
                             recall_score, roc_auc_score, roc_curve)
from sklearn.model_selection import PredefinedSplit, cross_val_predict

from src import config
from src.data.make_oasis3_dataset import OASIS3_PAIRS, OASIS3_PAIRS_HARMONIZED
from src.models.final_evaluation import (SELECTED_MODEL, patient_bootstrap,
                                         tuned_tabular_models, youden_threshold)
from src.monitoring.drift import (VALID_RANGES, calibration_table, feature_drift, label_drift,
                                  model_performance)

RESULTS_CSV = config.EVALUATION_DIR / "external_oasis3_results.csv"
DRIFT_CSV = config.EVALUATION_DIR / "external_oasis3_drift.csv"
REPORT_JSON = config.EVALUATION_DIR / "external_oasis3_report.json"
PREDICTIONS_CSV = config.INTERIM_DIR / "oasis3_predictions.csv"
FIGURE = config.EVALUATION_FIGURES / "21_external_oasis3.png"
FEATURES = config.MODEL_METADATA_FEATURES


def locked_models(train: pd.DataFrame) -> dict[str, dict]:
    """Fit the metadata-only tuned models on OASIS-2 training; Youden thresholds from OOF."""
    y = train[config.TARGET_COLUMN].to_numpy()
    out = {}
    for name, (estimator, features) in tuned_tabular_models().items():
        if features != FEATURES:
            continue  # the combined models need mri_csf_proxy (OASIS-2 raw scans only)
        oof = cross_val_predict(clone(estimator), train[features], y,
                                cv=PredefinedSplit(train["cv_fold"]), method="predict_proba")[:, 1]
        out[name] = {"model": clone(estimator).fit(train[features], y),
                     "threshold": youden_threshold(y, oof),
                     "cv_roc_auc": roc_auc_score(y, oof)}
    return out


def score(name: str, version: str, y: np.ndarray, probs: np.ndarray, threshold: float,
          cv_auc: float, boot: pd.DataFrame) -> dict:
    """All metrics of one model on one OASIS-3 version."""
    b = boot[boot["model"] == name]
    at_t, at_half = probs >= threshold, probs >= 0.5
    return {"model": name, "version": version, "selected": name == SELECTED_MODEL,
            "oasis2_cv_roc_auc": cv_auc, "roc_auc": roc_auc_score(y, probs),
            "roc_auc_ci_low": b["roc_auc"].quantile(0.025),
            "roc_auc_ci_high": b["roc_auc"].quantile(0.975),
            "pr_auc": average_precision_score(y, probs),
            "pr_auc_ci_low": b["pr_auc"].quantile(0.025),
            "pr_auc_ci_high": b["pr_auc"].quantile(0.975),
            "brier": brier_score_loss(y, probs),
            "brier_base_rate": brier_score_loss(y, np.full(len(y), y.mean())),
            "youden_threshold": threshold,
            "recall@youden": recall_score(y, at_t, zero_division=0),
            "precision@youden": precision_score(y, at_t, zero_division=0),
            "flagged_share@youden": at_t.mean(),
            "recall@0.5": recall_score(y, at_half, zero_division=0),
            "precision@0.5": precision_score(y, at_half, zero_division=0),
            "flagged_share@0.5": at_half.mean()}


def quality(batch: pd.DataFrame) -> dict:
    """Missing and out-of-range values of the model inputs."""
    out_of_range = {c: int((~batch[c].between(*VALID_RANGES[c])).sum())
                    for c in VALID_RANGES if c in batch}
    report = {"rows": int(len(batch)), "participants": int(batch["subject_id"].nunique()),
              "missing_values": {c: int(n) for c, n in batch[FEATURES].isna().sum().items() if n},
              "out_of_range": {c: n for c, n in out_of_range.items() if n}}
    report["status"] = "alert" if report["missing_values"] or report["out_of_range"] else "ok"
    return report


def subgroups(batch: pd.DataFrame) -> pd.DataFrame:
    """Sex, age band and CDR at visit t, for the subgroup ROC-AUCs."""
    return pd.DataFrame({
        "sex": batch["sex_male"].map({1: "male", 0: "female"}),
        "age_band": pd.cut(batch["age"], [0, 70, 80, 200], right=False,
                           labels=["<70", "70-79", "80+"]).astype(str),
        "cdr_at_t": batch["cdr"].map(lambda c: "CDR 0" if c == 0 else "CDR >= 0.5")})


def plot(curves: dict, results: pd.DataFrame, calibration: dict) -> None:
    """ROC curves (raw vs. harmonized) and calibration of the selected model."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    for (version, (y, probs)), color in zip(curves.items(), ["#2a78d6", "#eb6834"]):
        auc = results.query("selected and version == @version")["roc_auc"].iloc[0]
        fpr, tpr, _ = roc_curve(y, probs)
        axes[0].plot(fpr, tpr, color=color, label=f"{version} (AUC {auc:.2f})")
    axes[0].plot([0, 1], [0, 1], "--", color="gray")
    axes[0].set_xlabel("false positive rate")
    axes[0].set_ylabel("true positive rate")
    axes[0].legend(fontsize=8, loc="lower right")
    axes[0].set_title("Locked OASIS-2 model on OASIS-3 (external)")
    for (version, table), color in zip(calibration.items(), ["#2a78d6", "#eb6834"]):
        t = pd.DataFrame(table)
        axes[1].plot(t["mean_predicted"], t["observed_rate"], "o-", color=color, label=version)
    axes[1].plot([0, 1], [0, 1], "--", color="gray", label="perfect calibration")
    axes[1].set_xlabel("mean predicted risk (5 bins)")
    axes[1].set_ylabel("observed decline rate")
    axes[1].set_title("Calibration on OASIS-3")
    axes[1].legend(fontsize=8)
    fig.tight_layout()
    config.EVALUATION_FIGURES.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURE, dpi=150)
    plt.close(fig)


def main() -> None:
    """Score the locked models on both OASIS-3 versions; save results and monitoring."""
    for path in (OASIS3_PAIRS, OASIS3_PAIRS_HARMONIZED):
        if not path.exists():
            raise FileNotFoundError(f"{path} missing: run `python -m src.data.make_oasis3_dataset`.")
    oasis2 = pd.read_csv(config.ML_READY_CSV)
    train = oasis2.query("split == 'train'").reset_index(drop=True)
    models = locked_models(train)

    rows, curves, calibration, monitoring, predictions = [], {}, {}, {}, None
    for version, path in [("raw", OASIS3_PAIRS), ("harmonized", OASIS3_PAIRS_HARMONIZED)]:
        batch = pd.read_csv(path)
        y = batch[config.TARGET_COLUMN].to_numpy()
        probs = {name: m["model"].predict_proba(batch[FEATURES])[:, 1]
                 for name, m in models.items()}
        boot = patient_bootstrap(y, probs, batch["subject_id"].to_numpy())
        for name, m in models.items():
            rows.append(score(name, version, y, probs[name], m["threshold"],
                              m["cv_roc_auc"], boot))
        selected = probs[SELECTED_MODEL]
        curves[version] = (y, selected)
        calibration[version] = calibration_table(y, selected)
        perf = model_performance(y, selected, subgroups(batch))
        drift = feature_drift(train, batch, FEATURES)
        monitoring[version] = {"data_quality": quality(batch),
                               "label_drift": label_drift(y, train[config.TARGET_COLUMN].mean()),
                               "model_performance": perf,
                               "drift_summary": drift["status"].value_counts().to_dict()}
        drift.insert(0, "version", version)
        drift.to_csv(DRIFT_CSV, index=False, mode="w" if version == "raw" else "a",
                     header=version == "raw")
        if predictions is None:
            predictions = batch[["subject_id", "mri_id", config.TARGET_COLUMN]].copy()
        predictions[f"risk_{version}"] = selected.round(4)

    results = pd.DataFrame(rows).sort_values(["version", "roc_auc"], ascending=[False, False])
    results.round(4).to_csv(RESULTS_CSV, index=False)
    predictions.to_csv(PREDICTIONS_CSV, index=False)
    first = pd.read_csv(OASIS3_PAIRS)
    report = {"created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
              "cohort": {"pairs": int(len(first)), "participants": int(first["subject_id"].nunique()),
                         "declines": int(first[config.TARGET_COLUMN].sum())},
              "selected_model": SELECTED_MODEL, "monitoring": monitoring}
    REPORT_JSON.write_text(json.dumps(report, indent=2, default=float) + "\n")
    plot(curves, results, calibration)

    pd.set_option("display.width", 200)
    print(f"OASIS-3: {len(first)} pairs, {first['subject_id'].nunique()} participants, "
          f"{first[config.TARGET_COLUMN].sum()} declines ({first[config.TARGET_COLUMN].mean():.1%})")
    print(results[["version", "model", "oasis2_cv_roc_auc", "roc_auc", "roc_auc_ci_low",
                   "roc_auc_ci_high", "pr_auc", "brier", "brier_base_rate", "recall@youden",
                   "precision@youden", "flagged_share@youden"]].round(3).to_string(index=False))
    for version, mon in monitoring.items():
        perf = mon["model_performance"]
        print(f"\n[{version}] subgroups {perf['subgroups']}; label drift {mon['label_drift']}; "
              f"feature drift {mon['drift_summary']}; quality {mon['data_quality']['status']}")
    print(f"\nSaved {RESULTS_CSV.name}, {DRIFT_CSV.name}, {REPORT_JSON.name}, {FIGURE.name}")


if __name__ == "__main__":
    main()
