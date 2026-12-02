"""Untuned baseline models (Model 2: metadata-only, plus tabular MRI measures).

Script version of ``notebooks/02_baseline_models.ipynb``. Every model is
scored with the shared function ``src.models.evaluate.evaluate_model``:
patient-grouped 5-fold cross-validation on the training patients only,
metrics on the pooled out-of-fold predictions. The test set is not touched.

Feature sets:
    metadata-only           demographics, MMSE, CDR, CSV brain volumes, visit
                            timing and change features (``asf`` is dropped: it
                            is computed from ``etiv``, r = -0.99)
    mri-measures (tabular)  brain-volume measures only; a simple imaging
                            baseline that the CNN should beat
    combined                metadata + the MRI scan measure from the raw scans

Outputs:
    reports/03_modeling/baseline_results.csv
    reports/03_modeling/figures/15_baseline_comparison.png
    reports/03_modeling/figures/15b_baseline_confusion_matrix.png

Usage:
    python -m src.models.baselines
    python -m src.models.baselines --wandb online   # also log to the team project
"""

import argparse

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import ConfusionMatrixDisplay
from sklearn.model_selection import PredefinedSplit, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src import config
from src.models.evaluate import evaluate_model

BASELINE_RESULTS_CSV = config.BASELINE_RESULTS_CSV
COMPARISON_FIGURE = config.MODELING_FIGURES / "15_baseline_comparison.png"
CONFUSION_FIGURE = config.MODELING_FIGURES / "15b_baseline_confusion_matrix.png"

FEATURE_SETS = {
    "metadata-only": config.MODEL_METADATA_FEATURES,
    "mri-measures (tabular)": ["etiv", "nwbv", "nwbv_change_prev", "nwbv_rate_prev",
                               "mri_csf_proxy"],
    "combined": config.MODEL_METADATA_FEATURES + config.MRI_SCAN_FEATURES,
}


def build_models() -> dict:
    """The baseline models from the project plan, plus the dummy floor.

    ``class_weight="balanced"`` weights the rare declined class (14%) about
    6:1, so missing a decline costs more than a false alarm.
    """
    return {
        # Floor: always predicts the prior ("stable"); every model must beat it.
        "dummy": DummyClassifier(strategy="prior"),
        "logistic_regression": make_pipeline(
            StandardScaler(),
            LogisticRegression(class_weight="balanced", max_iter=1000)),
        # min_samples_leaf=5 keeps trees from memorizing single patients.
        "random_forest": RandomForestClassifier(
            n_estimators=300, min_samples_leaf=5, class_weight="balanced",
            random_state=config.RANDOM_STATE),
        # Shallow trees (depth 3) to limit overfitting on 178 pairs.
        "gradient_boosting": HistGradientBoostingClassifier(
            max_depth=3, class_weight="balanced", random_state=config.RANDOM_STATE),
    }


def run_baselines(wandb_mode: str = "disabled") -> pd.DataFrame:
    """Score every (feature set, model) pair; optionally log each run to W&B."""
    rows = []
    for set_name, features in FEATURE_SETS.items():
        for model_name, model in build_models().items():
            scores = evaluate_model(model, features)
            rows.append({"feature_set": set_name, "model": model_name, **scores})
            if wandb_mode != "disabled":
                import wandb
                run = wandb.init(entity=config.WANDB_ENTITY, project=config.WANDB_PROJECT,
                                 name=f"{model_name} | {set_name}", group="baselines",
                                 config={"model": model_name, "feature_set": set_name},
                                 mode=wandb_mode, dir=config.PROJECT_ROOT, reinit=True)
                run.log(scores)
                run.finish()
    return pd.DataFrame(rows).round(3)


def plot_comparison(results: pd.DataFrame) -> None:
    """Grouped bar chart of ROC-AUC by feature set, with chance at 0.5."""
    ax = results.pivot(index="feature_set", columns="model", values="roc_auc").plot.barh(
        figsize=(8, 4))
    ax.axvline(0.5, color="gray", linestyle="--", label="chance")
    ax.set_xlabel("ROC-AUC (patient-grouped 5-fold CV)")
    ax.set_title("Baseline models by feature set")
    ax.legend(loc="lower right")
    plt.tight_layout()
    plt.savefig(COMPARISON_FIGURE, dpi=150)
    plt.close()


def error_analysis(results: pd.DataFrame) -> pd.DataFrame:
    """Confusion matrix of the best baseline and the declines it ranked lowest."""
    train = pd.read_csv(config.ML_READY_CSV).query("split == 'train'")
    best = results[results["model"] != "dummy"].sort_values("roc_auc", ascending=False).iloc[0]
    features = FEATURE_SETS[best["feature_set"]]
    probs = cross_val_predict(build_models()[best["model"]], train[features],
                              train[config.TARGET_COLUMN],
                              cv=PredefinedSplit(train["cv_fold"]), method="predict_proba")[:, 1]
    ConfusionMatrixDisplay.from_predictions(
        train[config.TARGET_COLUMN], (probs >= 0.5).astype(int),
        display_labels=["stable", "declined"])
    plt.title(f"Best baseline: {best['model']} | {best['feature_set']}\n"
              f"(out-of-fold, threshold 0.5)")
    plt.tight_layout()
    plt.savefig(CONFUSION_FIGURE, dpi=150)
    plt.close()

    print(f"Best baseline: {best['model']} on {best['feature_set']} "
          f"(ROC-AUC {best['roc_auc']})")
    missed = train.assign(predicted_risk=probs.round(2)).query("declined == 1")
    return missed.sort_values("predicted_risk")[
        ["subject_id", "cdr", "mmse", "age", "predicted_risk"]].head(10)


def main() -> None:
    """Run the baselines, save the table and figures, print the results."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--wandb", choices=["online", "offline", "disabled"], default="disabled")
    args = parser.parse_args()

    train = pd.read_csv(config.ML_READY_CSV).query("split == 'train'")
    print(f"Training pairs: {len(train)} from {train['subject_id'].nunique()} patients; "
          f"declined: {train[config.TARGET_COLUMN].sum()} ({train[config.TARGET_COLUMN].mean():.1%})")

    results = run_baselines(args.wandb)
    config.MODELING_FIGURES.mkdir(parents=True, exist_ok=True)
    results.to_csv(BASELINE_RESULTS_CSV, index=False)
    plot_comparison(results)
    print(results.to_string(index=False))

    print("\nDeclined patients with the lowest predicted risk (missed cases):")
    print(error_analysis(results).to_string(index=False))
    print(f"\nSaved {BASELINE_RESULTS_CSV}, {COMPARISON_FIGURE.name}, {CONFUSION_FIGURE.name}")


if __name__ == "__main__":
    main()
