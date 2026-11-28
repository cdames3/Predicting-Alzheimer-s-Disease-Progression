"""Compare strategies for the imbalanced target (14% declines) on the tabular models.

Strategies, all applied inside the training part of every fold only (an
``imblearn`` pipeline resamples during ``fit`` and never touches the
validation fold, so no copy of a validation patient leaks into training):

    none           no correction
    class_weight   weight the declined class by the stable/declined ratio (~6:1)
    random_over    duplicate declined pairs until the classes are balanced
    smote          SMOTE-NC: synthesize new declined pairs between neighbors
                   (binary features are treated as categorical)
    random_under   drop stable pairs until the classes are balanced

Every model is a pipeline ``StandardScaler -> sampler -> classifier``.
Scaling comes first so SMOTE's nearest neighbors are not dominated by
large-valued features such as eTIV.

Protocol: **repeated** patient-grouped stratified 5-fold CV on the training
patients (5 repeats with different patient shuffles = 25 fits per model and
strategy). Repeating the CV gives a mean and a standard deviation, so small
differences can be told apart from noise. The hyperparameters are the tuned
ones from ``reports/03_modeling/tuning_results.csv``; the nested CV
(``src.models.nested_cv``) tunes the strategy together with them.

Outputs:
    reports/03_modeling/imbalance_results.csv
    reports/03_modeling/figures/20_imbalance_strategies.png

Usage:
    python -m src.models.imbalance
    python -m src.models.imbalance --repeats 10 --wandb offline
"""

import argparse
import ast

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import optuna
import pandas as pd
from imblearn.over_sampling import SMOTENC, RandomOverSampler
from imblearn.pipeline import Pipeline
from imblearn.under_sampling import RandomUnderSampler
from sklearn.base import clone
from sklearn.metrics import (average_precision_score, brier_score_loss, f1_score,
                             precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler

from src import config
from src.models.tune import MODEL_SPACES

STRATEGIES = ["none", "class_weight", "random_over", "smote", "random_under"]
FEATURES = config.MODEL_METADATA_FEATURES
# Binary inputs: SMOTE-NC copies them from a neighbor instead of interpolating.
CATEGORICAL = ["sex_male", "ses_imputed", "has_prev_visit"]

RESULTS_CSV = config.MODELING_DIR / "imbalance_results.csv"
FIGURE = config.MODELING_FIGURES / "20_imbalance_strategies.png"


def make_sampler(strategy: str, features: list[str], seed: int = config.RANDOM_STATE):
    """The resampling step for ``strategy`` (None when nothing is resampled)."""
    if strategy == "random_over":
        return RandomOverSampler(random_state=seed)
    if strategy == "random_under":
        return RandomUnderSampler(random_state=seed)
    if strategy == "smote":
        categorical = [features.index(c) for c in CATEGORICAL if c in features]
        return SMOTENC(categorical_features=categorical, k_neighbors=5, random_state=seed)
    return None


def build_pipeline(model_name: str, params_or_trial, strategy: str,
                   features: list[str] = FEATURES) -> Pipeline:
    """``StandardScaler -> sampler -> classifier`` for one model and strategy.

    ``params_or_trial`` is either a dict of tuned hyperparameters or an
    Optuna trial; the search spaces of ``src.models.tune`` are reused, so the
    classifiers are built exactly as during tuning. Class weights are only
    kept for the ``class_weight`` strategy.
    """
    trial = (params_or_trial if isinstance(params_or_trial, optuna.trial.BaseTrial)
             else optuna.trial.FixedTrial(params_or_trial))
    estimator = MODEL_SPACES[model_name](trial)
    classifier = estimator.steps[-1][1] if hasattr(estimator, "steps") else estimator
    classifier.set_params(class_weight="balanced" if strategy == "class_weight" else None)
    sampler = make_sampler(strategy, features)
    steps = [("scale", StandardScaler())]
    if sampler is not None:
        steps.append(("sample", sampler))
    steps.append(("model", classifier))
    return Pipeline(steps)


def grouped_folds(df: pd.DataFrame, seed: int, n_splits: int = config.N_CV_FOLDS):
    """Patient-grouped, stratified folds of ``df`` for one shuffle seed."""
    cv = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    return list(cv.split(df, df[config.TARGET_COLUMN], df["subject_id"]))


def oof_predictions(pipeline: Pipeline, df: pd.DataFrame, folds, features=FEATURES) -> np.ndarray:
    """Out-of-fold predicted risks for one set of folds."""
    X, y = df[features], df[config.TARGET_COLUMN].to_numpy()
    probs = np.zeros(len(df))
    for train_idx, val_idx in folds:
        fitted = clone(pipeline).fit(X.iloc[train_idx], y[train_idx])
        probs[val_idx] = fitted.predict_proba(X.iloc[val_idx])[:, 1]
    return probs


def scores(y: np.ndarray, probs: np.ndarray) -> dict:
    """Ranking metrics plus thresholded metrics at 0.5 and the Brier score."""
    preds = (probs >= 0.5).astype(int)
    return {"roc_auc": roc_auc_score(y, probs), "pr_auc": average_precision_score(y, probs),
            "recall": recall_score(y, preds, zero_division=0),
            "precision": precision_score(y, preds, zero_division=0),
            "f1": f1_score(y, preds, zero_division=0), "brier": brier_score_loss(y, probs)}


def tuned_params() -> dict[str, dict]:
    """Best metadata-only hyperparameters per model from the tuning step."""
    tuned = pd.read_csv(config.TUNING_RESULTS_CSV).query("feature_set == 'metadata-only'")
    return {row.model: ast.literal_eval(row.best_params) for row in tuned.itertuples()}


def run(repeats: int) -> pd.DataFrame:
    """Score every (model, strategy) pair with repeated grouped CV."""
    train = pd.read_csv(config.ML_READY_CSV).query("split == 'train'").reset_index(drop=True)
    y = train[config.TARGET_COLUMN].to_numpy()
    fold_sets = [grouped_folds(train, seed) for seed in range(repeats)]
    rows = []
    for model_name, params in tuned_params().items():
        for strategy in STRATEGIES:
            pipeline = build_pipeline(model_name, params, strategy)
            per_repeat = [scores(y, oof_predictions(pipeline, train, folds))
                          for folds in fold_sets]
            frame = pd.DataFrame(per_repeat)
            row = {"model": model_name, "strategy": strategy, "repeats": repeats}
            for metric in frame.columns:
                row[f"{metric}_mean"] = frame[metric].mean()
                row[f"{metric}_sd"] = frame[metric].std(ddof=1)
            rows.append(row)
            print(f"{model_name:<20} {strategy:<13} ROC-AUC {row['roc_auc_mean']:.3f} "
                  f"± {row['roc_auc_sd']:.3f}  recall@0.5 {row['recall_mean']:.2f}  "
                  f"Brier {row['brier_mean']:.3f}")
    return pd.DataFrame(rows)


def plot(results: pd.DataFrame) -> None:
    """ROC-AUC (mean ± SD over repeats) per strategy, one group per model."""
    models = results["model"].unique()
    width = 0.8 / len(STRATEGIES)
    fig, ax = plt.subplots(figsize=(10, 4.5))
    for i, strategy in enumerate(STRATEGIES):
        part = results.set_index("model").loc[models].query("strategy == @strategy")
        x = np.arange(len(models)) + (i - (len(STRATEGIES) - 1) / 2) * width
        ax.bar(x, part["roc_auc_mean"], width, yerr=part["roc_auc_sd"], capsize=2,
               label=strategy.replace("_", " "))
    ax.axhline(0.5, color="gray", linestyle="--", linewidth=1)
    ax.set_xticks(np.arange(len(models)), [m.replace("_", " ") for m in models])
    ax.set_ylim(0.4, max(0.8, results["roc_auc_mean"].max() + 0.08))
    ax.set_ylabel("ROC-AUC (repeated grouped CV, mean ± SD)")
    ax.set_title("Imbalance strategies, metadata-only models (training patients)")
    ax.legend(ncol=len(STRATEGIES), fontsize=8, loc="upper left")
    fig.tight_layout()
    config.MODELING_FIGURES.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURE, dpi=150)
    plt.close(fig)


def main() -> None:
    """Run the comparison, save the table and figure, optionally log to W&B."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--wandb", choices=["online", "offline", "disabled"], default="offline")
    args = parser.parse_args()

    results = run(args.repeats)
    results.round(4).to_csv(RESULTS_CSV, index=False)
    plot(results)
    best = results.sort_values("roc_auc_mean", ascending=False).iloc[0]
    print(f"\nBest: {best['model']} + {best['strategy']} "
          f"(ROC-AUC {best['roc_auc_mean']:.3f} ± {best['roc_auc_sd']:.3f})")
    print(f"Saved {RESULTS_CSV} and {FIGURE.name}")

    if args.wandb != "disabled":
        import wandb
        run_ = wandb.init(entity=config.WANDB_ENTITY, project=config.WANDB_PROJECT,
                          name="imbalance strategies", group="imbalance",
                          config={"repeats": args.repeats, "strategies": STRATEGIES},
                          mode=args.wandb, dir=config.PROJECT_ROOT)
        run_.log({"imbalance_results": wandb.Table(dataframe=results.round(4))})
        run_.finish()


if __name__ == "__main__":
    main()
