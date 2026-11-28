"""Nested, patient-grouped cross-validation of the full modeling protocol on all 150 patients.

Why: the held-out test set has only 6 declines, so its ROC-AUC has a very
wide confidence interval. Nested CV simulates "unseen patients" five times
and scores the *whole protocol* (tuning + model choice + refit), so every
one of the 31 declines is predicted once by a model that never saw that
patient.

Protocol, for each of 5 outer folds (stratified, grouped by patient):
    1. Outer-train patients only: Optuna (TPE, ``--trials`` per model) tunes
       each model family on an inner patient-grouped 5-fold CV. The search
       space is the model's hyperparameters from ``src.models.tune`` **plus
       the imbalance strategy** (none, class weights, random over-sampling,
       SMOTE-NC, random under-sampling; see ``src.models.imbalance``).
    2. The protocol picks the family with the best inner ROC-AUC, and a
       decision threshold (Youden's J) from the inner out-of-fold risks.
    3. Refit on all outer-train patients; predict the outer-test patients.
The outer predictions are pooled and scored once, with 95% patient-level
bootstrap confidence intervals. Each family is also scored on its own
(as if it had been chosen), to compare the families.

This is a protocol estimate, complementary to ``src.models.final_evaluation``
(the locked one-time test of the models selected on the training patients).
SES was imputed with training-split statistics when the dataset was built;
it affects 19 visits and does not use the target.

Outputs:
    reports/04_evaluation/nested_cv_results.csv       pooled metrics per family + the protocol
    reports/04_evaluation/nested_cv_folds.csv         per outer fold: chosen settings and scores
    reports/04_evaluation/nested_cv_predictions.csv   outer-fold risk of every visit pair
    reports/04_evaluation/figures/19_nested_cv.png

Usage:
    python -m src.models.nested_cv               # 30 trials per model and fold (~15 min)
    python -m src.models.nested_cv --trials 10   # quicker
"""

import argparse
import time

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import optuna
import pandas as pd
from sklearn.metrics import (average_precision_score, brier_score_loss, precision_score,
                             recall_score, roc_auc_score)

from src import config
from src.models.final_evaluation import patient_bootstrap, youden_threshold
from src.models.imbalance import (FEATURES, STRATEGIES, build_pipeline, grouped_folds,
                                  oof_predictions)
from src.models.tune import MODEL_SPACES

RESULTS_CSV = config.EVALUATION_DIR / "nested_cv_results.csv"
FOLDS_CSV = config.EVALUATION_DIR / "nested_cv_folds.csv"
PREDICTIONS_CSV = config.EVALUATION_DIR / "nested_cv_predictions.csv"
FIGURE = config.EVALUATION_FIGURES / "19_nested_cv.png"
PROTOCOL = "protocol (best family per fold)"


def tune_family(model_name: str, df: pd.DataFrame, n_trials: int, seed: int) -> optuna.Study:
    """Tune one model family (hyperparameters + imbalance strategy) on inner CV."""
    folds = grouped_folds(df, seed)
    y = df[config.TARGET_COLUMN].to_numpy()

    def objective(trial: optuna.Trial) -> float:
        strategy = trial.suggest_categorical("strategy", STRATEGIES)
        pipeline = build_pipeline(model_name, trial, strategy)
        return roc_auc_score(y, oof_predictions(pipeline, df, folds))

    study = optuna.create_study(direction="maximize",
                                sampler=optuna.samplers.TPESampler(seed=seed))
    study.optimize(objective, n_trials=n_trials)
    return study


def outer_fold(df: pd.DataFrame, train_idx, test_idx, n_trials: int, fold: int) -> tuple:
    """Run steps 1-3 for one outer fold; return per-family risks and a fold record."""
    outer_train = df.iloc[train_idx].reset_index(drop=True)
    outer_test = df.iloc[test_idx]
    y_inner = outer_train[config.TARGET_COLUMN].to_numpy()
    inner_folds = grouped_folds(outer_train, config.RANDOM_STATE + fold)

    risks, thresholds, records = {}, {}, []
    for model_name in MODEL_SPACES:
        start = time.perf_counter()
        study = tune_family(model_name, outer_train, n_trials, config.RANDOM_STATE + fold)
        params = dict(study.best_params)
        strategy = params.pop("strategy")
        pipeline = build_pipeline(model_name, params, strategy)
        inner_oof = oof_predictions(pipeline, outer_train, inner_folds)
        thresholds[model_name] = youden_threshold(y_inner, inner_oof)
        fitted = pipeline.fit(outer_train[FEATURES], y_inner)
        risks[model_name] = fitted.predict_proba(outer_test[FEATURES])[:, 1]
        y_test = outer_test[config.TARGET_COLUMN].to_numpy()
        records.append({"outer_fold": fold, "model": model_name, "strategy": strategy,
                        "inner_roc_auc": study.best_value,
                        "outer_roc_auc": roc_auc_score(y_test, risks[model_name]),
                        "threshold": thresholds[model_name], "params": params,
                        "test_pairs": len(test_idx), "test_declines": int(y_test.sum()),
                        "seconds": round(time.perf_counter() - start, 1)})
        print(f"  fold {fold} | {model_name:<20} strategy {strategy:<13} "
              f"inner {study.best_value:.3f}  outer {records[-1]['outer_roc_auc']:.3f}  "
              f"({records[-1]['seconds']:.0f} s)")

    best = max(records, key=lambda r: r["inner_roc_auc"])
    risks[PROTOCOL] = risks[best["model"]]
    thresholds[PROTOCOL] = thresholds[best["model"]]
    for record in records:
        record["selected_by_protocol"] = record["model"] == best["model"]
    return risks, thresholds, records


def pooled_metrics(df: pd.DataFrame, preds: pd.DataFrame, name: str, boot: pd.DataFrame) -> dict:
    """Score one column of pooled outer predictions."""
    y = df[config.TARGET_COLUMN].to_numpy()
    probs = preds[name].to_numpy()
    flagged = (probs >= preds[f"{name}__threshold"].to_numpy()).astype(int)
    b = boot[boot["model"] == name]
    per_fold = [roc_auc_score(y[preds["outer_fold"] == f], probs[preds["outer_fold"] == f])
                for f in sorted(preds["outer_fold"].unique())]
    return {"model": name, "roc_auc": roc_auc_score(y, probs),
            "roc_auc_ci_low": b["roc_auc"].quantile(0.025),
            "roc_auc_ci_high": b["roc_auc"].quantile(0.975),
            "roc_auc_fold_mean": np.mean(per_fold), "roc_auc_fold_sd": np.std(per_fold, ddof=1),
            "pr_auc": average_precision_score(y, probs),
            "pr_auc_ci_low": b["pr_auc"].quantile(0.025),
            "pr_auc_ci_high": b["pr_auc"].quantile(0.975),
            "brier": brier_score_loss(y, probs),
            "recall@youden": recall_score(y, flagged, zero_division=0),
            "precision@youden": precision_score(y, flagged, zero_division=0),
            "flagged_share@youden": flagged.mean(),
            "recall@0.5": recall_score(y, probs >= 0.5, zero_division=0),
            "precision@0.5": precision_score(y, probs >= 0.5, zero_division=0)}


def plot(results: pd.DataFrame) -> None:
    """Pooled nested-CV ROC-AUC with 95% CI per family and for the protocol."""
    r = results.iloc[::-1].reset_index(drop=True)
    fig, ax = plt.subplots(figsize=(8, 0.6 * len(r) + 1.4))
    ax.errorbar(r["roc_auc"], r.index, xerr=[r["roc_auc"] - r["roc_auc_ci_low"],
                r["roc_auc_ci_high"] - r["roc_auc"]], fmt="o", color="#2a78d6",
                ecolor="gray", capsize=3)
    ax.axvline(0.5, color="gray", linestyle="--", linewidth=1)
    ax.set_yticks(r.index, [m.replace("_", " ") for m in r["model"]])
    ax.set_xlim(0.3, 1)
    ax.set_xlabel("ROC-AUC, pooled over 5 outer folds (all 150 patients, 31 declines)")
    ax.set_title("Nested patient-grouped CV with 95% patient-bootstrap CI")
    fig.tight_layout()
    config.EVALUATION_FIGURES.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURE, dpi=150)
    plt.close(fig)


def main() -> None:
    """Run the nested CV and save results, per-fold records, predictions and figure."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--trials", type=int, default=30)
    parser.add_argument("--wandb", choices=["online", "offline", "disabled"], default="offline")
    args = parser.parse_args()
    optuna.logging.set_verbosity(optuna.logging.WARNING)

    df = pd.read_csv(config.ML_READY_CSV).reset_index(drop=True)
    print(f"All patients: {df['subject_id'].nunique()}, pairs: {len(df)}, "
          f"declines: {df[config.TARGET_COLUMN].sum()}; {args.trials} trials per model and fold")
    preds = df[["subject_id", "mri_id", config.TARGET_COLUMN]].copy()
    preds["outer_fold"] = -1
    fold_records = []
    for fold, (train_idx, test_idx) in enumerate(grouped_folds(df, config.RANDOM_STATE)):
        risks, thresholds, records = outer_fold(df, train_idx, test_idx, args.trials, fold)
        preds.loc[test_idx, "outer_fold"] = fold
        for name, values in risks.items():
            preds.loc[test_idx, name] = values
            preds.loc[test_idx, f"{name}__threshold"] = thresholds[name]
        fold_records.extend(records)

    names = list(MODEL_SPACES) + [PROTOCOL]
    boot = patient_bootstrap(df[config.TARGET_COLUMN].to_numpy(),
                             {n: preds[n].to_numpy() for n in names},
                             df["subject_id"].to_numpy())
    results = pd.DataFrame([pooled_metrics(df, preds, n, boot) for n in names])
    results = results.sort_values("roc_auc", ascending=False).reset_index(drop=True)

    results.round(4).to_csv(RESULTS_CSV, index=False)
    pd.DataFrame(fold_records).to_csv(FOLDS_CSV, index=False)
    preds.round(4).to_csv(PREDICTIONS_CSV, index=False)
    plot(results)

    pd.set_option("display.width", 200)
    print("\n=== Pooled nested-CV results ===")
    print(results[["model", "roc_auc", "roc_auc_ci_low", "roc_auc_ci_high", "roc_auc_fold_sd",
                   "pr_auc", "brier", "recall@youden", "precision@youden"]]
          .round(3).to_string(index=False))
    chosen = pd.DataFrame(fold_records).query("selected_by_protocol")
    print("\nFamily and strategy chosen in each outer fold:")
    print(chosen[["outer_fold", "model", "strategy", "inner_roc_auc", "outer_roc_auc"]]
          .round(3).to_string(index=False))
    print(f"\nSaved {RESULTS_CSV.name}, {FOLDS_CSV.name}, {PREDICTIONS_CSV.name}, {FIGURE.name}")

    if args.wandb != "disabled":
        import wandb
        run = wandb.init(entity=config.WANDB_ENTITY, project=config.WANDB_PROJECT,
                         name="nested cv", group="nested_cv",
                         config={"trials": args.trials, "strategies": STRATEGIES},
                         mode=args.wandb, dir=config.PROJECT_ROOT)
        run.log({"nested_cv_results": wandb.Table(dataframe=results.round(4)),
                 "nested_cv_folds": wandb.Table(dataframe=pd.DataFrame(fold_records)
                                                .astype({"params": str}).round(4))})
        run.summary.update({"protocol_roc_auc":
                            float(results.set_index("model").loc[PROTOCOL, "roc_auc"])})
        run.finish()


if __name__ == "__main__":
    main()
