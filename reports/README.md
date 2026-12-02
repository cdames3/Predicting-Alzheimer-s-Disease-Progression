# Reports

Results are organized by the CRISP-DM stages of the project. Every file here is written by a script in `src/` (shown in brackets), so `python -m src.pipeline` rebuilds all of them. Figure numbers are global across the project (figures 03 to 14 are the pages of the EDA report).

**Start here:** [`06_final/progress_report.pdf`](06_final/progress_report.pdf) (summary for the instructor) and [`06_final/model_card.md`](06_final/model_card.md) (every result, explained).

## 01 Business & Data Understanding
Checkpoint 1: data quality and first exploration of the raw OASIS-2 CSV [`src/visualization/checkpoint1_eda.py`].

| File | Contents |
|---|---|
| `data_quality.txt` | Patients and visits, missing values, summary statistics, target balance, decline rate by CDR |
| `figures/01`-`05` | Target balance; brain volume by CDR, by age and by outcome; time to next visit |

## 02 Data Preparation
Checkpoint 2: the ML-ready visit-pair dataset and its exploratory analysis [`src/data/`, `src/visualization/eda_report.py`].

| File | Contents |
|---|---|
| `dataset_card.md` | Dataset card: sources, lineage, composition, splits, limitations |
| `eda_report.pdf` | Full EDA report (clinical + MRI) with the dataset card attached |
| `figures/03`-`14` | The report pages: lineage, overview, target, features, correlations, MRI inventory, examples, quality |

## 03 Modeling
Baselines, 3D CNNs, hyperparameter tuning and the class-imbalance study, all scored with patient-grouped CV on the training patients [`src/models/`].

| File | Contents |
|---|---|
| `experiment_plan.md` | Models, validation plan, tuning plan, compute estimates |
| `baseline_results.csv` | Untuned baselines by feature set [`baselines.py`] |
| `cnn_results.csv`, `cnn_timing.json`, `cnn_oof_predictions_*.csv` | 3D CNNs (MRI only, MRI + metadata; weighted loss or oversampling): metrics, timing, out-of-fold risks [`train_cnn.py`] |
| `tuning_results.csv` | Best Optuna trial per model and feature set [`tune.py`] |
| `imbalance_results.csv` | Class weights vs. over/undersampling vs. SMOTE, repeated CV [`imbalance.py`] |
| `figures/15`, `15b` | Baseline comparison and confusion matrix |
| `figures/16`, `16b`, `16c_*` | CV comparison of every model, tuning history, CNN learning curves |
| `figures/20` | Imbalance strategies |

## 04 Evaluation
Unbiased estimates: the one-time held-out test, nested CV, and the external OASIS-3 cohort.

| File | Contents |
|---|---|
| `test_results.csv`, `test_predictions.csv`, `test_summary.json` | Locked test on 31 held-out patients with bootstrap CIs [`final_evaluation.py`] |
| `test_paired_bootstrap.csv`, `test_sensitivity_qc.csv` | Selected model vs. each other model; results without QC-flagged scans |
| `nested_cv_results.csv`, `nested_cv_folds.csv`, `nested_cv_predictions.csv` | Nested CV of the whole protocol on all 150 patients [`nested_cv.py`] |
| `external_oasis3_results.csv`, `external_oasis3_drift.csv`, `external_oasis3_report.json` | Locked model on OASIS-3: external test, drift and calibration (aggregates only) [`external_validation.py`] |
| `figures/17`, `18` | Test ROC-AUC with CIs; ROC curves and confusion matrix |
| `figures/19` | Nested CV |
| `figures/21` | OASIS-3 ROC and calibration |

## 05 Deployment & Monitoring
| File | Contents |
|---|---|
| `governance_plan.md` | Monitoring metrics and alert thresholds, cards, documentation style |
| `monitoring_report.json` | Data quality, feature drift (test patients as a new batch), CNN calibration and subgroups [`src/monitoring/drift.py`] |

The deployed demo is `app/demo.py` (Streamlit).

## 06 Final
| File | Contents |
|---|---|
| `progress_report.pdf` | Two-page update for the instructor: what changed after the last meeting and the results |
| `model_card.md` | Model card (Mitchell et al. 2019) with every final result |
| `pipeline_run.txt` | Complete console output of the last full pipeline run |
