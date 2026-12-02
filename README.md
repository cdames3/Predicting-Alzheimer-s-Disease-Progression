# Predicting Cognitive Decline Using Longitudinal MRI and Patient Data

**Team:** Christina Dames, Cinthia Ochoa Torre, Rayna Alexandre-Petrie

## Project Question
Can longitudinal brain MRI and patient metadata from an earlier visit help predict whether a patient's cognitive status will remain stable or decline by the next visit?

## Overview
This project focuses on predicting **future cognitive change** rather than diagnosing a patient's current condition. Using information available at an earlier visit, we predict whether a patient's cognitive status will remain stable or decline at the next visit.

Cognitive decline is defined using the **Clinical Dementia Rating (CDR)**. A visit pair is labeled as declined when the patient's CDR increases at the following visit; otherwise, it is labeled stable.

Using longitudinal data from the **Open Access Series of Imaging Studies (OASIS-2)**, consecutive visits from the same patient are paired so that earlier-visit information can be used to predict the later outcome.

## Approach
We compare three modeling approaches:
1. **MRI-only** – a 3D convolutional neural network (CNN) learns structural patterns directly from brain MRI scans.
2. **Metadata-only** – tabular models use variables such as age, sex, education, socioeconomic status, cognitive measurements, brain-volume measures, and visit history.
3. **Multimodal** – combines the MRI representation with patient metadata using late fusion.

Comparing these approaches allows us to measure how much predictive value comes from MRI, metadata, and their combination.

**Patient-level splitting** ensures that visits from the same individual never appear across both training and testing data.

## Evaluation
Models are evaluated on unseen patients using ROC-AUC, PR-AUC, precision, recall, F1-score, and accuracy.

Because only 31 of 223 visit pairs are labeled as declined, accuracy alone can be misleading. ROC-AUC, recall, F1-score, and PR-AUC are therefore emphasized when comparing model performance.

## Methodology
The project follows the **CRISP-DM** process, organized into Agile-style sprints:
- Business & Data Understanding
- Data Preparation
- Modeling & Evaluation
- Deployment / Reporting

### Run the demo
https://predicting-alzheimer-s-disease-progression-group5.streamlit.app/
```bash
pip install -r requirements.txt
streamlit run app/demo.py
```
The app opens at `localhost:8501`. Enter sample visit information to view the model’s predicted probability of CDR increasing by the next visit. The demo uses the tuned gradient-boosting metadata model.

Research demo only; not intended for clinical diagnosis, treatment, or patient-level decision-making.

## Repository Structure
Organized by the CRISP-DM stages of the project. Code lives in `src/` (one script per step); results live in `reports/`, one folder per stage.
```
├── app/
│   ├── demo.py                        # Streamlit demo (deployment)
│   └── requirements.txt               # Demo-only dependencies (Streamlit Cloud)
├── data/
│   ├── external/oasis_longitudinal.csv  # Raw clinical CSV (Kaggle copy of OASIS-2, unmodified; committed)
│   ├── processed/                     # ML-ready dataset, MRI tables, metadata JSON (committed)
│   ├── raw/                           # OASIS-2 MRI archives, OASIS-3 tables (local only, not committed)
│   └── interim/                       # CNN volumes, OASIS-3 visit pairs (local only, not committed)
├── docs/                              # Sphinx documentation (pipeline + API reference)
├── models/                            # Trained CNN weights
├── notebooks/                         # Records of earlier sprints (the scripts are the source of truth)
│   ├── 01_checkpoint1_business_data_understanding.ipynb
│   └── 02_baseline_models.ipynb
├── reports/                           # Results by CRISP-DM stage (see reports/README.md)
│   ├── 01_business_data_understanding/
│   ├── 02_data_preparation/
│   ├── 03_modeling/
│   ├── 04_evaluation/
│   ├── 05_deployment_monitoring/
│   └── 06_final/                      # Model card, progress report, full pipeline run log
├── src/
│   ├── pipeline.py                    # Runs every step in order (python -m src.pipeline)
│   ├── config.py                      # All paths, feature groups, constants
│   ├── data/                          # make_mri_dataset, make_dataset, make_mri_volumes, make_oasis3_dataset
│   ├── models/                        # evaluate, baselines, cnn, train_cnn, tune, imbalance,
│   │                                  # final_evaluation, nested_cv, external_validation
│   ├── monitoring/drift.py            # Data quality, feature drift, model performance checks
│   └── visualization/                 # checkpoint1_eda, eda_report (+ mri_eda, report_layout), model_comparison
├── requirements.txt
└── README.md
```

## Data
Data comes from [OASIS](https://www.oasis-brains.org/) using the OASIS-2 longitudinal study. The project combines a clinical/metadata CSV with raw structural MRI scans linked by `mri_id`.

| File | Description |
|---|---|
| `oasis_longitudinal.csv` | Raw OASIS-2 clinical and MRI-derived measures|
| `data/processed/oasis2_visit_pairs.csv` | ML-ready dataset with 223 visit pairs, 20 features (19 clinical + 1 MRI scan measure), MRI quality columns, target, patient-level splits |
| `data/processed/oasis2_visit_pairs_metadata.json` | Lineage, SHA-256 hashes, imputation values, feature lists, split statistics |
| `data/processed/oasis2_mri_sessions.csv` | One row per MRI session (373) with scan measures and quality flags; joins on `mri_id` |
| `data/processed/oasis2_mri_scans.csv` | One row per raw MRI scan (1,367) with header metadata, intensity measures, SNR, and CSF proxy |
| `data/processed/oasis2_mri_metadata.json` | Archive SHA-256 hashes, header variants, linkage to visits and pairs, and QC list |
| `reports/dataset_card.md` | Dataset card |
| `reports/EDA_Report_MRIandCvs.pdf` | Full EDA on the ML-ready dataset (clinical + MRI), with the dataset card attached |
| `reports/model_card.md` | Model card covering baseline, tuned, and CNN prototypes |
| `reports/experiment_plan.md` | Validation, tuning, compute, time estimates, and performance goals |
| `reports/governance_plan.md` | Monitoring metrics, thresholds, cards, and documentation standards. |
| `reports/cnn_results.csv`, `reports/tuning_results.csv` | Grouped-CV results of the CNNs and the Optuna-tuned baselines |
| `reports/monitoring_report.json` | Data quality, feature drift, and CNN performance checks |

Feature lists for each model are defined in `src/config.py`: `METADATA_FEATURES` (metadata-only model), `MRI_SCAN_FEATURES`, and `FEATURE_COLUMNS` (all inputs). `cdr_next` defines the target and must never be used as a feature.

Raw MRI scans are **not** stored in the repository because of their size and the OASIS data-use requirements. Download `OAS2_RAW_PART1.tar.gz` and `OAS2_RAW_PART2.tar.gz` from OASIS and place them in `data/raw/` (no need to extract them; the script streams the archives).

### Run the whole pipeline (one command)
```bash
pip install -r requirements.txt
python -m src.pipeline              # every step in order, ~30 min on an M2 laptop CPU
python -m src.pipeline --list       # show the steps
python -m src.pipeline --from tuning          # resume from one step
python -m src.pipeline --only final-eval      # run selected steps
python -m src.pipeline --skip-mri   # reuse MRI tables/volumes already on disk (no raw archives)
```
The runner calls each script below as a separate process, stops at the first failure, and saves everything printed to `reports/06_final/pipeline_run.txt`.

### Run the steps one by one
| # | Step | Command | Main outputs |
|---|---|---|---|
| 1 | Checkpoint 1: data understanding (raw CSV) | `python -m src.visualization.checkpoint1_eda` | `reports/01_business_data_understanding/` |
| 2 | MRI tables (needs `data/raw/`, ~3 min) | `python -m src.data.make_mri_dataset` | `data/processed/oasis2_mri_*.csv` |
| 3 | ML-ready visit pairs, patient-level split | `python -m src.data.make_dataset` | `data/processed/oasis2_visit_pairs.csv` |
| 4 | EDA report (Checkpoint 2) | `python -m src.visualization.eda_report` | `reports/02_data_preparation/eda_report.pdf`, figures 03-14 |
| 5 | 64³ CNN volumes (needs `data/raw/`, ~2 min) | `python -m src.data.make_mri_volumes` | `data/interim/oasis2_mri_volumes.npz` |
| 6 | Baselines (Model 2) | `python -m src.models.baselines` | `reports/03_modeling/baseline_results.csv`, figure 15 |
| 7 | Model 1: 3D CNN, MRI only | `python -m src.models.train_cnn --model mri` | `reports/03_modeling/cnn_results.csv`, figure 16c |
| 8 | Model 3: 3D CNN + metadata | `python -m src.models.train_cnn --model multimodal` | same |
| 9 | Optuna tuning (30 trials per model) | `python -m src.models.tune --trials 30` | `reports/03_modeling/tuning_results.csv`, figure 16b |
| 10 | Cross-validated comparison | `python -m src.visualization.model_comparison` | `reports/03_modeling/figures/16_model_comparison.png` |
| 11 | Monitoring | `python -m src.monitoring.drift` | `reports/05_deployment_monitoring/monitoring_report.json` |
| 12 | CNNs with oversampled declines | `python -m src.models.train_cnn --model mri --sampler balanced` (and `multimodal`) | `reports/03_modeling/cnn_results.csv` |
| 13 | Imbalance strategies (weights, over/under-sampling, SMOTE) | `python -m src.models.imbalance` | `reports/03_modeling/imbalance_results.csv`, figure 20 |
| 14 | **Final evaluation on held-out test patients** | `python -m src.models.final_evaluation` | `reports/04_evaluation/test_*.csv`, figures 17-18 |
| 15 | Nested CV of the whole protocol (all 150 patients) | `python -m src.models.nested_cv` | `reports/04_evaluation/nested_cv_*.csv`, figure 19 |
| 16 | OASIS-3 visit pairs (external cohort; needs the OASIS-3 tables in `data/raw/`) | `python -m src.data.make_oasis3_dataset` | `data/interim/oasis3_*.csv` (not committed) |
| 17 | External validation + monitoring on OASIS-3 | `python -m src.models.external_validation` | `reports/04_evaluation/external_oasis3_*`, figure 21 |

Steps 1-13 use the OASIS-2 training patients only; step 14 is the single use of the test set. OASIS-3 is never used for training or tuning. Modeling steps log to Weights & Biases (offline by default; `--wandb disabled` turns it off; after `wandb login`, `wandb sync wandb/` or `--wandb online` uploads the runs). API documentation: `sphinx-build -b html docs docs/_build/html`.

### Deploy the demo
The Streamlit app (`app/demo.py`, dependencies in `app/requirements.txt`) can be deployed for free on [Streamlit Community Cloud](https://streamlit.io/cloud): sign in with GitHub, choose **New app**, pick this repository and branch, and set the main file to `app/demo.py`. The app trains the selected model from the committed data at start-up, so no model file is needed.

## Tools
- **Communication:** Slack
- **Project management:** Trello
- **Version control:** GitHub
- **Documentation:** Google Drive
- **Experiment tracking:** Weights & Biases

## References
Existing OASIS Kaggle notebooks are used only as technical references for preprocessing and CNN development:
- [OASIS Alzheimer's Detection – Training](https://www.kaggle.com/code/metinusta/oasis-alzheimer-s-detection-training)
- [Final DL Project – Alzheimer's Detection](https://www.kaggle.com/code/romyleferink/final-dl-project-alzheimer-s-detection)

The longitudinal visit-pairing strategy, future-status prediction task, multimodal comparison, and patient-level evaluation are this project's primary contributions.
