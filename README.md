# Predicting Cognitive Decline Using Longitudinal MRI and Patient Data

**Team:** Christina Dames, Cinthia Ochoa Torre, Rayna Alexandre-Petrie

## Project Question
Can we use longitudinal brain MRI and patient metadata available at an earlier visit to predict how a patient's cognitive status related to Alzheimer's disease will change at a later visit?

## Overview
Most machine learning work on Alzheimer's disease focuses on detecting whether a patient *currently* shows signs of dementia. This project instead asks whether information from an earlier visit can predict whether a patient's cognitive status will **remain stable or decline** at a later visit.

Using longitudinal data from the **Open Access Series of Imaging Studies (OASIS)**, earlier visits are paired with later visits so the model learns from baseline information to predict future cognitive outcomes.

## Approach
We compare three models:
1. **MRI-only** – a convolutional neural network (CNN) extracts structural features from brain MRI scans.
2. **Metadata-only** – uses variables such as age, sex, education, socioeconomic status, and earlier cognitive measurements.
3. **Multimodal** – combines CNN-derived MRI features with patient metadata.

Comparing these models measures how much predictive value comes from imaging, patient metadata, and their combination.

**Patient-level splitting** ensures visits from the same individual never appear in both training and test sets.

## Evaluation
Models are evaluated on unseen patients using accuracy, precision, recall, F1-score, and ROC-AUC. Because decline may be less common than stability, F1-score, recall, and ROC-AUC are emphasized alongside accuracy.

## Methodology
The project follows the **CRISP-DM** process, organized into Agile sprints:
- Business & Data Understanding
- Data Preparation
- Modeling & Evaluation
- Deployment / Reporting

### Run the demo
```bash
pip install -r requirements.txt
streamlit run app/demo.py
```
Opens at `localhost:8501`. Enter a patient's visit information to see the predicted risk that their CDR increases by the next visit (tuned gradient boosting, metadata-only). Research demo only; not for clinical use.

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
Data comes from [OASIS](https://www.oasis-brains.org/): the OASIS-2 longitudinal study (a clinical CSV and the raw structural MRI scans, linked by `mri_id`) and, for external validation only, the OASIS-3 clinical, demographic and FreeSurfer tables.

| File | Description |
|---|---|
| `data/external/oasis_longitudinal.csv` | Raw OASIS-2 clinical and MRI-derived measures (Kaggle copy, unmodified) |
| `data/processed/oasis2_visit_pairs.csv` | ML-ready dataset: 223 visit pairs, 20 features (19 clinical + 1 MRI scan measure), MRI quality columns, target, patient-level splits |
| `data/processed/oasis2_visit_pairs_metadata.json` | Lineage, SHA-256 hashes, imputation values, feature lists, split statistics |
| `data/processed/oasis2_mri_sessions.csv` | One row per MRI session (373): scan measures and quality flags; joins on `mri_id` |
| `data/processed/oasis2_mri_scans.csv` | One row per raw MRI scan (1,367): header metadata, intensity, SNR, CSF proxy |
| `data/processed/oasis2_mri_metadata.json` | Archive SHA-256 hashes, header variants, linkage to visits and pairs, QC list |

Every report, table and figure is listed by stage in [reports/README.md](reports/README.md).

Feature lists for each model are defined in `src/config.py`: `METADATA_FEATURES` (metadata-only model), `MRI_SCAN_FEATURES`, and `FEATURE_COLUMNS` (all inputs). `cdr_next` defines the target and must never be used as a feature.

Raw MRI scans are **not** stored in this repository because of their size and the OASIS data use terms. Download `OAS2_RAW_PART1.tar.gz` and `OAS2_RAW_PART2.tar.gz` from OASIS and place them in `data/raw/` (no need to extract them; the script streams the archives).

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

The longitudinal visit-pairing strategy, future-status prediction task, multimodal comparison, and patient-level evaluation are this project's own contributions.
