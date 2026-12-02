# Model Card: Next-Visit Cognitive Decline (OASIS-2)

Format: Mitchell et al. (2019), "Model Cards for Model Reporting". Version 1.0 (final). Every number below is produced by `python -m src.pipeline`; the full console output of that run is in `reports/06_final/pipeline_run.txt`. Result files are listed by stage in `reports/README.md`.

## Model details

| Property | Value |
|---|---|
| Task | Binary classification: does the Clinical Dementia Rating (CDR) increase between visit t and the patient's next visit? |
| Selected model | **Tuned histogram gradient boosting on 18 clinical / metadata features** (selected by patient-grouped CV before the test set was opened) |
| Other models | **Model 1** MRI-only 3D CNN; **Model 2** metadata-only logistic regression, random forest, gradient boosting; **Model 3** 3D CNN + metadata branch (late fusion); dummy floor |
| Hyperparameters (selected) | learning rate 0.0111, 250 iterations, max depth 4, min samples per leaf 5, L2 0.020, `class_weight="balanced"` (Optuna TPE, 30 trials) |
| Decision threshold | 0.18, chosen with Youden's J on the training out-of-fold risks (never on test data) |
| Architecture (CNN) | 4 blocks of Conv3d (3x3x3) + BatchNorm + ReLU + 2x max pooling, channels 8-16-32-64, global average pooling, dropout 0.3, linear head (~73k parameters). Model 3 adds Linear(18 -> 16) + ReLU on the metadata |
| Input (CNN) | First T1 MPRAGE scan of visit t. The raw Analyze array is (128 sagittal slices, 256, 256); 2 x 4 x 4 block averaging gives 64 x 64 x 64 voxels of 2.5 x 4 x 4 mm, z-scored on head voxels |
| Training (CNN) | AdamW (lr 1e-3, weight decay 1e-4), batch 8, 10 epochs, random left-right flips and shifts of up to 3 voxels; imbalance handled by a class-weighted loss or by oversampling declines (balanced sampler) |
| Framework | PyTorch 2.15 (CNN, CPU: Apple MPS was measured 2.4x slower for 3D convolutions), scikit-learn 1.9, imbalanced-learn 0.14, Optuna 5 |
| Code | `src/` (one script per step, run in order by `src/pipeline.py`) |
| Tracking | Weights & Biases, `ds-capstone-group-5/predicting-alzheimers-progression` (groups `baselines`, `cnn`, `tuning`, `imbalance`, `nested_cv`) |
| Developers | Christina Dames, Cinthia Ochoa Torre, Rayna Alexandre-Petrie (DSCI 4350, Group 5) |

## Intended use

- **Primary use:** academic comparison of how much predictive value comes from MRI, clinical metadata, and their combination; a screening-style research demo (`app/demo.py`).
- **Users:** the project team, course instructors, CS Showcase visitors.
- **Out of scope:** clinical diagnosis, prognosis for an individual patient, or any treatment decision.

## Factors

- **Groups evaluated:** sex, age band at visit t (<70, 70-79, 80+), and (on OASIS-3) CDR at visit t.
- **Not available:** race and ethnicity in OASIS-2; scanner (one 1.5 T scanner in OASIS-2).
- **Instrumentation:** raw scans are not skull-stripped or registered; 19 of 373 OASIS-2 sessions are QC-flagged and kept (sensitivity analysis below).

## Metrics

- **Primary:** ROC-AUC (threshold-free, robust to the 14% positive rate).
- **Secondary:** PR-AUC, recall, precision, F1 at the 0.5 and Youden thresholds; recall matters most (a missed decline is the costly error). Accuracy is reported only for completeness: always predicting "stable" gives 86%.
- **Calibration and fairness:** Brier score vs. the base-rate Brier, 5-bin calibration tables, ROC-AUC by subgroup.
- **Uncertainty:** 95% confidence intervals from 1,000 patient-level bootstrap resamples; repeated CV (5 x 5 folds) gives mean ± SD.

## Validation protocol

1. **Patient-level split** (seed 42): 119 training patients (178 pairs, 25 declines), 31 test patients (45 pairs, 6 declines). No patient is in both.
2. **Development** (baselines, CNNs, tuning, imbalance strategies, model and threshold selection): patient-grouped 5-fold CV inside the training patients only.
3. **Locked test:** the selected model is refit on all training patients and scored **once** on the test patients.
4. **Nested CV** (all 150 patients, 31 declines): the whole protocol (tuning of hyperparameters *and* imbalance strategy, family choice, threshold, refit) is repeated inside 5 outer patient-grouped folds, so every decline is predicted by a model that never saw that patient.
5. **External validation:** the locked model is scored without any refit on OASIS-3, an independent cohort (414 participants, 676 pairs, 52 declines), which is also used as a monitoring batch.

## Quantitative analyses

### 1. Development: cross-validated ROC-AUC (training patients)

| Model | Inputs | ROC-AUC | PR-AUC | Recall@0.5 |
|---|---|---|---|---|
| Dummy (prior) | none | 0.496 | 0.140 | 0.00 |
| Gradient boosting, untuned → **tuned** | metadata | 0.525 → **0.655** | 0.286 | 0.40 |
| Random forest, untuned → tuned | metadata | 0.559 → 0.616 | 0.278 | 0.40 |
| Logistic regression (tuning changed nothing) | metadata | 0.578 | 0.180 | 0.40 |
| Gradient boosting, tuned | metadata + MRI scan measure | 0.648 | 0.314 | 0.28 |
| **Model 1:** 3D CNN (weighted loss / oversampled) | MRI volume | 0.520 / 0.507 | 0.166 / 0.160 | 0.60 / 0.48 |
| **Model 3:** 3D CNN + metadata (weighted / oversampled) | MRI + metadata | 0.522 / 0.523 | 0.184 / 0.166 | 0.56 / 0.44 |

Tuned scores are optimistic (the same folds choose and score the hyperparameters). Repeated CV over 5 different patient shuffles puts the tuned gradient boosting at **0.597 ± 0.047**, which is why the nested CV and test results below are the estimates to report.

### 2. Imbalance strategies (repeated grouped CV, 5 x 5 folds, mean ± SD ROC-AUC)

| Strategy | Logistic regression | Random forest | Gradient boosting |
|---|---|---|---|
| None | 0.573 ± 0.027 | 0.589 ± 0.012 | 0.598 ± 0.041 |
| Class weights | 0.596 ± 0.023 | 0.604 ± 0.031 | 0.597 ± 0.047 |
| Random oversampling | 0.602 ± 0.017 | 0.605 ± 0.029 | 0.588 ± 0.039 |
| SMOTE-NC | 0.544 ± 0.046 | 0.606 ± 0.044 | 0.607 ± 0.033 |
| Random undersampling | 0.604 ± 0.054 | 0.620 ± 0.046 | 0.596 ± 0.064 |

Every correction helps logistic regression a little over "none" (except SMOTE), but the differences between strategies are smaller than their SDs: the bottleneck is the number of declines (25), not how they are weighted. Without any correction, recall at 0.5 drops to near 0 and the Brier score looks best only because the model predicts the base rate. For the CNNs, oversampling declines (with flips and shifts as augmentation) did not beat the weighted loss (0.507 vs. 0.520).

### 3. Nested CV of the whole protocol (all 150 patients, 31 declines)

| Model | ROC-AUC [95% CI] | SD over outer folds | PR-AUC | Recall / precision @ Youden |
|---|---|---|---|---|
| **Protocol (best family per fold)** | **0.668 [0.56, 0.76]** | 0.044 | 0.271 | 0.71 / 0.29 |
| Random forest | 0.694 [0.58, 0.79] | 0.094 | 0.298 | 0.58 / 0.25 |
| Gradient boosting | 0.672 [0.57, 0.77] | 0.054 | 0.263 | 0.77 / 0.22 |
| Logistic regression | 0.623 [0.51, 0.74] | 0.140 | 0.228 | 0.68 / 0.22 |

The inner tuning chose a resampling strategy in all 5 outer folds (random oversampling 3x, SMOTE 1x, random undersampling 1x).

### 4. Locked one-time test (31 held-out patients, 6 declines)

| Model | CV ROC-AUC | Test ROC-AUC [95% CI] |
|---|---|---|
| **Tuned gradient boosting, metadata (selected)** | 0.655 | **0.769 [0.58, 0.92]** |
| Tuned logistic regression / random forest, metadata | 0.58 / 0.62 | 0.79 / 0.80 |
| 3D CNN + metadata (mean of 3 seeds) | 0.522 | 0.692 [0.43, 0.90] |
| 3D CNN, MRI only (mean of 3 seeds) | 0.520 | 0.496 [0.22, 0.75] |
| Dummy | 0.496 | 0.500 |

The selected model beats the dummy in 99.7% of paired bootstrap resamples. Tabular models cannot be ranked against each other (all paired CIs include 0). At the 0.18 threshold it catches 6 of 6 test declines but flags 33 of 45 pairs (precision 0.18); at 0.5 it catches 2 of 6. Removing the 4 test pairs with a QC-flagged MRI changes its ROC-AUC from 0.769 to 0.805. With only 6 declines the test CI is wide; the nested CV (0.67) is the more reliable estimate.

### 5. External validation on OASIS-3 (414 participants, 676 pairs, 52 declines)

| Model (trained on OASIS-2 only) | ROC-AUC, raw FreeSurfer measures | ROC-AUC, harmonized [95% CI] |
|---|---|---|
| Gradient boosting (selected) | 0.555 | 0.610 [0.53, 0.71] |
| Random forest | 0.590 | 0.630 [0.55, 0.72] |
| Logistic regression | 0.607 | 0.612 [0.52, 0.71] |

"Harmonized" rescales OASIS-3 eTIV and nWBV to the OASIS-2 training mean and SD (no labels used); FreeSurfer nWBV averages 0.69 vs. 0.73 for the OASIS-2 atlas method. Monitoring raises the expected alerts: label drift (7.7% vs. 14% declines, p < 0.001), feature drift in 8 of 18 inputs after harmonization (10 raw), and poor calibration (Brier 0.15 vs. 0.07 for the base rate). The model keeps some skill on a new cohort but needs recalibration or retraining before use there.

### 6. Subgroups and calibration

| Setting | Female | Male | Age <70 | 70-79 | 80+ |
|---|---|---|---|---|---|
| CNN, MRI only (OASIS-2 out-of-fold) | 0.599 | 0.425 | 0.554 | 0.458 | 0.582 |
| Selected model, OASIS-3 harmonized | 0.629 | 0.581 | 0.773 | 0.561 | 0.486 |

Subgroups hold few declines (5 to 14 in OASIS-2), so the gaps are recorded, not conclusive. Class weighting / resampling inflates predicted risks: Brier is worse than the base rate in every setting, so risks need recalibration (Platt or isotonic inside the CV) before they can be read as probabilities.

### Compute (Apple M2 CPU, 8 GB RAM)

Full pipeline 29 min on an otherwise idle machine (up to about 85 min when the laptop is busy): CNN cross-validation about 3 min per model, final evaluation 5 min (6 CNN fits), nested CV 5 min, tuning 2 min, raw MRI processing 3 min.

## Ethical considerations

- OASIS data are de-identified and used under the OASIS data-use agreements; raw scans and OASIS-3 records are not redistributed (OASIS-3 visit pairs stay in `data/interim/`, outside git).
- A false "stable" can falsely reassure; a false "decline" can cause distress. Performance (ROC-AUC about 0.6 to 0.7) is far from clinical grade, and the intended use excludes individual decisions.

## Caveats and recommendations

- **MRI does not add value at this sample size.** CNNs trained from scratch on 178 volumes stay at chance, with or without oversampling. Next: a pretrained 3D encoder (for example MedicalNet) as a frozen feature extractor, and registration / skull stripping.
- **Recalibrate** before reading the scores as probabilities; **retrain or recalibrate on OASIS-3** before using the model on that population.
- CDR moves in 0.5 steps, so "decline" is coarse; the prediction horizon varies (182 to 1,707 days) and is an input of the metadata models.
