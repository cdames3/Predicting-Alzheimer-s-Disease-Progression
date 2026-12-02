# Model Card: Next-Visit Cognitive Decline (OASIS-2)

Format: Mitchell et al. (2019), "Model Cards for Model Reporting". Version 0.1 (Checkpoint 2 prototypes).

Results reported here come from patient-grouped cross-validation on the training set. The held-out test set has not been used for model selection or evaluation.

## Model details

| Property | Value |
|---|---|
| Task | Binary classification: does the Clinical Dementia Rating (CDR) increase between visit t and the patient's next visit? |
| Models | **Model 1:** MRI-only 3D CNN; **Model 2:** metadata-only tabular models (logistic regression, random forest, gradient boosting); **Model 3:** multimodal 3D CNN + metadata branch |
| Architecture (CNN) | 4 blocks of Conv3d (3x3x3) + BatchNorm + ReLU + 2x max pooling, channels 8-16-32-64, global average pooling, dropout 0.3, linear head. Model 3 adds Linear(18 -> 16) + ReLU on the metadata and concatenates it with the 64-d MRI embedding. About 73k parameters |
| Input (CNN) | First T1-weighted MPRAGE scan of visit t, downsampled to 64 x 64 x 64 and z-scored on head voxels (`src/data/make_mri_volumes.py`) |
| Training (CNN) | AdamW (lr 1e-3, weight decay 1e-4), batch size 8, 10 epochs, class-weighted binary cross-entropy, random left-right flips and shifts of up to 3 voxels, seed 42 |
| Framework | PyTorch 2.14 (CNN), scikit-learn 1.8 (baselines), Optuna 5 (tuning) |
| Code | `src/models/cnn.py`, `src/models/train_cnn.py`, `src/models/tune.py`, `notebooks/02_baseline_models.ipynb` |
| Weights | `models/cnn_mri.pt`, `models/cnn_multimodal.pt` (fit on all 178 training pairs) |
| Tracking | Weights & Biases, `ds-capstone-group-5/predicting-alzheimers-progression`, groups `baselines`, `cnn`, `tuning` |
| Developers | Christina Dames, Cinthia Ochoa Torre, Rayna Alexandre-Petrie (DSCI 4350, Group 5) |

## Intended use

- **Primary use:** academic comparison of how much predictive value comes from MRI, patient metadata, and their combination when predicting next-visit cognitive decline.
- **Users:** the project team and course instructors.
- **Out of scope:** clinical diagnosis, individual prognosis, screening, treatment decisions, or other real-patient decision-making. These models are research prototypes trained on 178 visit pairs from one research site.

## Factors

- **Groups evaluated:** sex (female, male) and age band at visit t (<70, 70-79, 80+).
- **Other relevant factors not available:** race and ethnicity. Scanner variation is not evaluated because all scans come from one 1.5 T scanner. Handedness does not vary because all participants are right-handed.
- **Instrumentation:** raw scans are not skull-stripped or registered. Nineteen of 373 sessions are flagged for possible motion based on disagreement between repeated scans. The SNR threshold did not flag any sessions. Flagged sessions are retained for sensitivity analysis.

## Metrics

- **Primary:** ROC-AUC, which is threshold-independent and useful for comparing ranking performance with a 14% positive class.
- **Secondary:** PR-AUC, recall, precision, and F1 at a 0.5 threshold. Recall and F1 are emphasized because decline is the minority class. Accuracy is included for completeness, but always predicting "stable" already gives about 86% accuracy.
- **Calibration and fairness (monitoring):** Brier score, 5-bin calibration table, and ROC-AUC by subgroup (`src/monitoring/drift.py`).
- **Variation:** pooled out-of-fold predictions across 5 patient-grouped folds. With only 25 declines in training, small performance differences should be interpreted cautiously.

## Evaluation data

Patient-grouped 5-fold cross-validation on the training split: 178 visit pairs, 119 patients, 25 declines (14.0%).

No patient appears in more than one fold.

The 45-pair held-out test split contains 31 patients and 6 declines and is reserved for the final model comparison.

## Training data

`data/processed/oasis2_visit_pairs.csv` (dataset card version 2.0, `reports/dataset_card.md`), using the training split only, plus the MRI volumes with each pair's earlier visit.

Metadata features are standardized with training-fold statistics inside each fold.

## Quantitative analyses

### Overall Performance
*Patient-grouped 5-fold cross-validation on the training set*

| Model | Inputs | ROC-AUC | PR-AUC | Recall | Precision | F1 | Accuracy |
|---|---|---|---|---|---|---|---|
| Dummy (prior) | none | 0.496 | 0.140 | 0.00 | 0.000 | 0.000 | 0.860 |
| Logistic regression | metadata | 0.578 | 0.180 | 0.40 | 0.152 | 0.220 | 0.601 |
| Random forest | tabular MRI measures | 0.620 | 0.228 | 0.56 | 0.250 | 0.346 | 0.702 |
| Gradient boosting, tuned (30 Optuna trials) | metadata | 0.655 | 0.286 | 0.40 | 0.222 | 0.286 | 0.719 |
| Gradient boosting, tuned | metadata + MRI scan measure | 0.648 | 0.314 | 0.28 | 0.333 | 0.304 | 0.820 |
| **Model 1:** 3D CNN | MRI volume | 0.527 | 0.187 | 0.52 | 0.133 | 0.211 | 0.455 |
| **Model 3:** 3D CNN + metadata | MRI volume + metadata | 0.517 | 0.203 | 0.48 | 0.148 | 0.226 | 0.539 |

Untuned baselines come from `notebooks/02_baseline_models.ipynb` (`reports/baseline_results.csv`). Tuned results come from `reports/tuning_results.csv`. These tuned scores may be somewhat optimistic because the same cross-validation folds were used for both hyperparameter selection and scoring.

CNN results come from `reports/cnn_results.csv`. 

Because the positive rate is approximately 14%, a random ranking has a PR-AUC near 0.14.

### Subgroup Results
*CNN out-of-fold predictions*

| Model | Female | Male | Age <70 | Age 70-79 | Age 80+ | Brier | Monitoring status |
|---|---|---|---|---|---|---|---|
| Model 1 (MRI-only) | 0.617 | 0.416 | 0.594 | 0.444 | 0.625 | 0.275 | Alert: ROC-AUC < 0.60, subgroup gap 0.20 |
| Model 3 (multimodal) | 0.592 | 0.429 | 0.566 | 0.400 | 0.644 | 0.274 | Alert: ROC-AUC < 0.60, subgroup gap 0.24 |

Subgroup ROC-AUC values come from reports/monitoring_report.json.

Each subgroup contains only 5 to 14 declines, so these differences are too unstable to support conclusions about unequal model performance. They are recorded as monitoring signals so that later versions can be compared.

The Brier score is worse than predicting the base rate (approximately 0.12). The class-weighted loss increases predicted probabilities for the minority class, so the current outputs should not be interpreted as calibrated probabilities without additional calibration.

### Compute

| Model | Mean epoch (s) | 5-fold CV, 10 epochs (min) | Hardware |
|---|---|---|---|
| Model 1 (MRI-only) | 7.5 | 6.3 | Apple M2 CPU, 8 GB RAM |
| Model 3 (multimodal) | 10.8 | 9.0 | Apple M2 CPU, 8 GB RAM |

## Ethical considerations

- OASIS data are de-identified and used under the OASIS Data Use Agreement. Raw MRI scans are not redistributed.
- These models are not designed or validated for clinical use. Their outputs should not be interpreted as diagnoses, treatment recommendations, or reliable predictions for individual patients.
- Could lead to misleading conclusions. This is one reason individual-level use is explicitly outside the intended scope.
- Subgroup sizes are small, with only 25 declines in the training data overall. Current subgroup metrics therefore cannot establish whether performance is equitable across demographic groups.
- The dataset comes from one research site and does not include race or ethnicity information, limiting the ability to evaluate generalizability.

## Caveats and recommendations

- **Current CNN prototypes do not outperform the tabular baselines.** With 178 training pairs and only 25 declines, the CNNs are likely overfitting noise. Planned improvements include hyperparameter tuning (`reports/experiment_plan.md`), skull stripping, image registration, and pretrained encoders.
- The tuned metadata model currently provides the strongest ROC-AUC at 0.655, but this result must still be confirmed on the untouched held-out test set.
- The 0.5 classification threshold has not been tuned. Recall, precision, and F1 will change with the selected threshold, so ROC-AUC and PR-AUC are the primary metrics for model comparison.
- CDR changes in steps of 0.5, making the binary decline target relatively coarse. Five pairs with a decrease in CDR are still labeled stable under the current target definition.
- The prediction horizon varies substantially, from 182 to 1,707 days between visits. `days_to_next` is available to the metadata models but not to Model 1.
- MRI preprocessing remains limited. Current volumes are resized and intensity-normalized, but they are not yet skull-stripped or registered to a shared anatomical template.
- Final conclusions should be based on the held-out test evaluation rather than the current cross-validation results alone.
