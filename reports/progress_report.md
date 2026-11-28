# Progress Report: Changes Since the Last Update Meeting

**DSCI 4350 · Group 5** · Christina Dames, Cinthia Ochoa Torre, Rayna Alexandre-Petrie
**Repository:** https://github.com/cdames3/Predicting-Alzheimer-s-Disease-Progression (branch `full-pipeline`)

This report lists each point from the meeting and what we changed. Full details and every number are in `reports/model_card.md`; the complete console output of the final run is in `reports/pipeline_run.txt`.

## 1. "The code must live in scripts, not notebooks"

- Every step is now a documented script in `src/` (module docstrings, function docstrings, a Sphinx API reference in `docs/`).
- One command runs the whole project in order: `python -m src.pipeline` (18 steps, about 85 minutes on a laptop CPU). It stops at the first failure and saves all output to `reports/pipeline_run.txt`. Steps can be run alone (`--only`, `--from`, `--list`).
- Logic that existed only in notebooks was moved into scripts: Checkpoint 1 data understanding (`src/visualization/checkpoint1_eda.py`), the baselines (`src/models/baselines.py`), and the test-set figures (`src/models/final_evaluation.py`).
- The notebooks that remain (`CheckPoint_1/`, `notebooks/02_baseline_models.ipynb`) are kept only as records of earlier sprints; nothing depends on them.

## 2. "Experiments must be tracked"

All modeling steps (baselines, CNNs, tuning, imbalance study, nested CV) log their configuration and results to our Weights & Biases project; tracking is on by default in the pipeline.

## 3. "Validate properly: CV to choose, retrain on all training data, then test on simulated unseen data"

| Level | What it is | Result (ROC-AUC, selected protocol) |
|---|---|---|
| Development | Patient-grouped 5-fold CV inside the 119 training patients; all tuning and model selection | 0.655 (optimistic; 0.597 ± 0.047 over 5 repeated CVs) |
| Locked test | Retrain on all training patients with the chosen settings; score **once** on 31 held-out patients | **0.769 [0.58, 0.92]** (only 6 declines, so the CI is wide) |
| Nested CV (new) | The whole protocol repeated inside 5 outer patient-grouped folds of all 150 patients; every one of the 31 declines is predicted by a model that never saw that patient | **0.667 [0.56, 0.76]** |
| External (new) | Locked model scored without refit on OASIS-3 (414 new participants, 52 declines) | **0.61 [0.53, 0.71]** after harmonizing brain-volume measures |

## 4. "Optimize with sampling strategies for the imbalance (weights, oversampling, SMOTE, augmentation)"

- **Tabular models** (`src/models/imbalance.py`): none, class weights, random oversampling, SMOTE-NC, and random undersampling, all applied only inside the training part of each fold, compared with 5 x 5 repeated grouped CV. Differences between strategies (0.59 to 0.62) are smaller than their standard deviations (0.02 to 0.06).
- **Nested CV** tunes the strategy together with the hyperparameters; it chose a resampling strategy in all 5 outer folds.
- **CNNs**: oversampling declines with a balanced sampler, combined with the existing flip and shift augmentation, did not improve over the class-weighted loss (0.507 vs. 0.520).
- **Conclusion:** the limit is the number of declines (25 in training), not how they are weighted. As discussed, the next remedy is a pretrained 3D MRI encoder, which we list as future work.

## 5. The 2 x 4 x 4 downsampling question

We checked the code. The Analyze header lists 256 x 256 x 128, but the data are stored with x varying fastest, so the array reads as (128, 256, 256). The first axis is the **sagittal slice axis (1.25 mm slices), not time**; we answered that incorrectly in the meeting. Averaging 2 x 4 x 4 blocks therefore gives 64 x 64 x 64 voxels of 2.5 x 4 x 4 mm (cubic in voxels, not in millimeters). See `load_volume` in `src/data/make_mri_dataset.py`.

## 6. Monitoring with new data (OASIS-3)

We received OASIS-3 access and used its clinical, demographic and FreeSurfer tables as a new batch (`src/data/make_oasis3_dataset.py`, `src/models/external_validation.py`); it is never used for training or tuning. The monitoring checks raise the expected alerts: label drift (7.7% vs. 14% declines, p < 0.001), feature drift in 8 of 18 inputs, and poor calibration (Brier 0.15 vs. 0.07 for the base rate). The model keeps some skill on the new cohort but would need recalibration or retraining before use there.

## 7. Deployment

The Streamlit app (`app/demo.py`) now reads the exact tuned model settings, flags patients at the threshold chosen on training data (0.18), and shows the held-out result. It is ready for Streamlit Community Cloud (`app/requirements.txt`); we will add the link and a QR code to the poster.

## Answer to our project question

Information from an earlier visit predicts whether the CDR will increase at the next visit better than chance on unseen patients (nested CV 0.67, held-out test 0.77, external cohort 0.61). Almost all of the signal comes from clinical data (MMSE, current CDR, recent change, age); raw MRI through a 3D CNN adds nothing at this sample size. The model is a research prototype, not a clinical tool.

## Next steps (Showcase)

Register and finish the poster early for your review; add the deployed app link; if time allows, test a pretrained MRI encoder and recalibrate the risk scores.
