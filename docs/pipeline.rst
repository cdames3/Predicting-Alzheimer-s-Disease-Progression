Pipeline
========

Every step is a script in ``src/``. One command runs them all, in order,
from the repository root:

.. code-block:: bash

   pip install -r requirements.txt
   python -m src.pipeline            # all steps (~30 min on an M2 laptop CPU)
   python -m src.pipeline --list     # show the steps
   python -m src.pipeline --from tuning
   python -m src.pipeline --only final-eval external-eval
   python -m src.pipeline --skip-mri # reuse MRI tables/volumes already built

The runner (:mod:`src.pipeline`) starts each step as ``python -m <module>``,
stops at the first failure, and writes everything printed to
``reports/06_final/pipeline_run.txt``.

Steps
-----

=================  =====================================  ==========================================
Step               Module                                 Purpose
=================  =====================================  ==========================================
checkpoint1        src.visualization.checkpoint1_eda      Data quality and first EDA (raw CSV)
mri-tables         src.data.make_mri_dataset              Raw MRI archives -> scan/session tables
dataset            src.data.make_dataset                  Visit pairs, target, patient-level split
eda                src.visualization.eda_report           EDA report (Checkpoint 2)
volumes            src.data.make_mri_volumes              64^3 CNN inputs
baselines          src.models.baselines                   Untuned baselines (Model 2)
cnn-mri            src.models.train_cnn                   Model 1, class-weighted loss
cnn-multimodal     src.models.train_cnn                   Model 3, class-weighted loss
cnn-mri-os         src.models.train_cnn                   Model 1, oversampled declines
cnn-multimodal-os  src.models.train_cnn                   Model 3, oversampled declines
tuning             src.models.tune                        Optuna, 30 trials per model
imbalance          src.models.imbalance                   Weights vs. over/under-sampling vs. SMOTE
comparison         src.visualization.model_comparison     CV comparison of every model
monitoring         src.monitoring.drift                   Quality, drift, calibration, subgroups
final-eval         src.models.final_evaluation            One-time held-out test (31 patients)
nested-cv          src.models.nested_cv                   Nested CV of the protocol (150 patients)
oasis3-dataset     src.data.make_oasis3_dataset           OASIS-3 visit pairs (external cohort)
external-eval      src.models.external_validation         Locked model on OASIS-3 + monitoring
=================  =====================================  ==========================================

Validation protocol
-------------------

1. Patient-level split (seed 42): 119 training patients, 31 test patients.
2. All development (baselines, CNNs, tuning, imbalance strategies, model
   selection) uses patient-grouped 5-fold CV inside the training patients.
3. The selected model is refit on all training patients and scored **once**
   on the test patients (``final-eval``).
4. Nested CV repeats steps 2-3 five times over all 150 patients, so every
   decline is scored by a model that never saw that patient.
5. OASIS-3 is an external cohort: the locked model is scored without any
   refit, and the monitoring checks run on it as a new batch.

Experiment tracking
-------------------

Modeling steps log to the team Weights & Biases project
(``ds-capstone-group-5/predicting-alzheimers-progression``). The runner uses
offline mode by default (``--wandb``); after ``wandb login``, upload with
``wandb sync wandb/`` or run with ``--wandb online``.
