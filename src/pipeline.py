"""Run the whole project end to end, one script per step, in CRISP-DM order.

Each step is an ordinary script that can also be run on its own
(``python -m <module>``); this runner calls them in order as separate
processes, stops at the first failure, and writes everything they print to
``reports/pipeline_run.txt`` so the outputs of a run are kept (a partial
run with ``--only`` or ``--from`` is appended to it).

Steps:
    checkpoint1     Business & data understanding on the raw CSV
    mri-tables      Raw MRI archives -> per-scan / per-session tables   (needs data/raw/)
    dataset         Clinical CSV + MRI sessions -> ML-ready visit pairs
    eda             EDA report and figures (Checkpoint 2)
    volumes         Raw MRI archives -> 64^3 CNN inputs                 (needs data/raw/)
    baselines       Untuned baselines (Model 2 and tabular MRI measures)
    cnn-mri         Model 1: 3D CNN, MRI only (grouped CV, class-weighted loss)
    cnn-multimodal  Model 3: 3D CNN + metadata (grouped CV, class-weighted loss)
    cnn-mri-os      Model 1 with oversampled declines (balanced sampler)
    cnn-multimodal-os  Model 3 with oversampled declines (balanced sampler)
    tuning          Optuna tuning of the tabular models
    imbalance       Class weights vs. over-/under-sampling vs. SMOTE (repeated CV)
    comparison      Cross-validated comparison figure of every model
    monitoring      Data quality, drift, calibration, subgroups
    final-eval      One-time evaluation on the held-out test patients
    nested-cv       Nested CV of the whole protocol on all 150 patients
    oasis3-dataset  OASIS-3 tables -> visit pairs in the OASIS-2 format     (needs OASIS-3)
    external-eval   Locked model on OASIS-3: external test + drift monitoring (needs OASIS-3)

Everything before ``final-eval`` uses the training patients only. The two
OASIS-3 steps are skipped with a note when the OASIS-3 tables are not in
``data/raw/`` (they need a separate OASIS data-use agreement).
Experiments are tracked in Weights & Biases (offline by default; after
``wandb login``, upload with ``wandb sync wandb/`` or pass ``--wandb online``).

Usage:
    python -m src.pipeline                          # everything (~30 min on an M2 laptop)
    python -m src.pipeline --list                   # show the steps
    python -m src.pipeline --from baselines         # resume from one step
    python -m src.pipeline --only tuning comparison # run selected steps
    python -m src.pipeline --skip-mri               # reuse the MRI tables and volumes
                                                    # already on disk (no raw archives)
    python -m src.pipeline --wandb disabled         # no experiment tracking
"""

import argparse
import subprocess
import sys
import time
from datetime import datetime

from src import config

LOG_FILE = config.REPORTS_DIR / "pipeline_run.txt"

# (name, module, extra arguments, reads the raw MRI archives, logs to W&B)
STEPS = [
    ("checkpoint1", "src.visualization.checkpoint1_eda", [], False, False),
    ("mri-tables", "src.data.make_mri_dataset", [], True, False),
    ("dataset", "src.data.make_dataset", [], False, False),
    ("eda", "src.visualization.eda_report", [], False, False),
    ("volumes", "src.data.make_mri_volumes", [], True, False),
    ("baselines", "src.models.baselines", [], False, True),
    ("cnn-mri", "src.models.train_cnn", ["--model", "mri"], False, True),
    ("cnn-multimodal", "src.models.train_cnn", ["--model", "multimodal"], False, True),
    ("cnn-mri-os", "src.models.train_cnn", ["--model", "mri", "--sampler", "balanced"],
     False, True),
    ("cnn-multimodal-os", "src.models.train_cnn",
     ["--model", "multimodal", "--sampler", "balanced"], False, True),
    ("tuning", "src.models.tune", ["--trials", "30"], False, True),
    ("imbalance", "src.models.imbalance", ["--repeats", "5"], False, True),
    ("comparison", "src.visualization.model_comparison", [], False, False),
    ("monitoring", "src.monitoring.drift", [], False, False),
    ("final-eval", "src.models.final_evaluation", [], False, False),
    ("nested-cv", "src.models.nested_cv", ["--trials", "30"], False, True),
    ("oasis3-dataset", "src.data.make_oasis3_dataset", [], False, False),
    ("external-eval", "src.models.external_validation", [], False, False),
]
OASIS3_STEPS = {"oasis3-dataset", "external-eval"}
OASIS3_MARKER = "OASIS3_UDSb4_cdr.csv"
STEP_NAMES = [name for name, *_ in STEPS]


def select_steps(args: argparse.Namespace) -> list[tuple]:
    """Apply --from, --only and --skip-mri to the step list."""
    steps = STEPS
    if args.only:
        steps = [s for s in steps if s[0] in args.only]
    elif args.start:
        steps = steps[STEP_NAMES.index(args.start):]
    if args.skip_mri:
        steps = [s for s in steps if not s[3]]
    if not any(config.RAW_DIR.rglob(OASIS3_MARKER)):
        skipped = [s[0] for s in steps if s[0] in OASIS3_STEPS]
        if skipped:
            print(f"OASIS-3 tables not found in data/raw/: skipping {', '.join(skipped)}.")
        steps = [s for s in steps if s[0] not in OASIS3_STEPS]
    return steps


def check_inputs(steps: list[tuple]) -> None:
    """Fail early, before any long step, when a required input is missing."""
    if any(step[3] for step in steps):
        missing = [p.name for p in config.MRI_ARCHIVES if not p.exists()]
        if missing:
            sys.exit(f"Missing {missing} in data/raw/. Download them from OASIS, "
                     "or run with --skip-mri to reuse the MRI files already built.")
    names = {s[0] for s in steps}
    if names & {"cnn-mri", "cnn-multimodal", "final-eval"} and "volumes" not in names \
            and not config.MRI_VOLUMES.exists():
        sys.exit(f"{config.MRI_VOLUMES} does not exist: run the 'volumes' step first.")


def run_step(name: str, module: str, extra: list[str], log) -> float:
    """Run one step as ``python -m module``, echoing and logging its output."""
    command = [sys.executable, "-u", "-m", module, *extra]
    header = f"\n{'=' * 78}\n[{name}] python -m {module} {' '.join(extra)}\n{'=' * 78}\n"
    print(header, end="")
    log.write(header)
    start = time.perf_counter()
    process = subprocess.Popen(command, cwd=config.PROJECT_ROOT, stdout=subprocess.PIPE,
                               stderr=subprocess.STDOUT, text=True)
    for line in process.stdout:
        print(line, end="")
        log.write(line)
        log.flush()
    if process.wait() != 0:
        raise RuntimeError(f"Step '{name}' failed (exit code {process.returncode}).")
    return time.perf_counter() - start


def main() -> None:
    """Run the selected steps in order and print a timing summary."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0],
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--from", dest="start", choices=STEP_NAMES,
                        help="start at this step and run the rest")
    parser.add_argument("--only", nargs="+", choices=STEP_NAMES, help="run only these steps")
    parser.add_argument("--skip-mri", action="store_true",
                        help="skip the steps that read the raw MRI archives")
    parser.add_argument("--wandb", choices=["online", "offline", "disabled"], default="offline",
                        help="experiment tracking mode passed to the modeling steps")
    parser.add_argument("--list", action="store_true", help="list the steps and exit")
    args = parser.parse_args()

    if args.list:
        for name, module, extra, needs_raw, _ in STEPS:
            print(f"{name:<15} python -m {module} {' '.join(extra)}"
                  f"{'   (needs data/raw/)' if needs_raw else ''}")
        return

    steps = select_steps(args)
    check_inputs(steps)
    config.REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    timings = []
    # A partial run (--only / --from) is appended, so the log of the last full run is kept.
    with LOG_FILE.open("a" if args.only or args.start else "w") as log:
        log.write(f"Pipeline run started {datetime.now().isoformat(timespec='seconds')}\n"
                  f"Steps: {', '.join(s[0] for s in steps)}\n")
        for name, module, extra, _, tracked in steps:
            extra = extra + (["--wandb", args.wandb] if tracked else [])
            timings.append((name, run_step(name, module, extra, log)))
        summary = "\n".join(f"  {name:<15} {seconds / 60:5.1f} min" for name, seconds in timings)
        total = sum(seconds for _, seconds in timings) / 60
        footer = f"\n{'=' * 78}\nAll steps finished.\n{summary}\n  {'total':<15} {total:5.1f} min\n"
        print(footer)
        log.write(footer)
    print(f"Full output saved to {LOG_FILE}")


if __name__ == "__main__":
    main()
