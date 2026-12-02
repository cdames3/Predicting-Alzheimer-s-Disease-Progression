"""Create demo files for the Data Monitoring page from the held-out test patients.

Writes two CSVs:
* data/live/incoming/demo_batch.csv   test features, no outcomes. The running app
  picks this file up automatically (folder intake).
* data/live/demo_outcomes.csv         their next-visit CDR, to upload in the
  "Add outcomes" tab, which turns on the performance, calibration and fairness checks.

Use this only after the final evaluation is done: it shows the test patients' outcomes
to the monitoring checks.

Usage:
    python -m src.monitoring.make_demo_batch
"""

import pandas as pd

from src import config


def main() -> None:
    root = config.ML_READY_CSV.resolve()
    while root.name != "data" and root != root.parent:
        root = root.parent
    live = root / "live"
    (live / "incoming").mkdir(parents=True, exist_ok=True)

    pairs = pd.read_csv(config.ML_READY_CSV)
    test = pairs[pairs["split"] == "test"].copy()
    features = config.MODEL_METADATA_FEATURES

    batch = test[["subject_id", *features]].assign(source_site="OASIS-2")
    batch.to_csv(live / "incoming" / "demo_batch.csv", index=False)

    outcomes = test[["subject_id", "days_since_baseline"]].copy()
    outcomes["cdr_next"] = test["cdr_next"] if "cdr_next" in test else \
        test["cdr"] + 0.5 * test[config.TARGET_COLUMN]   # rise of one CDR step if declined
    outcomes.to_csv(live / "demo_outcomes.csv", index=False)
    print(f"Wrote {len(batch)} rows to {live / 'incoming' / 'demo_batch.csv'}")
    print(f"Wrote outcomes to {live / 'demo_outcomes.csv'}")


if __name__ == "__main__":
    main()
