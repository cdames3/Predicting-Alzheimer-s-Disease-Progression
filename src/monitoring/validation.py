"""Validation of new visit-pair data before it is scored or monitored.

No software can prove that a row belongs to a real person. What this module does is
the next best thing, in two layers:

1. Provenance: every row must carry a de-identified patient ID and the source it came
   from, and (optionally) the source must be on an allow-list. The Streamlit page adds
   a login and records who uploaded each batch.
2. Plausibility: values must be possible (hard limits), internally consistent (the
   change features must agree with each other), consistent with the same patient's
   earlier visits, and not unusual compared with the patients the model was trained on.

Every row gets one of three statuses:

* ``rejected``    impossible or incomplete; never scored or monitored
* ``quarantined`` possible but suspicious; waits for a person to approve or reject it
* ``accepted``    passed every check; scored and included in monitoring

Suspicious rows are quarantined instead of deleted on purpose: extreme values such as
an MMSE of 4 belong to real patients with severe dementia (see report, Section 2.6).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest

DAYS_PER_YEAR = 365.25

ID_COLUMN = "subject_id"          # de-identified patient ID (e.g. OAS2_0018)
SOURCE_COLUMN = "source_site"     # where the data came from (clinic / study site)
VISIT_KEY = [ID_COLUMN, "days_since_baseline"]  # one row per patient visit

VALID_CDR = (0.0, 0.5, 1.0, 2.0, 3.0)
BINARY_COLUMNS = ("sex_male", "has_prev_visit", "ses_imputed")

# Physically or clinically impossible outside these limits -> rejected
HARD_LIMITS = {
    "age": (18, 110),
    "educ": (0, 30),
    "ses": (1, 5),
    "mmse": (0, 30),
    "etiv": (1000, 2200),   # same as drift.VALID_RANGES
    "nwbv": (0.50, 0.90),   # same as drift.VALID_RANGES
    "days_since_baseline": (0, 20_000),
    "days_to_next": (1, 5_000),
    "days_since_prev": (0, 5_000),
}

# Possible, but outside what the model saw in training (same ranges as the app form)
# -> quarantined, because the prediction would be an extrapolation
SOFT_LIMITS = {
    "age": (60, 100),
    "educ": (6, 23),
    "etiv": (1100, 2000),
    "nwbv": (0.64, 0.85),
    "days_to_next": (180, 1700),
}

# Same patient across visits: age at the first visit may differ by at most this much
MAX_BASELINE_AGE_SPREAD = 1.5  # years (ages are whole numbers, so allow rounding)

# Anomaly detector: flag rows less typical than this share of training rows
ANOMALY_QUANTILE = 0.01


class SchemaError(ValueError):
    """The uploaded file is missing required columns, so no row can be checked."""


def required_columns(features: list[str]) -> list[str]:
    return [ID_COLUMN, SOURCE_COLUMN, *features]


def check_schema(batch: pd.DataFrame, features: list[str]) -> None:
    missing = [c for c in required_columns(features) if c not in batch.columns]
    if missing:
        raise SchemaError("Missing required columns: " + ", ".join(missing))


@dataclass
class AnomalyDetector:
    """Isolation forest fit on the training patients' features.

    A row is flagged when its normality score is lower than that of 99% of the
    training rows, i.e. it does not look like any patient the model has seen.
    """

    features: list[str]
    random_state: int = 42

    def fit(self, reference: pd.DataFrame) -> "AnomalyDetector":
        self.forest_ = IsolationForest(n_estimators=300, random_state=self.random_state)
        X = reference[self.features].to_numpy(dtype=float)
        self.forest_.fit(X)
        self.cutoff_ = float(np.quantile(self.forest_.score_samples(X), ANOMALY_QUANTILE))
        return self

    def is_anomaly(self, rows: pd.DataFrame) -> np.ndarray:
        scores = self.forest_.score_samples(rows[self.features].to_numpy(dtype=float))
        return scores < self.cutoff_


class _Reasons:
    """Collects reasons per row; the worst reason decides the status."""

    def __init__(self, index: pd.Index):
        self.reject = {i: [] for i in index}
        self.quarantine = {i: [] for i in index}

    def add(self, mask: pd.Series, reason: str, level: str) -> None:
        target = self.reject if level == "reject" else self.quarantine
        for i in mask[mask.fillna(False).astype(bool)].index:
            target[i].append(reason)

    def status(self, i) -> tuple[str, str]:
        if self.reject[i]:
            return "rejected", "; ".join(self.reject[i] + self.quarantine[i])
        if self.quarantine[i]:
            return "quarantined", "; ".join(self.quarantine[i])
        return "accepted", ""


def validate_batch(
    batch: pd.DataFrame,
    features: list[str],
    reference: pd.DataFrame,
    history: pd.DataFrame | None = None,
    detector: AnomalyDetector | None = None,
    allowed_sources: set[str] | None = None,
) -> pd.DataFrame:
    """Check a batch of new visit pairs.

    Parameters
    ----------
    batch : new rows, one per visit pair, with the model features plus
        ``subject_id`` and ``source_site`` (and optionally the label).
    features : the model's input columns (config.MODEL_METADATA_FEATURES).
    reference : the training rows, used to spot copies of training records.
    history : rows received earlier (accepted or quarantined), used for duplicate
        and same-patient consistency checks.
    detector : a fitted AnomalyDetector, or None to skip the anomaly check.
    allowed_sources : if given, rows from any other source are rejected.

    Returns
    -------
    A copy of ``batch`` with ``validation_status`` and ``validation_reasons`` columns.
    """
    check_schema(batch, features)
    df = batch.copy().reset_index(drop=True)
    df[ID_COLUMN] = df[ID_COLUMN].astype("string").str.strip()
    df[SOURCE_COLUMN] = df[SOURCE_COLUMN].astype("string").str.strip()
    for col in features:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    r = _Reasons(df.index)

    # ---------------------------------------------------------------- provenance
    r.add(df[ID_COLUMN].isna() | (df[ID_COLUMN] == ""), "missing patient ID", "reject")
    r.add(df[SOURCE_COLUMN].isna() | (df[SOURCE_COLUMN] == ""), "missing source", "reject")
    if allowed_sources:
        known = df[SOURCE_COLUMN].isin(list(allowed_sources))
        r.add(~known & df[SOURCE_COLUMN].notna(), "source not on the allow-list", "reject")

    # ---------------------------------------------------------------- completeness
    for col in features:
        r.add(df[col].isna(), f"missing or non-numeric {col}", "reject")

    # ---------------------------------------------------------------- hard limits
    for col, (lo, hi) in HARD_LIMITS.items():
        if col in df:
            r.add((df[col] < lo) | (df[col] > hi), f"{col} impossible ({lo}-{hi})", "reject")
    r.add(~df["cdr"].isin(VALID_CDR) & df["cdr"].notna(), "CDR not 0/0.5/1/2/3", "reject")
    for col in BINARY_COLUMNS:
        if col in df:
            r.add(~df[col].isin([0, 1]) & df[col].notna(), f"{col} must be 0 or 1", "reject")
    for col in ("mmse", "ses"):
        r.add((df[col] % 1 != 0) & df[col].notna(), f"{col} must be a whole number", "reject")

    # ---------------------------------------------------------------- internal consistency
    first = df["has_prev_visit"] == 0
    change_cols = ["days_since_prev", "mmse_change_prev", "nwbv_change_prev",
                   "cdr_change_prev", "mmse_rate_prev", "nwbv_rate_prev"]
    r.add(first & (df[change_cols].abs().sum(axis=1) > 0),
          "first visit but change values are not 0", "reject")
    later = df["has_prev_visit"] == 1
    r.add(later & (df["days_since_prev"] <= 0), "follow-up visit with 0 days since previous", "reject")
    r.add(later & (df["days_since_baseline"] < df["days_since_prev"]),
          "days since first visit < days since previous visit", "reject")

    prev_mmse = df["mmse"] - df["mmse_change_prev"]
    prev_cdr = df["cdr"] - df["cdr_change_prev"]
    prev_nwbv = df["nwbv"] - df["nwbv_change_prev"]
    r.add(later & ((prev_mmse < 0) | (prev_mmse > 30)), "implied previous MMSE outside 0-30", "reject")
    r.add(later & ~prev_cdr.round(1).isin(VALID_CDR), "implied previous CDR is not a valid rating", "reject")
    r.add(later & ((prev_nwbv < HARD_LIMITS["nwbv"][0]) | (prev_nwbv > HARD_LIMITS["nwbv"][1])),
          "implied previous nWBV impossible", "reject")

    years = (df["days_since_prev"] / DAYS_PER_YEAR).where(later)
    for change, rate, label in (("mmse_change_prev", "mmse_rate_prev", "MMSE"),
                                ("nwbv_change_prev", "nwbv_rate_prev", "nWBV")):
        expected = df[change] / years
        bad = later & ~np.isclose(df[rate], expected, rtol=0.05, atol=1e-3)
        r.add(bad, f"{label} yearly rate does not match change / years", "quarantine")

    # ---------------------------------------------------------------- plausibility
    for col, (lo, hi) in SOFT_LIMITS.items():
        r.add((df[col] < lo) | (df[col] > hi), f"{col} outside training range ({lo}-{hi})", "quarantine")
    r.add((df["mmse"] >= 27) & (df["cdr"] >= 2), "near-perfect MMSE with moderate/severe CDR", "quarantine")
    r.add((df["mmse"] <= 15) & (df["cdr"] == 0), "very low MMSE with CDR 0", "quarantine")
    r.add(later & (df["cdr_change_prev"].abs() >= 2), "CDR changed by 2+ since previous visit", "quarantine")
    r.add(later & (df["mmse_rate_prev"].abs() > 10), "MMSE changing > 10 points per year", "quarantine")
    r.add(later & (df["nwbv_rate_prev"] > 0.01), "brain volume growing > 0.01 per year", "quarantine")

    # ---------------------------------------------------------------- duplicates
    dup_in_batch = df.duplicated(subset=VISIT_KEY, keep="first")
    r.add(dup_in_batch, "duplicate visit inside this file", "reject")
    if history is not None and not history.empty:
        seen = set(map(tuple, history[VISIT_KEY].astype({ID_COLUMN: "string"}).itertuples(index=False)))
        already = pd.Series([tuple(k) in seen for k in df[VISIT_KEY].itertuples(index=False)],
                            index=df.index)
        r.add(already, "visit already received", "reject")

    # Exact copy of a training record (same features): a common sign of copied/fake data
    ref_keys = set(map(tuple, reference[features].round(6).itertuples(index=False)))
    copied = pd.Series([tuple(x) in ref_keys for x in df[features].round(6).itertuples(index=False)],
                       index=df.index)
    r.add(copied, "identical to a training record", "quarantine")

    # ---------------------------------------------------------------- same patient over time
    _check_patient_consistency(df, history, r)

    # ---------------------------------------------------------------- unusual combination
    if detector is not None:
        clean = df[features].notna().all(axis=1)
        if clean.any():
            flags = pd.Series(False, index=df.index)
            flags[clean] = detector.is_anomaly(df[clean])
            r.add(flags, "unusual combination of values (anomaly check)", "quarantine")

    statuses = [r.status(i) for i in df.index]
    df["validation_status"] = [s for s, _ in statuses]
    df["validation_reasons"] = [m for _, m in statuses]
    return df


def _check_patient_consistency(df: pd.DataFrame, history: pd.DataFrame | None, r: _Reasons) -> None:
    """Sex and education must not change, and age must move with visit time."""
    cols = [ID_COLUMN, "sex_male", "educ", "age", "days_since_baseline"]
    parts = [df[cols].assign(_row=df.index)]          # _row = position in the new batch
    if history is not None and not history.empty and set(cols) <= set(history.columns):
        old = history[cols].copy()
        old[ID_COLUMN] = old[ID_COLUMN].astype("string")
        parts.append(old.assign(_row=-1))               # -1 = earlier visit, not in this batch
    allv = pd.concat(parts, ignore_index=True).dropna(subset=cols)
    if allv.empty:
        return
    allv["baseline_age"] = allv["age"] - allv["days_since_baseline"] / DAYS_PER_YEAR

    g = allv.groupby(ID_COLUMN)
    checks = (
        (g["sex_male"].transform("nunique") > 1, "sex differs from this patient's other visits"),
        (g["educ"].transform("nunique") > 1, "education differs from this patient's other visits"),
        (g["baseline_age"].transform(lambda s: s.max() - s.min()) > MAX_BASELINE_AGE_SPREAD,
         "age does not match time between this patient's visits"),
    )
    for mask, reason in checks:
        rows = allv.loc[mask & (allv["_row"] >= 0), "_row"].astype(int)
        r.add(pd.Series(df.index.isin(rows), index=df.index), reason, "quarantine")


def summarize(validated: pd.DataFrame) -> dict[str, int]:
    counts = validated["validation_status"].value_counts()
    return {s: int(counts.get(s, 0)) for s in ("accepted", "quarantined", "rejected")}
