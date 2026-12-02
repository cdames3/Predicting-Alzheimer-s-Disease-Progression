"""Build OASIS-3 visit pairs in the same format as the OASIS-2 dataset (external test set).

OASIS-3 is a separate, larger cohort (Knight ADRC) that the models never saw.
It is used to test the locked OASIS-2 model on new patients and to monitor
drift, not for training or tuning.

OASIS-2 visits are MRI sessions with same-day clinical scores, so OASIS-3
"visits" are built the same way:

1. Each FreeSurfer-processed MRI session (QC passed; ``Quarantined`` dropped)
   is matched to the nearest clinical assessment (CDR, MMSE; UDS form B4)
   of the same participant within ``MAX_MATCH_DAYS``. Several sessions
   matched to one assessment keep only the first.
2. Missing MMSE is filled from the participant's previous visit (as in
   OASIS-2).
3. eTIV = FreeSurfer ``IntraCranialVol`` in cm³. nWBV = brain tissue
   volume / intracranial volume, with brain tissue = total gray + cortical
   white matter + cerebellar white matter + brain stem. Visits with an
   implausible nWBV (outside 0.55 to 0.90) are dropped.
4. Change features vs. the previous visit and the pairs (visit t, next visit)
   are computed exactly like ``src.data.make_dataset``; target = CDR goes up.
5. The population is matched to what the model was trained on: age 60 or
   older at visit t, and a time to the next visit within the OASIS-2 range
   (182 to 1,707 days).
6. SES is the Hollingshead scale (1 = highest) as in OASIS-2; missing SES is
   filled with the OASIS-2 training value and flagged (``ses_imputed``).

FreeSurfer nWBV is systematically lower than the OASIS-2 atlas-based nWBV
(different software, not different brains), so a second, *harmonized*
version rescales eTIV and nWBV (and the nWBV change features) to the
OASIS-2 training mean and SD. This uses no outcome labels.

Inputs: the OASIS-3 CSV tables downloaded into ``data/raw/`` (any folder
layout; files are found by name).
Outputs (``data/interim/``, not committed: OASIS-3 data-use terms):
    oasis3_visit_pairs.csv              raw mapped features
    oasis3_visit_pairs_harmonized.csv   eTIV / nWBV rescaled to OASIS-2

Usage:
    python -m src.data.make_oasis3_dataset
"""

import json

import numpy as np
import pandas as pd

from src import config
from src.data.make_dataset import DAYS_PER_YEAR

OASIS3_PAIRS = config.INTERIM_DIR / "oasis3_visit_pairs.csv"
OASIS3_PAIRS_HARMONIZED = config.INTERIM_DIR / "oasis3_visit_pairs_harmonized.csv"
FILES = {"cdr": "OASIS3_UDSb4_cdr.csv", "demographics": "OASIS3_demographics.csv",
         "freesurfer": "OASIS3_Freesurfer_output.csv"}

MAX_MATCH_DAYS = 180
MIN_AGE = 60
HORIZON_DAYS = (182, 1707)  # range of days_to_next in OASIS-2
NWBV_RANGE = (0.55, 0.90)
HARMONIZED_FEATURES = ["etiv", "nwbv"]


def find_file(name: str):
    """Locate one OASIS-3 table anywhere under data/raw/."""
    matches = sorted(config.RAW_DIR.rglob(name))
    if not matches:
        raise FileNotFoundError(f"{name} not found under {config.RAW_DIR}. Download the "
                                "OASIS-3 clinical, demographic and FreeSurfer tables first.")
    return matches[0]


def load_tables() -> dict[str, pd.DataFrame]:
    """Read the three OASIS-3 tables the model needs."""
    return {k: pd.read_csv(find_file(v), low_memory=False) for k, v in FILES.items()}


def mri_sessions(fs: pd.DataFrame) -> pd.DataFrame:
    """One row per usable MRI session with day, eTIV and nWBV."""
    fs = fs[fs["FS QC Status"].str.lower() != "quarantined"].copy()
    fs["mr_day"] = fs["MR_session"].str.extract(r"_d(\d+)$")[0].astype(int)
    brain = (fs["TotalGrayVol"] + fs["CorticalWhiteMatterVol"]
             + fs["Left-Cerebellum-White-Matter_volume"]
             + fs["Right-Cerebellum-White-Matter_volume"] + fs["Brain-Stem_volume"])
    fs["etiv"] = fs["IntraCranialVol"] / 1000.0
    fs["nwbv"] = brain / fs["IntraCranialVol"]
    fs = fs[fs["nwbv"].between(*NWBV_RANGE)]
    return fs.rename(columns={"Subject": "subject_id", "MR_session": "mri_id"})[
        ["subject_id", "mri_id", "mr_day", "etiv", "nwbv"]]


def match_clinical(sessions: pd.DataFrame, cdr: pd.DataFrame) -> pd.DataFrame:
    """Attach the nearest clinical assessment (within MAX_MATCH_DAYS) to each session."""
    clinical = cdr.rename(columns={"OASISID": "subject_id", "days_to_visit": "clin_day",
                                   "age at visit": "clin_age", "MMSE": "mmse",
                                   "CDRTOT": "cdr"})[
        ["subject_id", "clin_day", "clin_age", "mmse", "cdr"]].dropna(subset=["cdr"])
    merged = sessions.merge(clinical, on="subject_id")
    merged["gap"] = (merged["mr_day"] - merged["clin_day"]).abs()
    merged = (merged[merged["gap"] <= MAX_MATCH_DAYS]
              .sort_values(["subject_id", "mri_id", "gap"])
              .drop_duplicates("mri_id"))
    # One session per clinical assessment (the first), so visits do not repeat.
    merged = merged.sort_values(["subject_id", "mr_day"]).drop_duplicates(
        ["subject_id", "clin_day"])
    merged["age"] = merged["clin_age"] + (merged["mr_day"] - merged["clin_day"]) / DAYS_PER_YEAR
    return merged.drop(columns=["gap", "clin_age"])


def add_history(visits: pd.DataFrame) -> pd.DataFrame:
    """Visit numbering, MMSE fill, and change features (as in make_dataset)."""
    v = visits.sort_values(["subject_id", "mr_day"]).copy()
    v["mmse"] = v.groupby("subject_id")["mmse"].ffill()
    v = v.dropna(subset=["mmse"])
    by = v.groupby("subject_id")
    v["visit"] = by.cumcount() + 1
    v["days_since_baseline"] = v["mr_day"] - by["mr_day"].transform("min")
    v["has_prev_visit"] = (v["visit"] > 1).astype(int)
    prev = by[["mr_day", "mmse", "nwbv", "cdr"]].shift(1)
    v["days_since_prev"] = (v["mr_day"] - prev["mr_day"]).fillna(0).astype(int)
    years = v["days_since_prev"].replace(0, np.nan) / DAYS_PER_YEAR
    v["mmse_change_prev"] = (v["mmse"] - prev["mmse"]).fillna(0.0)
    v["nwbv_change_prev"] = (v["nwbv"] - prev["nwbv"]).fillna(0.0)
    v["cdr_change_prev"] = (v["cdr"] - prev["cdr"]).fillna(0.0)
    v["mmse_rate_prev"] = (v["mmse_change_prev"] / years).fillna(0.0)
    v["nwbv_rate_prev"] = (v["nwbv_change_prev"] / years).fillna(0.0)
    return v


def build_pairs(v: pd.DataFrame) -> pd.DataFrame:
    """Pair each visit with the next and label decline; keep the trained population."""
    by = v.groupby("subject_id")
    v = v.assign(cdr_next=by["cdr"].shift(-1),
                 days_to_next=by["mr_day"].shift(-1) - v["mr_day"])
    pairs = v.dropna(subset=["cdr_next"]).copy()
    pairs["days_to_next"] = pairs["days_to_next"].astype(int)
    pairs[config.TARGET_COLUMN] = (pairs["cdr_next"] > pairs["cdr"]).astype(int)
    keep = (pairs["age"] >= MIN_AGE) & pairs["days_to_next"].between(*HORIZON_DAYS)
    return pairs[keep]


def add_demographics(pairs: pd.DataFrame, demo: pd.DataFrame) -> pd.DataFrame:
    """Sex (GENDER 1 = male), education, SES; missing SES -> OASIS-2 training value."""
    d = demo.rename(columns={"OASISID": "subject_id", "EDUC": "educ", "SES": "ses"})
    d["sex_male"] = (d["GENDER"] == 1).astype(int)
    pairs = pairs.merge(d[["subject_id", "sex_male", "educ", "ses"]], on="subject_id")
    ses_fill = json.loads(config.ML_READY_METADATA.read_text())["imputation"]
    ses_fill = next(v for k, v in ses_fill.items() if "ses" in k.lower())
    ses_fill = ses_fill["value"] if isinstance(ses_fill, dict) else ses_fill
    pairs["ses_imputed"] = pairs["ses"].isna().astype(int)
    pairs["ses"] = pairs["ses"].fillna(ses_fill)
    return pairs.dropna(subset=["educ"])


def harmonize(pairs: pd.DataFrame) -> pd.DataFrame:
    """Rescale eTIV and nWBV to the OASIS-2 training mean/SD (no labels used).

    nWBV change and rate features are scaled by the same SD ratio as nWBV.
    """
    reference = pd.read_csv(config.ML_READY_CSV).query("split == 'train'")
    out = pairs.copy()
    for feature in HARMONIZED_FEATURES:
        ratio = reference[feature].std() / pairs[feature].std()
        out[feature] = (pairs[feature] - pairs[feature].mean()) * ratio + reference[feature].mean()
        if feature == "nwbv":
            out["nwbv_change_prev"] = pairs["nwbv_change_prev"] * ratio
            out["nwbv_rate_prev"] = pairs["nwbv_rate_prev"] * ratio
    return out


def main() -> None:
    """Build and save the raw and harmonized OASIS-3 visit pairs."""
    tables = load_tables()
    sessions = mri_sessions(tables["freesurfer"])
    visits = add_history(match_clinical(sessions, tables["cdr"]))
    pairs = add_demographics(build_pairs(visits), tables["demographics"])
    columns = ["subject_id", "mri_id", "visit"] + config.MODEL_METADATA_FEATURES + [
        "cdr_next", config.TARGET_COLUMN]
    pairs = pairs[columns].reset_index(drop=True)

    config.INTERIM_DIR.mkdir(parents=True, exist_ok=True)
    pairs.to_csv(OASIS3_PAIRS, index=False)
    harmonize(pairs).to_csv(OASIS3_PAIRS_HARMONIZED, index=False)

    print(f"MRI sessions usable: {len(sessions)}; visits with matched clinical data: {len(visits)}")
    print(f"Visit pairs: {len(pairs)} from {pairs['subject_id'].nunique()} participants; "
          f"declined: {pairs[config.TARGET_COLUMN].sum()} ({pairs[config.TARGET_COLUMN].mean():.1%})")
    print(pairs[config.MODEL_METADATA_FEATURES].describe().T[["mean", "std", "min", "max"]]
          .round(3).to_string())
    print(f"Saved {OASIS3_PAIRS} and {OASIS3_PAIRS_HARMONIZED.name}")


if __name__ == "__main__":
    main()
