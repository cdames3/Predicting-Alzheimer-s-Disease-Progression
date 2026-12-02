"""Checkpoint 1: business and data understanding on the raw OASIS-2 CSV.

Script version of ``CheckPoint_1/dsci-4350-project.ipynb``. It works on the
raw Kaggle copy of the clinical CSV (one row per visit), before any of the
data preparation in ``src/data/``:

1. Data quality: patients and visits, missing values, summary statistics,
   category counts (Group, Hand, CDR).
2. Target: pair each visit with the patient's next visit and label it
   declined (1) when the CDR goes up, stable (0) otherwise.
3. First EDA: brain volume vs. CDR and age, and the earlier-visit features
   of patients who later declined vs. stayed stable.

Outputs (in ``reports/01_business_data_understanding/``; the .png files go
in its ``figures/`` subfolder):
    data_quality.txt               every table printed below
    01_target_balance.png          stable vs. declined visit pairs
    02_nwbv_by_cdr.png             brain volume by dementia rating
    03_age_vs_nwbv.png             brain volume vs. age, colored by CDR
    04_nwbv_by_outcome.png         earlier-visit brain volume by outcome
    05_days_to_next_by_outcome.png time to the next visit by outcome

Usage:
    python -m src.visualization.checkpoint1_eda
"""

import io
from contextlib import redirect_stdout

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

from src import config

OUTPUT_DIR = config.UNDERSTANDING_DIR
FIGURE_DIR = config.UNDERSTANDING_FIGURES


def build_pairs(df: pd.DataFrame) -> pd.DataFrame:
    """Pair each visit with the patient's next one and label the outcome.

    The last visit of each patient has no next visit and is dropped.
    """
    df = df.sort_values(["Subject ID", "Visit"]).copy()
    df["CDR_next"] = df.groupby("Subject ID")["CDR"].shift(-1)
    df["days_to_next"] = df.groupby("Subject ID")["MR Delay"].shift(-1) - df["MR Delay"]
    pairs = df.dropna(subset=["CDR_next"]).copy()
    pairs["declined"] = (pairs["CDR_next"] > pairs["CDR"]).astype(int)
    return pairs


def data_quality(df: pd.DataFrame) -> None:
    """Print the data quality report (section 3 of the Checkpoint 1 notebook)."""
    print("=== Shape ===")
    print(df.shape)
    print("\n=== Patients and visits ===")
    print("Patients:", df["Subject ID"].nunique())
    print("Visits:", len(df))
    print("Patients by number of visits:")
    print(df["Subject ID"].value_counts().value_counts().sort_index().to_string())

    print("\n=== Missing values ===")
    missing = df.isnull().sum()
    print(pd.DataFrame({"missing": missing,
                        "percent": (missing / len(df) * 100).round(1)}).to_string())

    print("\n=== Summary statistics ===")
    print(df.describe().round(2).to_string())
    for column in ["Group", "Hand", "CDR"]:
        print(f"\n=== {column} ===")
        print(df[column].value_counts().sort_index().to_string())


def target_summary(pairs: pd.DataFrame) -> None:
    """Print the target balance and the feature means by outcome (sections 4-5)."""
    print("\n=== Target: stable (0) vs. declined (1) at the next visit ===")
    print("Visit pairs:", len(pairs))
    print(pairs["declined"].value_counts().sort_index().to_string())
    print(f"Decline rate: {pairs['declined'].mean() * 100:.1f}%")

    print("\n=== Earlier-visit nWBV median by outcome ===")
    print(pairs.groupby("declined")["nWBV"].median().round(3).to_string())

    features = ["Age", "EDUC", "SES", "MMSE", "CDR", "nWBV", "days_to_next"]
    print("\n=== Feature means by outcome ===")
    print(pairs.groupby("declined")[features].mean().round(2).to_string())

    print("\n=== Decline rate by CDR at the earlier visit ===")
    rate = pd.crosstab(pairs["CDR"], pairs["declined"])
    rate["decline_rate_%"] = (rate[1] / rate.sum(axis=1) * 100).round(1)
    print(rate.to_string())

    print("\n=== Days to the next visit by outcome ===")
    print(pairs.groupby("declined")["days_to_next"].agg(["mean", "median", "min"])
          .round(0).to_string())


def save(name: str) -> None:
    """Save the current figure into the output folder and close it."""
    plt.tight_layout()
    plt.savefig(FIGURE_DIR / name, dpi=150)
    plt.close()


def figures(df: pd.DataFrame, pairs: pd.DataFrame) -> None:
    """Draw the Checkpoint 1 figures."""
    sns.set_theme(style="whitegrid")
    plt.rcParams["figure.figsize"] = (7, 4.5)

    ax = sns.countplot(x="declined", data=pairs)
    ax.bar_label(ax.containers[0])
    plt.title("Target balance: Stable (0) vs Declined (1)")
    plt.xlabel("Declined at next visit")
    plt.ylabel("Visit pairs")
    save("01_target_balance.png")

    sns.boxplot(x="CDR", y="nWBV", data=df)
    plt.title("Normalized brain volume (nWBV) by CDR")
    save("02_nwbv_by_cdr.png")

    sns.scatterplot(x="Age", y="nWBV", hue="CDR", data=df, palette="rocket_r")
    plt.title("Age vs normalized brain volume")
    save("03_age_vs_nwbv.png")

    sns.boxplot(x="declined", y="nWBV", data=pairs)
    plt.title("nWBV at earlier visit: Stable (0) vs Declined (1)")
    plt.xlabel("Declined at next visit")
    save("04_nwbv_by_outcome.png")

    sns.boxplot(x="declined", y="days_to_next", data=pairs)
    plt.title("Days until next visit: Stable (0) vs Declined (1)")
    plt.xlabel("Declined at next visit")
    save("05_days_to_next_by_outcome.png")


def main() -> None:
    """Run the Checkpoint 1 analysis; print it and save it to reports/01_business_data_understanding/."""
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(config.RAW_CSV)
    pairs = build_pairs(df)

    buffer = io.StringIO()
    with redirect_stdout(buffer):
        data_quality(df)
        target_summary(pairs)
    text = buffer.getvalue()
    (OUTPUT_DIR / "data_quality.txt").write_text(text)
    print(text)

    figures(df, pairs)
    print(f"Saved the tables and 5 figures to {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
