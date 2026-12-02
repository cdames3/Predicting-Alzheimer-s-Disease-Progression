"""Model comparison page: every model we trained, side by side.

Same results our team's comparison figure uses (baseline, tuned and CNN runs).
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # repo root, for src/

import altair as alt  # chart library that comes with Streamlit
import pandas as pd
import streamlit as st

from src.visualization.model_comparison import load_results

st.title("Why this model?")

st.markdown("""
- **Gradient boosting performed best** among the models we tested.
- **MRI-only CNNs stayed near chance** at this sample size.
- **Metadata carried most of the predictive signal**, especially cognitive scores and recent changes.
""")

# Loading the saved image looked blurry, so the chart is rebuilt from the same data
comparison = load_results()

# One bar per model, best at the top, colored by stage (same colors as our report)
bars = alt.Chart(comparison).mark_bar(clip=True).encode(
    x=alt.X("roc_auc:Q", title="ROC-AUC (patient-grouped 5-fold CV)",
            scale=alt.Scale(domain=[0.45, 0.70])),
    y=alt.Y("label:N", sort="-x", title=None, axis=alt.Axis(labelLimit=320)),
    color=alt.Color("stage:N", title="Stage",
                    scale=alt.Scale(domain=["baseline", "tuned", "CNN"],
                                    range=["#9AA864", "#426345", "#183F42"])),  # no light blue: hard to read
    tooltip=["label", "roc_auc", "recall", "f1"],   # shown when you hover a bar
)

# Dashed line at 0.5 = random guessing
chance = alt.Chart(pd.DataFrame({"x": [0.5]})).mark_rule(
    strokeDash=[4, 4], color="gray").encode(x="x:Q")

st.altair_chart(bars + chance)
st.caption("Dashed line = chance (0.5). Hover over a bar to see recall and F1.")
