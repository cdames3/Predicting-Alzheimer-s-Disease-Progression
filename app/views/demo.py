# Demo page: predict next-visit cognitive decline from one visit's information
# Part of the multipage app. Run from the repo folder with:
#     streamlit run app/streamlit_app.py

import sys
from pathlib import Path

# Let this file find our project code in src/ (two folders up from app/views/)
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import streamlit as st
import pandas as pd

from src import config
# Model, reference risks and cut-off are shared with the other pages
from src.serving.model_service import (FEATURES, reference_risks, screening_threshold,
                                       train_model)

# (page title and layout are set once in app/streamlit_app.py)
### Ray: added section below for UI's sake
st.markdown("""
<style>
    :root {
        --app-teal: #183F42;
        --app-mint: #A9D2C7;
        --app-green: #466B4F;
        --app-cream: #F4EFE6;

        /* Accent for tags and card borders. The old light sky blue (#9FD3E3) was hard
           to read on light backgrounds, so we use the palette's green instead */
        --accent: var(--app-green);

        --card-bg: #FAF9F6;
        --card-text: #243033;
        --muted-text: #53777A;
        --card-border: #D8D3CA;
        --model-bg: var(--app-cream);
    }

    @media (prefers-color-scheme: dark) {
        :root {
            --card-bg: #1C4144;
            --card-text: #F4EFE6;
            --muted-text: #A9D2C7;
            --card-border: #53777A;
            --model-bg: #214D50;
            --accent: var(--app-mint);   /* mint reads well on the dark teal cards */
        }
    }

    .block-container {
        max-width: 1050px;
        padding-top: 2rem;
        padding-bottom: 3rem;
    }

    .hero {
        padding: 1.5rem 1.7rem;
        border-radius: 18px;
        background: var(--card-bg);
        color: var(--card-text);
        border: 1px solid var(--card-border);
        box-shadow: 0 8px 22px rgba(0,0,0,0.08);
        margin-bottom: 1.4rem;
    }

    .hero-tag {
        color: var(--accent);
        font-weight: 700;
        font-size: 0.9rem;
        letter-spacing: 0.04em;
        margin-bottom: 0.4rem;
    }

    .hero-title {
        font-size: 2.3rem;
        font-weight: 800;
        color: var(--card-text);
        line-height: 1.1;
        margin-bottom: 0.75rem;
    }

    .hero-text {
        font-size: 1.05rem;
        color: var(--muted-text);
        line-height: 1.6;
    }

    .model-card {
        padding: 1rem 1.2rem;
        border-radius: 14px;
        background: var(--model-bg);
        color: var(--card-text);
        border-left: 5px solid var(--accent);
        margin: 1rem 0 1.5rem 0;
    }

    .result-card {
        padding: 1.3rem;
        border-radius: 16px;
        background: var(--card-bg);
        color: var(--card-text);
        border: 1px solid var(--card-border);
        box-shadow: 0 6px 18px rgba(0,0,0,0.06);
        margin-bottom: 1rem;
    }

    .result-label {
        font-size: 0.9rem;
        color: var(--muted-text);
        text-transform: uppercase;
        letter-spacing: 0.05em;
    }

    .result-value {
        font-size: 2rem;
        font-weight: 800;
        color: var(--card-text);
    }

    .research-note {
        padding: 0.95rem 1.1rem;
        border-radius: 12px;
        background: var(--model-bg);
        color: var(--card-text);
        border-left: 4px solid var(--accent);
        margin-top: 1rem;
    }

    .footer {
        margin-top: 3rem;
        padding-top: 1rem;
        border-top: 1px solid var(--card-border);
        text-align: center;
        color: var(--muted-text);
        font-size: 0.85rem;
    }
</style>
""", unsafe_allow_html=True)

### st.title("Predicting Next-Visit Cognitive Decline")
### Ray: added section below, replacing above title
st.markdown("""
<div class="hero">
    <div class="hero-tag">DSCI 4350 · GROUP 5</div>
    <div class="hero-title">Predicting Next-Visit Cognitive Decline</div>
    <div class="hero-text">
        Explore how information from an earlier visit is used to estimate whether a patient's
        Clinical Dementia Rating (CDR) may increase by the next visit.
    </div>
</div>
""", unsafe_allow_html=True)

st.markdown("""
<div class="research-note">
    <strong>Research demo only.</strong>
    This project is not intended for diagnosis, treatment, screening, or clinical decision-making.
</div>
""", unsafe_allow_html=True)



model, train = train_model()

# Small note so the user knows which model is running
###st.info(f"Current Model: tuned metadata-only gradient boosting, trained on "
        ###f"{len(train)} visit pairs from {train['subject_id'].nunique()} patients.")
### Ray: replaced above with below for UI's sake
st.markdown(
    f"""
    <div class="model-card">
        <strong>Current model</strong><br>
        Tuned metadata-only gradient boosting, trained on
        <strong>{len(train)} visit pairs</strong> from
        <strong>{train['subject_id'].nunique()} patients</strong>.
    </div>
    """,
    unsafe_allow_html=True
)


# ---------------------------------------------------------------- Input form
DAYS_PER_YEAR = 365.25

st.header("Visit Information")

# Current visit, in two columns
col1, col2 = st.columns(2)
with col1:
    age = st.number_input("Age (years)", min_value=60, max_value=100, value=76)
    sex = st.radio("Sex", ["Female", "Male"], horizontal=True)
    educ = st.number_input("Years of education", min_value=6, max_value=23, value=15)
    ses = st.select_slider("Socioeconomic status (1 = highest, 5 = lowest)",
                           options=[1, 2, 3, 4, 5], value=2)
with col2:
    mmse = st.slider("MMSE score (0-30, lower = worse)", min_value=0, max_value=30, value=29)
    cdr = st.selectbox("Current CDR", [0.0, 0.5, 1.0])
    etiv = st.number_input("eTIV (estimated total intracranial volume, cm³)",
                           min_value=1100, max_value=2000, value=1460)
    nwbv = st.number_input("nWBV (normalized whole-brain volume)",
                           min_value=0.640, max_value=0.850, value=0.734, step=0.001, format="%.3f")

days_to_next = st.slider("Days until the next visit (prediction horizon)",
                         min_value=180, max_value=1700, value=690, step=30)

# Previous visit (optional): used for the change-since-last-visit features
has_prev = st.checkbox("Previous visit information available")
if has_prev:
    p1, p2 = st.columns(2)
    with p1:
        days_since_prev = st.number_input("Days since the previous visit",
                                          min_value=180, max_value=1600, value=700)
        days_since_baseline = st.number_input("Days since the first visit",
                                              min_value=days_since_prev, max_value=2200,
                                              value=days_since_prev)
    with p2:
        prev_mmse = st.slider("MMSE at the previous visit (Mini-Mental State Examination)", 0, 30, value=mmse)
        prev_cdr = st.selectbox("CDR at the previous visit", [0.0, 0.5, 1.0])
        prev_nwbv = st.number_input("nWBV at the previous visit", min_value=0.640,
                                    max_value=0.850, value=nwbv, step=0.001, format="%.3f")
else:
    # First visit: no history, so all change features are 0 (same as in our dataset)
    days_since_prev = days_since_baseline = 0
    prev_mmse, prev_cdr, prev_nwbv = mmse, cdr, nwbv

# Turn the form into one row with the same 18 columns the model was trained on
years_since_prev = days_since_prev / DAYS_PER_YEAR if has_prev else None
patient = pd.DataFrame([{
    "age": age,
    "sex_male": 1 if sex == "Male" else 0,
    "educ": educ,
    "ses": ses,
    "ses_imputed": 0,                                   # entered by the user, not imputed
    "mmse": mmse,
    "cdr": cdr,
    "etiv": etiv,
    "nwbv": nwbv,
    "days_since_baseline": days_since_baseline,
    "days_to_next": days_to_next,
    "has_prev_visit": int(has_prev),
    "days_since_prev": days_since_prev,
    "mmse_change_prev": mmse - prev_mmse,
    "nwbv_change_prev": nwbv - prev_nwbv,
    "cdr_change_prev": cdr - prev_cdr,
    "mmse_rate_prev": (mmse - prev_mmse) / years_since_prev if has_prev else 0.0,
    "nwbv_rate_prev": (nwbv - prev_nwbv) / years_since_prev if has_prev else 0.0,
}])[FEATURES]

# Show the exact values going into the model (collapsed by default)
with st.expander("See the model inputs"):
    st.dataframe(patient.T.rename(columns={0: "value"}))

# ---------------------------------------------------------------- Prediction

# Model's risk score for this patient (0 to 1)
risk = model.predict_proba(patient)[0, 1]


def held_out_result() -> str:
    """Test ROC-AUC of this model on the held-out patients, if the evaluation has run."""
    path = config.TEST_RESULTS_CSV
    if not path.exists():
        return ""
    row = pd.read_csv(path).query("selected == True")
    if row.empty:
        return ""
    r = row.iloc[0]
    return (f" On 31 held-out patients it reached ROC-AUC {r['test_roc_auc']:.2f} "
            f"(95% CI {r['roc_auc_ci_low']:.2f} to {r['roc_auc_ci_high']:.2f}).")


# Where this patient's score falls among the training pairs
percentile = (reference_risks() < risk).mean() * 100
threshold = screening_threshold()

# Same 0.5 cutoff used to compute recall and F1 in our evaluation
###if risk >= 0.5:
    ###st.error("Higher predicted probability of CDR increasing by the next visit")
###else:
    ###st.success("Lower predicted probability of CDR increasing by the next visit")
### Ray: replaced above with below for UI's sake
st.header("Model Output")

status = (
    "Higher predicted probability of next-visit CDR increase"
    if risk >= 0.5
    else "Lower predicted probability of next-visit CDR increase"
)

st.markdown(
    f"""
    <div class="result-card">
        <div class="result-label">Current classification</div>
        <div style="font-size:1.15rem; font-weight:700; margin-top:0.3rem;">
            {status}
        </div>
    </div>
    """,
    unsafe_allow_html=True
)

###c1, c2 = st.columns(2)
###c1.metric("Predicted probability", f"{risk:.2f}")
###c2.metric("Higher than this % of training visit pairs", f"{percentile:.0f}%")
### Ray: replaced above with below for UI's sake

c1, c2 = st.columns(2)

with c1:
    st.markdown(
        f"""
        <div class="result-card">
            <div class="result-label">Predicted probability</div>
            <div class="result-value">{risk:.2f}</div>
        </div>
        """,
        unsafe_allow_html=True
    )

with c2:
    st.markdown(
        f"""
        <div class="result-card">
            <div class="result-label">Percentile vs. training pairs</div>
            <div class="result-value">{percentile:.0f}%</div>
        </div>
        """,
        unsafe_allow_html=True
    )

st.caption(
    "The output ranges from 0 to 1. A value of 0.5 or higher is flagged by the current "
    "demo threshold. About 14% of visit pairs in the dataset declined. The model's "
    "cross-validated ROC-AUC is 0.655, so this output should be interpreted only as a "
    "demonstration of model behavior."
)

# ---------------------------------------------------------------- Save this result
# The inputs and prediction are handed to the "My saved results" page, which asks the
# user to sign in or register before saving (app/views/saved_results.py)
st.markdown(
    """
    <div class="result-card">
        <div class="result-label">Save this result</div>
        <div style="margin-top:0.3rem;">
            Create a free account (or sign in) to save this prediction and see it later
            on the <strong>My saved results</strong> page.
        </div>
    </div>
    """,
    unsafe_allow_html=True
)
if st.button("Save this result", type="primary", icon=":material/bookmark_add:"):
    st.session_state["pending_result"] = {
        "inputs": patient.iloc[0].to_dict(),
        "risk": float(risk),
        "cutoff": float(threshold),
    }
    st.switch_page("views/saved_results.py")


### Ray: added a footer's note as well
st.markdown("""
<div class="footer">
    DSCI 4350 · Group 5 · Georgia State University<br>
    Research prototype for academic demonstration only
</div>
""", unsafe_allow_html=True)

