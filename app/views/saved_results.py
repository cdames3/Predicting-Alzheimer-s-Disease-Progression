"""My saved results: register or sign in, save the demo result, see past results.

Flow:
1. On the Demo page the user clicks "Save this result". The inputs and prediction are
   put in st.session_state["pending_result"] and the app opens this page.
2. If the user is not signed in, they create an account or sign in. The pending
   result is kept while they do.
3. They confirm the save. The result goes through the same validation as any other
   new data (src/monitoring/validation.py) and is stored in the intake database with
   source "demo-app", so the Data Monitoring page sees it too.
4. Below, the user sees, downloads or deletes their own saved results.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # repo root, for src/

import pandas as pd
import streamlit as st

from src.serving.auth_ui import current_user, get_accounts, sign_in_or_register
from src.serving.model_service import DEMO_SOURCE, FEATURES, get_store, process_batch
from src.monitoring.validation import ID_COLUMN, SOURCE_COLUMN

st.title("My saved results")

pending = st.session_state.get("pending_result")
user = current_user()

# ------------------------------------------------------------------ 1. sign in first
if user is None:
    if pending:
        st.info(f"Your demo result (risk **{pending['risk']:.2f}**) is ready to save. "
                "Create an account or sign in to keep it.")
    else:
        st.write("Sign in to see the results you saved from the demo.")
    sign_in_or_register()
    st.stop()

accounts = get_accounts()

# ------------------------------------------------------------------ 2. save the pending result
if pending:
    st.subheader("Save this result")
    flagged = pending["risk"] >= pending["cutoff"]
    c1, c2 = st.columns(2)
    c1.metric("Predicted probability", f"{pending['risk']:.2f}")
    c2.metric("Screening flag", "Follow up" if flagged else "No flag",
              help=f"Flag when the probability is at or above {pending['cutoff']:.2f}.")
    with st.expander("Inputs used"):
        st.dataframe(pd.Series(pending["inputs"], name="value"))

    with st.form("save_form"):
        code = st.text_input("Patient code (optional, never a name)",
                             help="Use the same code for the same patient's later visits so "
                                  "the app can check them against each other.",
                             max_chars=30)
        note = st.text_input("Note (optional)", max_chars=200)
        save, discard = st.columns(2)
        do_save = save.form_submit_button("Save", type="primary")
        do_discard = discard.form_submit_button("Discard")

    if do_discard:
        del st.session_state["pending_result"]
        st.rerun()

    if do_save:
        code = code.strip()
        subject = f"{user['name']}:{code}" if code else \
            f"{user['name']}:auto-{pd.Timestamp.now(tz='UTC').strftime('%Y%m%d%H%M%S%f')}"
        row = pd.DataFrame([{ID_COLUMN: subject, SOURCE_COLUMN: DEMO_SOURCE,
                             **{f: pending["inputs"][f] for f in FEATURES}}])
        _, validated = process_batch(row, "demo-app", "demo form", user["name"])
        result = validated.iloc[0]
        if result["validation_status"] == "rejected":
            st.error("This result could not be saved: " + result["validation_reasons"])
            # rejected rows are kept in the intake log for auditing, but not linked to the user
        else:
            accounts.save_result(user["name"], result["row_uid"], code, note.strip())
            del st.session_state["pending_result"]
            if result["validation_status"] == "quarantined":
                st.session_state["save_message"] = (
                    "warning", "Saved. Some values look unusual, so the team will review this "
                    "record before it is used for monitoring: " + result["validation_reasons"])
            else:
                st.session_state["save_message"] = ("success", "Saved.")
            st.rerun()

if "save_message" in st.session_state:
    kind, text = st.session_state.pop("save_message")
    getattr(st, kind)(text)

# ------------------------------------------------------------------ 3. past results
st.subheader("Your saved results")
saved = accounts.results(user["name"])
if saved.empty:
    st.write("Nothing saved yet.")
    if st.button("Go to the demo"):
        st.switch_page("views/demo.py")
    st.stop()

table = saved[["id", "saved_utc", "patient_code", "note", "risk", "validation_status",
               "age", "sex_male", "mmse", "cdr", "nwbv", "days_to_next"]].rename(columns={
    "saved_utc": "saved (UTC)", "validation_status": "data check", "sex_male": "male"})
st.dataframe(table, hide_index=True,
             column_config={"risk": st.column_config.ProgressColumn(
                 "risk", min_value=0.0, max_value=1.0, format="%.2f")})

st.download_button("Download my results (CSV)", saved.drop(columns=["row_uid"]).to_csv(index=False),
                   "my_saved_results.csv", "text/csv")

with st.expander("Delete results"):
    to_delete = st.multiselect("Results to delete (by id)", saved["id"].tolist())
    if st.button("Delete selected", disabled=not to_delete):
        row_uids = accounts.delete_results(user["name"], [int(i) for i in to_delete])
        get_store().delete_rows([u for u in row_uids if u], user["name"], "deleted by user")
        st.rerun()
