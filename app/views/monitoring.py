"""Data monitoring page (team only).

Lets team members bring new visit data into the app, review suspicious rows, add
outcomes, and watch the monitoring checks, which re-run automatically while the page
is open. Results that users save from the demo arrive here too (source "demo-app").

Two ways for team data to arrive:
* upload a CSV on this page
* drop CSV files into data/live/incoming/ ; the page picks them up on its own

Team accounts come from .streamlit/secrets.toml:

    [monitoring]
    users = { cinthia = "choose-a-password", christina = "...", rayna = "..." }
    allowed_sources = ["OASIS-2", "OASIS-3"]   # optional; "demo-app" is always allowed
    refresh_seconds = 60                       # optional
"""

import io
import shutil
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # repo root, for src/

import pandas as pd
import streamlit as st

from src.monitoring.live_monitor import run_monitoring, save_report
from src.monitoring.validation import (ID_COLUMN, SOURCE_COLUMN, SchemaError,
                                       required_columns, summarize)
from src.serving.auth_ui import current_user, is_admin, login_form
from src.serving.model_service import (FEATURES, INCOMING_DIR, LATEST_REPORT, TARGET,
                                       app_settings, baseline_recall, get_store,
                                       process_batch, screening_threshold, train_model)

st.title("Data monitoring")
st.caption("New visit data is validated before it is scored, and the monitoring checks "
           "re-run automatically while this page is open. Research prototype only.")

SETTINGS = app_settings()
REFRESH_SECONDS = SETTINGS["refresh_seconds"]

if not SETTINGS["admins"]:
    st.error("This page is locked: no team accounts are configured.")
    st.markdown("Create `.streamlit/secrets.toml` in the repo folder with:")
    st.code('[monitoring]\nusers = { yourname = "your-password" }', language="toml")
    st.stop()

if not is_admin():
    if current_user():
        st.warning("This page is only for the project team.")
    else:
        st.write("Team members: sign in with your team account.")
        login_form("team_login")
    st.stop()

USER = current_user()["name"]
model, train = train_model()
THRESHOLD = screening_threshold()
store = get_store()


def ingest_incoming_folder() -> list[str]:
    """Pick up CSV files dropped into data/live/incoming/ (runs on every refresh)."""
    INCOMING_DIR.mkdir(parents=True, exist_ok=True)
    messages = []
    for path in sorted(INCOMING_DIR.glob("*.csv")):
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S")
        try:
            batch_id, validated = process_batch(pd.read_csv(path), "folder", path.name,
                                                "folder-watch")
            dest = INCOMING_DIR / "processed"
            messages.append(f"{path.name}: batch {batch_id}, {summarize(validated)}")
        except (SchemaError, pd.errors.ParserError, pd.errors.EmptyDataError,
                UnicodeDecodeError) as err:
            dest = INCOMING_DIR / "failed"
            messages.append(f"{path.name}: not loaded ({err})")
        dest.mkdir(exist_ok=True)
        shutil.move(str(path), str(dest / f"{stamp}_{path.name}"))
    return messages


STATUS_ICON = {"ok": "🟢", "warn": "🟡", "alert": "🔴", "waiting": "⚪"}

tab_upload, tab_review, tab_outcomes, tab_monitor, tab_log = st.tabs(
    ["1 · Add data", "2 · Review quarantine", "3 · Add outcomes", "4 · Live monitoring", "5 · Audit log"])

# ------------------------------------------------------------------ 1. upload
with tab_upload:
    st.subheader("Add a batch of visits")
    st.markdown(
        f"One row per visit pair, with the {len(FEATURES)} model inputs plus "
        f"`{ID_COLUMN}` (de-identified patient ID) and `{SOURCE_COLUMN}` (where the data "
        f"came from). Optional: `{TARGET}` or `cdr_next` if the next visit already happened.")
    template = pd.DataFrame(columns=required_columns(FEATURES) + ["cdr_next"])
    st.download_button("Download empty template (CSV)", template.to_csv(index=False),
                       "visit_template.csv", "text/csv")

    uploaded = st.file_uploader("CSV file", type="csv")
    if uploaded is not None and st.button("Validate and add", type="primary"):
        try:
            raw = pd.read_csv(io.BytesIO(uploaded.getvalue()))
            batch_id, validated = process_batch(raw, "upload", uploaded.name, USER)
        except SchemaError as err:
            st.error(f"File not loaded: {err}")
        except (pd.errors.ParserError, pd.errors.EmptyDataError, UnicodeDecodeError):
            st.error("File not loaded: it is not a readable CSV.")
        else:
            counts = summarize(validated)
            st.success(f"Batch {batch_id} saved.")
            c1, c2, c3 = st.columns(3)
            c1.metric("Accepted", counts["accepted"])
            c2.metric("Quarantined (needs review)", counts["quarantined"])
            c3.metric("Rejected", counts["rejected"])
            show = validated[[ID_COLUMN, SOURCE_COLUMN, "validation_status",
                              "validation_reasons", "risk"]].copy()
            show["flag"] = (show["risk"] >= THRESHOLD).map({True: "follow up", False: ""})
            st.dataframe(show)

    st.divider()
    st.markdown(f"**Automatic intake:** CSV files placed in `data/live/incoming/` are "
                f"loaded every {REFRESH_SECONDS} s while the app runs (see tab 4).")

# ------------------------------------------------------------------ 2. quarantine review
with tab_review:
    st.subheader("Rows waiting for a person to check them")
    st.caption("Quarantined rows are possible but suspicious, e.g. outside the training "
               "range or inconsistent with the same patient's earlier visits. They are "
               "not used for monitoring until someone approves them.")
    pending = store.visits("quarantined")
    if pending.empty:
        st.info("Nothing in quarantine.")
    else:
        st.dataframe(pending[["row_uid", ID_COLUMN, SOURCE_COLUMN, "validation_reasons", "risk"]
                             + FEATURES])
        chosen = st.multiselect("Rows", pending["row_uid"].tolist())
        note = st.text_input("Reason for the decision (saved in the audit log)")
        a, b = st.columns(2)
        if a.button("Approve selected", disabled=not chosen or not note):
            store.review(chosen, "accepted", USER, note)
            st.rerun()
        if b.button("Reject selected", disabled=not chosen or not note):
            store.review(chosen, "rejected", USER, note)
            st.rerun()

# ------------------------------------------------------------------ 3. outcomes
with tab_outcomes:
    st.subheader("Add outcomes when the next visit happens")
    st.caption("Performance, calibration and fairness checks need to know whether CDR "
               "actually rose. Upload a CSV with subject_id, days_since_baseline and "
               "cdr_next for visits already in the system.")
    outcomes_file = st.file_uploader("Outcomes CSV", type="csv", key="outcomes")
    if outcomes_file is not None and st.button("Add outcomes"):
        outcomes = pd.read_csv(io.BytesIO(outcomes_file.getvalue()))
        needed = {ID_COLUMN, "days_since_baseline", "cdr_next"}
        if not needed <= set(outcomes.columns):
            st.error("Needed columns: " + ", ".join(sorted(needed)))
        else:
            n = store.add_outcomes(outcomes, USER)
            st.success(f"Outcomes added to {n} visits.")


# ------------------------------------------------------------------ 4. live monitoring
@st.cache_data(show_spinner="Running monitoring checks...")
def cached_monitoring(rows: pd.DataFrame, scope: str, signature: tuple) -> dict:
    """Re-run the checks only when the data changes (signature), not on every refresh."""
    return run_monitoring(train, rows, FEATURES, TARGET, model=model, threshold=THRESHOLD,
                          recall_baseline=baseline_recall(), scope=scope)


@st.fragment(run_every=timedelta(seconds=REFRESH_SECONDS))
def live_panel():
    for msg in ingest_incoming_folder():
        st.toast(msg)

    accepted = store.visits("accepted")
    batches = store.batches()
    sources = sorted(accepted[SOURCE_COLUMN].dropna().unique()) if len(accepted) else []
    scopes = (["All accepted data"] + [f"Source: {s}" for s in sources]
              + [f"Batch {b}" for b in batches["batch_id"]])
    scope = st.selectbox("Data to monitor", scopes, key="scope")
    if scope.startswith("Source: "):
        rows = accepted[accepted[SOURCE_COLUMN] == scope.removeprefix("Source: ")]
    elif scope.startswith("Batch "):
        rows = accepted[accepted["batch_id"] == int(scope.split()[-1])]
    else:
        rows = accepted

    st.caption(f"Last check: {datetime.now().strftime('%H:%M:%S')} · refreshes every "
               f"{REFRESH_SECONDS} s · {len(rows)} accepted rows, "
               f"{int(rows[TARGET].notna().sum()) if len(rows) else 0} with outcomes")
    if rows.empty:
        st.info("No accepted data yet. Add a batch in tab 1 or drop a CSV into data/live/incoming/.")
        return

    signature = (len(rows), rows["row_uid"].iloc[-1], int(rows[TARGET].notna().sum()))
    report = cached_monitoring(rows[FEATURES + [ID_COLUMN, TARGET]], scope, signature)

    # Save and log a run only when the result is new
    if st.session_state.get("last_logged") != (scope, signature):
        store.log_run(report, scope)
        save_report(report, LATEST_REPORT)
        st.session_state["last_logged"] = (scope, signature)

    overall = report["overall_status"]
    st.markdown(f"### {STATUS_ICON.get(overall, '')} Overall status: {overall.upper()}")
    summary = pd.DataFrame([{"check": name.replace("_", " "),
                             "status": f"{STATUS_ICON.get(c['status'], '')} {c['status']}",
                             "detail": c.get("note", "")}
                            for name, c in report["checks"].items()])
    st.dataframe(summary, hide_index=True)

    for name, action in report["actions"].items():
        st.error(f"**{name.replace('_', ' ').title()} alert.** Next step: {action}")

    drift_check = report["checks"]["feature_drift"]
    if "features" in drift_check:
        with st.expander("Feature drift details (PSI and KS per input)"):
            st.dataframe(pd.DataFrame(drift_check["features"]), hide_index=True)
    calib = report["checks"].get("calibration", {})
    if "table" in calib:
        with st.expander("Calibration: predicted risk vs. observed decline rate"):
            st.dataframe(pd.DataFrame(calib["table"]), hide_index=True)
    st.download_button("Download monitoring report (JSON)",
                       LATEST_REPORT.read_text() if LATEST_REPORT.exists() else "{}",
                       "live_monitoring_report.json", "application/json")


with tab_monitor:
    st.subheader("Live monitoring")
    live_panel()

# ------------------------------------------------------------------ 5. audit log
with tab_log:
    st.subheader("Who did what, and when")
    st.dataframe(store.audit_log(), hide_index=True)
    st.subheader("Batches received")
    st.dataframe(store.batches(), hide_index=True)
    st.subheader("Monitoring runs")
    st.dataframe(store.runs(), hide_index=True)
