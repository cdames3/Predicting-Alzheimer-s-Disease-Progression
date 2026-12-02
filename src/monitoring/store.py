"""Small SQLite store for data received through the Streamlit app.

Keeps every received row (accepted, quarantined or rejected) with its validation
result, the batch it came in, who uploaded it, and an audit log of every action, so
anyone can trace where a row came from and who approved it.

The database holds patient-level data: keep it out of git (add ``data/live/`` to
.gitignore) and only store de-identified records, as required by the OASIS Data Use
Agreement.
"""

from __future__ import annotations

import json
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from src.monitoring.validation import ID_COLUMN, SOURCE_COLUMN


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class IntakeStore:
    def __init__(self, path: Path, features: list[str], target: str):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.features = list(features)
        self.target = target
        self.columns = [ID_COLUMN, SOURCE_COLUMN, *self.features, target, "cdr_next"]
        self._create_tables()

    @contextmanager
    def _conn(self):
        conn = sqlite3.connect(self.path)
        try:
            yield conn
            conn.commit()
        finally:
            conn.close()

    def _create_tables(self) -> None:
        feature_cols = ", ".join(f'"{c}" REAL' for c in self.features)
        with self._conn() as c:
            c.execute("""CREATE TABLE IF NOT EXISTS batches (
                batch_id INTEGER PRIMARY KEY AUTOINCREMENT, received_utc TEXT,
                uploaded_by TEXT, origin TEXT, filename TEXT, n_rows INTEGER,
                n_accepted INTEGER, n_quarantined INTEGER, n_rejected INTEGER)""")
            c.execute(f"""CREATE TABLE IF NOT EXISTS visits (
                row_uid TEXT PRIMARY KEY, batch_id INTEGER, "{ID_COLUMN}" TEXT,
                "{SOURCE_COLUMN}" TEXT, {feature_cols}, "{self.target}" REAL,
                cdr_next REAL, validation_status TEXT, validation_reasons TEXT,
                risk REAL, reviewed_by TEXT, reviewed_utc TEXT)""")
            c.execute("""CREATE TABLE IF NOT EXISTS audit (
                ts TEXT, user TEXT, action TEXT, detail TEXT)""")
            c.execute("""CREATE TABLE IF NOT EXISTS monitoring_runs (
                ts TEXT, scope TEXT, overall_status TEXT, alerts TEXT,
                n_rows INTEGER, n_labeled INTEGER, report_json TEXT)""")

    # ------------------------------------------------------------------ writing
    def add_batch(self, validated: pd.DataFrame, risks: np.ndarray | None,
                  uploaded_by: str, origin: str, filename: str) -> int:
        """Save a validated batch; risks are stored for rows that were not rejected."""
        counts = validated["validation_status"].value_counts()
        with self._conn() as c:
            cur = c.execute(
                "INSERT INTO batches (received_utc, uploaded_by, origin, filename, n_rows,"
                " n_accepted, n_quarantined, n_rejected) VALUES (?,?,?,?,?,?,?,?)",
                (_now(), uploaded_by, origin, filename, len(validated),
                 int(counts.get("accepted", 0)), int(counts.get("quarantined", 0)),
                 int(counts.get("rejected", 0))))
            batch_id = int(cur.lastrowid)

            rows = validated.reindex(columns=self.columns + ["validation_status", "validation_reasons"])
            rows = rows.astype(object).where(rows.notna(), None)
            rows.insert(0, "batch_id", batch_id)
            rows.insert(0, "row_uid", [f"{batch_id}-{i}" for i in range(len(rows))])
            rows["risk"] = None if risks is None else [None if np.isnan(r) else float(r) for r in risks]
            rows["reviewed_by"] = None
            rows["reviewed_utc"] = None
            rows.to_sql("visits", c, if_exists="append", index=False)

            c.execute("INSERT INTO audit VALUES (?,?,?,?)",
                      (_now(), uploaded_by, "upload",
                       json.dumps({"batch_id": batch_id, "origin": origin, "file": filename,
                                   **{k: int(v) for k, v in counts.items()}})))
        return batch_id

    def review(self, row_uids: list[str], decision: str, user: str, note: str = "") -> None:
        """Approve (-> accepted) or reject quarantined rows. Only quarantined rows change."""
        assert decision in ("accepted", "rejected")
        with self._conn() as c:
            for uid in row_uids:
                c.execute("UPDATE visits SET validation_status=?, reviewed_by=?, reviewed_utc=?"
                          " WHERE row_uid=? AND validation_status='quarantined'",
                          (decision, user, _now(), uid))
            c.execute("INSERT INTO audit VALUES (?,?,?,?)",
                      (_now(), user, f"review:{decision}",
                       json.dumps({"rows": row_uids, "note": note})))

    def delete_rows(self, row_uids: list[str], user: str, reason: str) -> None:
        """Remove rows completely (e.g. a user deletes their saved result)."""
        with self._conn() as c:
            c.executemany("DELETE FROM visits WHERE row_uid=?", [(u,) for u in row_uids])
            c.execute("INSERT INTO audit VALUES (?,?,?,?)",
                      (_now(), user, "delete", json.dumps({"rows": row_uids, "reason": reason})))

    def add_outcomes(self, outcomes: pd.DataFrame, user: str) -> int:
        """Attach later outcomes (cdr_next) to visits already received.

        ``outcomes`` needs subject_id, days_since_baseline and cdr_next.
        Returns the number of rows updated.
        """
        updated = 0
        with self._conn() as c:
            for r in outcomes.itertuples(index=False):
                cur = c.execute(
                    f'UPDATE visits SET cdr_next=?, "{self.target}"=CASE WHEN ? > cdr THEN 1.0 ELSE 0.0 END'
                    f' WHERE "{ID_COLUMN}"=? AND days_since_baseline=?'
                    " AND validation_status != 'rejected'",
                    (float(r.cdr_next), float(r.cdr_next), str(r.subject_id), float(r.days_since_baseline)))
                updated += cur.rowcount
            c.execute("INSERT INTO audit VALUES (?,?,?,?)",
                      (_now(), user, "outcomes", json.dumps({"rows_updated": updated})))
        return updated

    def log_run(self, report: dict, scope: str) -> None:
        with self._conn() as c:
            c.execute("INSERT INTO monitoring_runs VALUES (?,?,?,?,?,?,?)",
                      (report["created_utc"], scope, report["overall_status"],
                       ",".join(report["alerts"]), report["batch"]["rows"],
                       report["batch"]["labeled_rows"], json.dumps(report, default=str)))

    # ------------------------------------------------------------------ reading
    def _read(self, sql: str, params=()) -> pd.DataFrame:
        with self._conn() as c:
            return pd.read_sql_query(sql, c, params=params)

    def visits(self, status: str | None = None) -> pd.DataFrame:
        if status:
            return self._read("SELECT * FROM visits WHERE validation_status=? ORDER BY row_uid",
                              (status,))
        return self._read("SELECT * FROM visits ORDER BY batch_id, row_uid")

    def history(self) -> pd.DataFrame:
        """Rows that count as 'already received' for duplicate/consistency checks."""
        return self._read("SELECT * FROM visits WHERE validation_status != 'rejected'")

    def batches(self) -> pd.DataFrame:
        return self._read("SELECT * FROM batches ORDER BY batch_id DESC")

    def audit_log(self, limit: int = 200) -> pd.DataFrame:
        return self._read("SELECT * FROM audit ORDER BY ts DESC LIMIT ?", (limit,))

    def runs(self, limit: int = 100) -> pd.DataFrame:
        return self._read("SELECT ts, scope, overall_status, alerts, n_rows, n_labeled"
                          " FROM monitoring_runs ORDER BY ts DESC LIMIT ?", (limit,))
