"""User accounts and saved demo results.

Anyone can register to save the results they get in the demo. Team members listed in
.streamlit/secrets.toml ([monitoring] users) are created as admins at startup and are
the only ones who can open the Data Monitoring page.

Passwords are never stored: only a salted PBKDF2-SHA256 hash (Python standard library).
A saved result is a normal row of the intake database (table ``visits``, source
``demo-app``), so it goes through the same validation and monitoring as any other data;
the ``saved_results`` table only links it to the user who saved it.
"""

from __future__ import annotations

import hashlib
import hmac
import re
import secrets
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

PBKDF2_ITERATIONS = 200_000
USERNAME_RULE = re.compile(r"^[a-z0-9_.-]{3,30}$")
MIN_PASSWORD_LENGTH = 8


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def hash_password(password: str, salt: bytes | None = None) -> tuple[str, str]:
    salt = salt or secrets.token_bytes(16)
    digest = hashlib.pbkdf2_hmac("sha256", password.encode(), salt, PBKDF2_ITERATIONS)
    return digest.hex(), salt.hex()


def check_password(password: str, stored_hash: str, salt_hex: str) -> bool:
    digest, _ = hash_password(password, bytes.fromhex(salt_hex))
    return hmac.compare_digest(digest, stored_hash)


class Accounts:
    def __init__(self, path: Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self._conn() as c:
            c.execute("""CREATE TABLE IF NOT EXISTS users (
                username TEXT PRIMARY KEY, password_hash TEXT, salt TEXT,
                role TEXT, created_utc TEXT)""")
            c.execute("""CREATE TABLE IF NOT EXISTS saved_results (
                id INTEGER PRIMARY KEY AUTOINCREMENT, username TEXT, row_uid TEXT,
                patient_code TEXT, note TEXT, created_utc TEXT)""")

    @contextmanager
    def _conn(self):
        conn = sqlite3.connect(self.path)
        try:
            yield conn
            conn.commit()
        finally:
            conn.close()

    # ------------------------------------------------------------------ accounts
    def ensure_admins(self, admins: dict[str, str]) -> None:
        """Create (or update the password of) the team accounts from secrets.toml."""
        with self._conn() as c:
            for name, password in admins.items():
                h, s = hash_password(str(password))
                c.execute("INSERT INTO users VALUES (?,?,?,?,?) ON CONFLICT(username) DO UPDATE"
                          " SET password_hash=excluded.password_hash, salt=excluded.salt,"
                          " role='admin'", (name.lower(), h, s, "admin", _now()))

    def register(self, username: str, password: str) -> tuple[bool, str]:
        username = username.strip().lower()
        if not USERNAME_RULE.match(username):
            return False, "Username: 3-30 characters, only letters, numbers, . _ -"
        if len(password) < MIN_PASSWORD_LENGTH:
            return False, f"Password must have at least {MIN_PASSWORD_LENGTH} characters."
        h, s = hash_password(password)
        try:
            with self._conn() as c:
                c.execute("INSERT INTO users VALUES (?,?,?,?,?)", (username, h, s, "user", _now()))
        except sqlite3.IntegrityError:
            return False, "That username is taken."
        return True, username

    def authenticate(self, username: str, password: str) -> dict | None:
        """Return {'name', 'role'} if the password is right, else None."""
        username = username.strip().lower()
        with self._conn() as c:
            row = c.execute("SELECT password_hash, salt, role FROM users WHERE username=?",
                            (username,)).fetchone()
        if row and check_password(password, row[0], row[1]):
            return {"name": username, "role": row[2]}
        return None

    # ------------------------------------------------------------------ saved results
    def save_result(self, username: str, row_uid: str, patient_code: str, note: str) -> None:
        with self._conn() as c:
            c.execute("INSERT INTO saved_results (username, row_uid, patient_code, note,"
                      " created_utc) VALUES (?,?,?,?,?)",
                      (username, row_uid, patient_code, note, _now()))

    def results(self, username: str) -> pd.DataFrame:
        """The user's saved results joined with their stored inputs and checks."""
        with self._conn() as c:
            return pd.read_sql_query(
                """SELECT s.id, s.created_utc AS saved_utc, s.patient_code, s.note, v.*
                   FROM saved_results s LEFT JOIN visits v ON v.row_uid = s.row_uid
                   WHERE s.username = ? ORDER BY s.id DESC""", c, params=(username,))

    def delete_results(self, username: str, ids: list[int]) -> list[str]:
        """Delete the user's own saved results; returns the linked row_uids."""
        with self._conn() as c:
            marks = ",".join("?" * len(ids))
            rows = c.execute(f"SELECT row_uid FROM saved_results WHERE username=? AND id IN ({marks})",
                             (username, *ids)).fetchall()
            c.execute(f"DELETE FROM saved_results WHERE username=? AND id IN ({marks})",
                      (username, *ids))
        return [r[0] for r in rows]
