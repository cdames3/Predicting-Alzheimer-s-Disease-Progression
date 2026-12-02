"""Login and registration widgets shared by the pages.

The signed-in user lives in st.session_state["user"] = {"name": ..., "role": ...},
which every page of the app can read.
"""

from __future__ import annotations

import streamlit as st

from src.serving.accounts import MIN_PASSWORD_LENGTH, Accounts
from src.serving.model_service import DB_PATH, app_settings, get_store


@st.cache_resource
def get_accounts() -> Accounts:
    get_store()  # creates the visits table that saved results link to
    accounts = Accounts(DB_PATH)
    accounts.ensure_admins(app_settings()["admins"])
    return accounts


def current_user() -> dict | None:
    return st.session_state.get("user")


def is_admin() -> bool:
    user = current_user()
    return bool(user and user["role"] == "admin")


def sign_out_button() -> None:
    user = current_user()
    if user:
        st.sidebar.caption(f"Signed in as **{user['name']}**"
                           + (" (team)" if user["role"] == "admin" else ""))
        if st.sidebar.button("Sign out"):
            del st.session_state["user"]
            st.rerun()


def login_form(key: str = "login") -> None:
    with st.form(key):
        name = st.text_input("Username")
        password = st.text_input("Password", type="password")
        if st.form_submit_button("Sign in", type="primary"):
            user = get_accounts().authenticate(name, password)
            if user:
                st.session_state["user"] = user
                st.rerun()
            st.error("Wrong username or password.")


def register_form(key: str = "register") -> None:
    with st.form(key):
        name = st.text_input("Choose a username")
        password = st.text_input(f"Password (at least {MIN_PASSWORD_LENGTH} characters)",
                                 type="password")
        repeat = st.text_input("Repeat password", type="password")
        consent = st.checkbox("I understand this is a research demo. I will not enter names "
                              "or any information that identifies a real person.")
        if st.form_submit_button("Create account", type="primary"):
            if password != repeat:
                st.error("The passwords do not match.")
            elif not consent:
                st.error("Please check the box to continue.")
            else:
                ok, result = get_accounts().register(name, password)
                if ok:
                    st.session_state["user"] = {"name": result, "role": "user"}
                    st.rerun()
                st.error(result)


def sign_in_or_register() -> None:
    """Both forms in two tabs; the page reruns once the user is signed in."""
    tab_new, tab_login = st.tabs(["Create account", "Sign in"])
    with tab_new:
        register_form()
    with tab_login:
        login_form()
