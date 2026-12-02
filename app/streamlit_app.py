"""Entry point of the Streamlit app: sets the page order and the sidebar menu.

Run from the repo folder with:
    streamlit run app/streamlit_app.py

Pages (in this order):
    About us          app/views/about.py           (default page)
    Demo              app/views/demo.py
    My saved results  app/views/saved_results.py   (register / sign in, saved results)
    Model comparison  app/views/model_comparison.py
    Data monitoring   app/views/monitoring.py      (team only)
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # repo root, for src/

import streamlit as st

st.set_page_config(page_title="Cognitive Decline Risk Demo", layout="centered")

# Page objects are defined once here so any page can link to them with st.switch_page
ABOUT = st.Page("views/about.py", title="About us", icon=":material/groups:", default=True)
DEMO = st.Page("views/demo.py", title="Demo", icon=":material/psychology:")
SAVED = st.Page("views/saved_results.py", title="My saved results", icon=":material/bookmark:")
MODELS = st.Page("views/model_comparison.py", title="Model comparison",
                 icon=":material/bar_chart:")
MONITORING = st.Page("views/monitoring.py", title="Data monitoring",
                     icon=":material/monitoring:")

nav = st.navigation({"": [ABOUT, DEMO, SAVED, MODELS], "Team": [MONITORING]})

from src.serving.auth_ui import sign_out_button  # noqa: E402  (after path setup)

sign_out_button()
nav.run()
