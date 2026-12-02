"""Entry point kept for Streamlit Community Cloud.

Our deployed app (predicting-alzheimer-s-disease-progression-group5.streamlit.app)
was set up with app/demo.py as its main file. This file just runs the multipage
app in app/streamlit_app.py, so the link keeps working without redeploying.

The real demo page is app/views/demo.py.

Run locally with either:
    streamlit run app/demo.py
    streamlit run app/streamlit_app.py
"""

import runpy
from pathlib import Path

runpy.run_path(str(Path(__file__).with_name("streamlit_app.py")), run_name="__main__")
