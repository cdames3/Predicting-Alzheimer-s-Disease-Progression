# Final app setup

## Structure
```
app/
  streamlit_app.py          entry point: page order and menu  ->  streamlit run app/streamlit_app.py
  views/
    about.py                About us (teammate's page) + "Try the demo" button
    demo.py                 Demo (teammate's latest version) + "Save this result" button
    saved_results.py        Register / sign in, save results, list / download / delete
    model_comparison.py     "Why this model?" chart (moved out of the demo)
    monitoring.py           Data monitoring (team accounts only)
  requirements.txt          (unchanged; needs streamlit>=1.37)
src/
  serving/                  model_service.py, accounts.py, auth_ui.py   (shared backend)
  monitoring/               validation.py, live_monitor.py, store.py, make_demo_batch.py
                            (drift.py unchanged)
```

## Replaced files (delete after copying)
- app/demo.py              -> app/views/demo.py
- app/pages/1_about_us.py  -> app/views/about.py
- app/shared.py            -> src/serving/model_service.py (if it exists)

## Edit pages from now on in app/views/
- Do not call st.set_page_config in a page (it is set once in app/streamlit_app.py).
- New page: add app/views/<name>.py and one st.Page(...) line in app/streamlit_app.py.

## Secrets and data (never commit)
- .streamlit/secrets.toml   team accounts
- data/live/                app database (accounts, saved results, monitoring)
