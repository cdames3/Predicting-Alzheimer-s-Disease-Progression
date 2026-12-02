# "About Us" page (first page of the app; menu order is set in app/streamlit_app.py)
import streamlit as st

# (page title and layout are set once in app/streamlit_app.py)

st.title("About Us")
st.write(
    "Our project asks whether a patient's MRI and clinical information "
    "from one visit can predict whether their cognitive status declines by the next visit."
)


team = [
    {
        "name": "Christina Dames",

    },
    {
        "name": "Cinthia Ochoa-Torre",
    },
    {
        "name": "Rayna Alexandre-Petrie",
    },
]

# One card per person, side by side (they stack on a phone)
columns = st.columns(len(team))
for column, person in zip(columns, team):
    with column:
        with st.container(border=True):
            st.subheader(person["name"])

# Project summary
st.divider()
st.subheader("About the project")
st.markdown(
    "Alzheimer’s disease is associated with progressive cognitive decline and structural"
    "changes in the brain, making medical imaging and patient information valuable sources for"
    "studying disease progression. Many existing machine learning projects focus on identifying"
    "whether a patient currently shows signs of dementia. This project instead investigates whether"
    "information available at an earlier visit can be used to predict whether a patient’s cognitive status"
    "remains stable or declines at a later visit."
    "\n- **Data:** OASIS-2 longitudinal dataset (brain MRI scans and clinical information "
    "across multiple visits)\n"
    "- **Question:** Does a patient's Clinical Dementia Rating (CDR) increase by the next visit?\n"
    "- **Models compared:** MRI-only (3D CNN), metadata-only, and combined (multimodal)\n"
    "- **Evaluation:** patient-grouped cross-validation, so models are always tested on "
    "patients they have never seen\n"
    "- **Finding:** metadata-only gradient boosting predicted best (ROC-AUC 0.655)"
    "\n\nWhile the resulting models are not intended for clinical "
    "diagnosis, the project may demonstrate how longitudinal machine learning can be used to study "
    "cognitive progression over time and identify which types of patient information contribute most"
    "strongly to prediction."
)

st.subheader("Links")
st.markdown("[Project repository on GitHub]"
            "(https://github.com/cdames3/Predicting-Alzheimer-s-Disease-Progression)")

st.caption("Research demo for a class project. Not for clinical use.")

# Send visitors to the demo
if st.button("Try the demo", type="primary", icon=":material/arrow_forward:"):
    st.switch_page("views/demo.py")
