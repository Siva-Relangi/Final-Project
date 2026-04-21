import streamlit as st
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from PIL import Image

from predictor import predict_image, compute_slope, labels

st.set_page_config(
    page_title="Chest X-ray Disease Progression System",
    layout="wide"
)

st.title("🩺 Chest X-ray Disease Progression Monitoring System")

# Sidebar
st.sidebar.header("Patient Information")

patient_id = st.sidebar.text_input("Patient ID")

selected_diseases = st.sidebar.multiselect(
    "Known Diseases",
    labels
)

uploaded_files = st.file_uploader(
    "Upload X-ray images from multiple visits",
    accept_multiple_files=True
)

if uploaded_files:

    visit_probs = []

    st.subheader("Uploaded X-rays")

    img_cols = st.columns(len(uploaded_files))

    for i,file in enumerate(uploaded_files):

        img = Image.open(file).convert("RGB")

        img_cols[i].image(img,caption=f"Visit {i+1}")

        probs = predict_image(img)

        visit_probs.append(probs)

    visit_probs = np.array(visit_probs)

    visits = list(range(1,len(uploaded_files)+1))

    # -------------------------
    # 1 PATIENT STATUS CARDS
    # -------------------------

    st.markdown("## Patient Summary")

    col1, col2, col3 = st.columns(3)

    with col1:
        st.metric(
            label="Patient ID",
            value=patient_id if patient_id else "Not Provided"
        )

    with col2:
        st.metric(
            label="Number of Visits",
            value=len(uploaded_files)
        )

    with col3:
        st.metric(
            label="Diseases Monitored",
            value=len(selected_diseases) if selected_diseases else 0
        )

    # -------------------------
    # Probability Table
    # -------------------------

    st.subheader("Disease Probability Table")

    df = pd.DataFrame(
        visit_probs,
        columns=labels
    )

    df.index = [f"Visit {i+1}" for i in range(len(visit_probs))]

    st.dataframe(df)


    # -------------------------
    # 2 PROGRESSION GRAPHS
    # -------------------------

    st.subheader("Disease Progression Graphs")

    worsening_flag = False
    worsening_disease = None

    cols = st.columns(2)

    for i,disease in enumerate(selected_diseases):

        idx = labels.index(disease)

        trend = visit_probs[:,idx]

        fig,ax = plt.subplots()

        ax.plot(visits,trend,marker="o")

        ax.set_xlabel("Visit")

        ax.set_ylabel("Probability")

        ax.set_title(disease)

        cols[i%2].pyplot(fig)

        slope = compute_slope(trend)

        if slope > 0.05:

            worsening_flag = True
            worsening_disease = disease

    # -------------------------
    # FINAL DECISION
    # -------------------------

    st.subheader("Clinical Recommendation")

    if worsening_flag:

        st.error(
            f"{worsening_disease} worsening → Recommend Follow-up X-ray"
        )

    else:

        st.success(
            "Condition Stable / Improving → X-ray may be postponed"
        )