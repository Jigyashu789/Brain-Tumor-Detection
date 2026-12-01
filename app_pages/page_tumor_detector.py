import streamlit as st
from src.config import active_version
from PIL import Image
import numpy as np
import pandas as pd

from src.data_management import generate_csv_download_link
from src.machine_learning.predictive_analysis import (
    run_mri_prediction,
    preprocess_mri_input,
    render_probability_chart
)


def page_tumor_detector_body():
    st.subheader("🔍 Interactive Brain Tumor Detection")

    st.markdown(
        """
        Upload one or more brain MRI scans (PNG/JPG format) to run deep learning inference 
        and evaluate the presence of potential brain tumors.
        """
    )
    st.caption("Training Dataset Reference: [Kaggle Brain Tumor Dataset](https://www.kaggle.com/datasets/jakeshbohaju/brain-tumor/data)")
    st.markdown("---")

    uploaded_files = st.file_uploader(
        "Upload Brain MRI Scans",
        type=['png', 'jpg', 'jpeg'],
        accept_multiple_files=True,
        help="Select one or multiple MRI image files."
    )

    if uploaded_files:
        summary_records = []
        for file in uploaded_files:
            st.markdown(f"#### 📸 File Analysis: `{file.name}`")
            col1, col2 = st.columns([1, 1.2])

            pil_image = Image.open(file)
            image_array = np.array(pil_image)

            with col1:
                st.image(
                    pil_image,
                    caption=f"Dimensions: {image_array.shape[1]}px × {image_array.shape[0]}px",
                    use_container_width=True
                )

            with col2:
                version = active_version()
                preprocessed_tensor = preprocess_mri_input(image_obj=pil_image, version=version)
                confidence, predicted_class = run_mri_prediction(preprocessed_tensor, version=version)
                render_probability_chart(confidence, predicted_class)

            summary_records.append({'File Name': file.name, 'Diagnostic Result': predicted_class, 'Confidence': f"{confidence:.2%}"})
            st.markdown("---")

        if summary_records:
            report_df = pd.DataFrame(summary_records)
            st.subheader("📋 Consolidated Diagnostic Summary")
            st.table(report_df)
            st.markdown(generate_csv_download_link(report_df), unsafe_allow_html=True)

