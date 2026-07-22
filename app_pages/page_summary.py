import streamlit as st


def page_summary_body():
    st.subheader("📌 Project Overview & Objectives")

    st.markdown(
        """
        ### Executive Summary
        The **Brain Tumor MRI Diagnostic Center** is a computer vision and deep learning platform designed to assist 
        medical professionals by automating the classification of brain MRI scans into **Healthy Brain** vs. **Tumor** diagnoses.
        
        The application provides an interactive interface for:
        1. Visualizing visual difference patterns (average images and variability across classes).
        2. Uploading patient MRI scans for real-time deep learning inference and confidence reporting.
        3. Reviewing model historical performance and evaluation metrics on test data.
        """
    )

    st.markdown("---")

    col1, col2 = st.columns(2)
    with col1:
        st.info(
            "#### 🎯 Business Objective 1: Data Analytics\n"
            "Perform visual differentiation studies between healthy and tumor-affected brain MRI scans "
            "to extract average image patterns and variance indicators."
        )
    with col2:
        st.success(
            "#### 🧠 Business Objective 2: Deep Learning Inference\n"
            "Deploy a trained Convolutional Neural Network (CNN) capable of binary classification on unseen "
            "MRI images with automated probability scoring."
        )

