import streamlit as st
from src.config import active_version
import matplotlib.pyplot as plt
import pandas as pd
from src.machine_learning.evaluate_clf import load_test_evaluation


def page_ml_performance_metrics():
    version = active_version()

    st.subheader("📊 Model Architecture & Diagnostics Performance")
    st.markdown("Detailed breakdown of model evaluation metrics, learning curves, and class distribution across train, validation, and test sets.")
    st.markdown("---")

    tab1, tab2, tab3 = st.tabs(["Performance Metrics & Matrix", "Training Curves", "Dataset Distribution"])

    with tab1:
        st.markdown("#### Test Set Evaluation Metrics")
        eval_metrics = load_test_evaluation(version)
        metrics_df = pd.DataFrame(eval_metrics, index=['Loss', 'Accuracy'])
        st.table(metrics_df)

        st.markdown("#### Confusion Matrix")
        matrix_img = plt.imread(f"outputs/{version}/confusion_matrix.png")
        st.image(matrix_img, caption="Confusion Matrix on Test Dataset", use_container_width=True)

    with tab2:
        st.markdown("#### Training & Validation Progress Across Epochs")
        col1, col2 = st.columns(2)
        with col1:
            acc_img = plt.imread(f"outputs/{version}/model_training_acc.png")
            st.image(acc_img, caption="Model Training & Validation Accuracy", use_container_width=True)
        with col2:
            loss_img = plt.imread(f"outputs/{version}/model_training_losses.png")
            st.image(loss_img, caption="Model Training & Validation Loss", use_container_width=True)

    with tab3:
        st.markdown("#### Dataset Class Frequencies")
        dist_img = plt.imread(f"outputs/{version}/labels_distribution.png")
        st.image(dist_img, caption="Label Distribution across Train, Validation, and Test Splits", use_container_width=True)
