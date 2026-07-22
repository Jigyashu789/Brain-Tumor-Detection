import streamlit as st


def page_project_hypothesis_body():
    st.subheader("💡 Project Hypotheses & Clinical Validation")
    st.markdown("---")

    st.markdown(
        """
        ### 🧪 Initial Working Hypotheses
        
        1. **Visual Differentiation**:
           * **Hypothesis**: Brain MRI scans exhibit noticeable pixel intensity and shading contrasts between healthy brain tissue and tumorous regions, identifiable via image filtering and average scan comparisons.
           
        2. **Deep Learning Binary Classification**:
           * **Hypothesis**: A Convolutional Neural Network (CNN) trained with data augmentation can reliably differentiate unseen brain MRI scans as **Healthy** vs. **Tumor**.
        """
    )

    st.markdown("---")

    st.warning(
        """
        ### ⚖️ Clinical Validation Findings & Challenges
        
        1. **Visual Boundary Ambiguity**:
           * In early-stage or small tumor cases, average intensity differences between healthy and affected tissue were subtle, making raw visual thresholding insufficient without high-capacity deep feature extraction.
           
        2. **Multi-View Necessity**:
           * Training solely on single axial (top-down) views constrained model generalization. Incorporating sagittal (side) and coronal (front) views is essential for reaching clinical-grade accuracy thresholds.
        """
    )

