import streamlit as st
from src.config import active_version
import os
import itertools
import random
import matplotlib.pyplot as plt
from matplotlib.image import imread


def page_mri_visualizer_body():
    st.subheader("🖼️ MRI Visual Analytics & Feature Differences")
    st.markdown("Explore visual patterns, pixel intensity variations, and structural differences between healthy and tumor-affected brain MRI scans.")
    st.markdown("---")

    version = active_version()
    tab1, tab2, tab3 = st.tabs(["Average & Variability Analysis", "Average Contrast Differences", "Sample Image Montage"])

    with tab1:
        st.markdown("#### Average & Variability Image Patterns")
        st.info(
            "The mean and standard deviation images reveal macro structural patterns. "
            "Noticeable intensity variations occur around tissue boundaries, though exact differentiation "
            "remains difficult due to individual patient brain anatomical variations."
        )
        col1, col2 = st.columns(2)
        with col1:
            avg_healthy = plt.imread(f'outputs/{version}/avg_var_mri-non-tumor.png')
            st.image(avg_healthy, caption="Healthy Brain - Mean & Variability", use_container_width=True)
        with col2:
            avg_tumor = plt.imread(f'outputs/{version}/avg_var_mri-tumor.png')
            st.image(avg_tumor, caption="Tumor-affected Brain - Mean & Variability", use_container_width=True)

    with tab2:
        st.markdown("#### Mean Contrast Differential")
        st.info(
            "This plot highlights the pixel-wise intensity difference between the average healthy brain scan "
            "and the average tumor scan."
        )
        diff_img = plt.imread(f'outputs/{version}/avg_diff.png')
        st.image(diff_img, caption="Pixel Intensity Difference (Average Tumor vs. Healthy)", use_container_width=True)

    with tab3:
        st.markdown("#### Random Dataset Image Montage")
        data_directory = 'input/validation'
        if os.path.exists(data_directory):
            available_labels = os.listdir(data_directory)
            selected_label = st.selectbox("Select Diagnostic Class", available_labels)
            
            if st.button("🖼️ Generate Sample Montage"):
                render_image_grid(
                    base_dir=data_directory,
                    category=selected_label,
                    rows=4,
                    cols=3,
                    figure_size=(10, 12)
                )


def render_image_grid(base_dir, category, rows=4, cols=3, figure_size=(10, 12)):
    """
    Renders a grid montage of randomly sampled images for a given category.
    """
    category_path = os.path.join(base_dir, category)
    if not os.path.exists(category_path):
        st.warning(f"Directory {category_path} does not exist.")
        return

    images = os.listdir(category_path)
    total_slots = rows * cols

    if len(images) < total_slots:
        st.warning(f"Not enough images available in subset ({len(images)} found, {total_slots} required).")
        return

    selected_images = random.sample(images, total_slots)
    grid_coords = list(itertools.product(range(rows), range(cols)))

    fig, axes = plt.subplots(rows, cols, figsize=figure_size)
    for idx, img_name in enumerate(selected_images):
        img_path = os.path.join(category_path, img_name)
        img_data = imread(img_path)
        r, c = grid_coords[idx]
        
        ax = axes[r, c] if rows > 1 and cols > 1 else (axes[r] if rows > 1 else axes[c])
        ax.imshow(img_data, cmap='gray')
        ax.set_title(f"{img_data.shape[1]}x{img_data.shape[0]} px", fontsize=9)
        ax.axis('off')

    plt.tight_layout()
    st.pyplot(fig)


# Backward compatibility alias
image_montage = render_image_grid

  