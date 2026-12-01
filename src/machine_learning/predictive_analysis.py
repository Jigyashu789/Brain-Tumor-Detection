import streamlit as st
import numpy as np
import pandas as pd
import plotly.express as px
from tensorflow.keras.models import load_model
from PIL import Image
from src.data_management import read_serialized_object


def render_probability_chart(prediction_probability, predicted_label):
    """
    Renders an interactive probability distribution chart using Plotly Express.
    """
    probabilities_df = pd.DataFrame(
        data=[0.0, 0.0],
        index=['Healthy Brain', 'Tumor'],
        columns=['Probability']
    )
    probabilities_df.loc[predicted_label] = prediction_probability
    for label in probabilities_df.index:
        if label != predicted_label:
            probabilities_df.loc[label] = 1.0 - prediction_probability
            
    probabilities_df['Probability'] = probabilities_df['Probability'].round(4)
    probabilities_df['Diagnostic Category'] = probabilities_df.index

    fig = px.bar(
        probabilities_df,
        x='Diagnostic Category',
        y='Probability',
        color='Diagnostic Category',
        color_discrete_map={'Healthy Brain': '#2e7d32', 'Tumor': '#d32f2f'},
        range_y=[0, 1.05],
        text_auto='.2%',
        title='Model Confidence Distribution',
        height=350,
        template='plotly_white'
    )
    fig.update_layout(showlegend=False, title_x=0.5)
    st.plotly_chart(fig, use_container_width=True)


@st.cache_resource(show_spinner="Loading model...")
def get_trained_model(version='v4'):
    """
    Loads the trained model once per process instead of on every prediction.
    """
    return load_model(f"outputs/{version}/brain_tumor_detect_model.h5")


def preprocess_mri_input(image_obj, version='v4'):
    """
    Resizes and normalizes input image according to the model configuration.
    The model expects RGB input, so grayscale (L), palette (P) and RGBA images
    are converted first; otherwise prediction fails on the channel dimension.
    """
    target_shape = read_serialized_object(file_path=f"outputs/{version}/image_shape.pkl")
    rgb_img = image_obj.convert("RGB")
    resized_img = rgb_img.resize((target_shape[1], target_shape[0]), Image.LANCZOS)
    normalized_array = np.expand_dims(np.asarray(resized_img, dtype=np.float32), axis=0) / 255.0

    return normalized_array


def run_mri_prediction(processed_image, version='v4'):
    """
    Performs prediction on a processed image with the cached pre-trained model.
    """
    trained_model = get_trained_model(version)

    raw_output_proba = float(trained_model.predict(processed_image, verbose=0)[0, 0])

    category_map = {0: 'Healthy Brain', 1: 'Tumor'}
    is_tumor = raw_output_proba > 0.5
    predicted_label = category_map[int(is_tumor)]

    confidence_score = raw_output_proba if is_tumor else (1.0 - raw_output_proba)

    if is_tumor:
        st.error(f"⚠️ Diagnostic Analysis: The MRI scan indicates potential **{predicted_label}** detected with {confidence_score:.2%} confidence.")
    else:
        st.success(f"✅ Diagnostic Analysis: The MRI scan indicates a **{predicted_label}** with {confidence_score:.2%} confidence.")

    return confidence_score, predicted_label


# Compatibility aliases
plot_predictions_probabilities = render_probability_chart
resize_input_image = preprocess_mri_input
load_model_and_predict = run_mri_prediction

