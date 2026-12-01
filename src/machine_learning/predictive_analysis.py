import streamlit as st
import numpy as np
import pandas as pd
import plotly.express as px
from tensorflow.keras.models import load_model
from PIL import Image
from src.config import CLASS_LABELS, MODEL_URL, active_version, expects_raw_pixels, model_path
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
def get_trained_model(version=None):
    """
    Loads the trained model once per process; downloads our own model from
    the latest GitHub Release the first time if it isn't on disk yet.
    """
    version = version or active_version()
    path = model_path(version)
    if not path.exists():
        import os
        import urllib.request
        tmp = path.with_suffix(".part")
        urllib.request.urlretrieve(MODEL_URL, tmp)
        os.replace(tmp, path)
    return load_model(str(path), compile=False)


def preprocess_mri_input(image_obj, version=None):
    """
    Resizes and normalizes input image according to the model configuration.
    The model expects RGB input, so grayscale (L), palette (P) and RGBA images
    are converted first; otherwise prediction fails on the channel dimension.
    """
    version = version or active_version()
    target_shape = read_serialized_object(file_path=f"outputs/{version}/image_shape.pkl")
    rgb_img = image_obj.convert("RGB")
    resized_img = rgb_img.resize((target_shape[1], target_shape[0]), Image.LANCZOS)
    batch = np.expand_dims(np.asarray(resized_img, dtype=np.float32), axis=0)

    return batch if expects_raw_pixels(version) else batch / 255.0


def run_mri_prediction(processed_image, version=None):
    """
    Performs prediction on a processed image with the cached pre-trained model.
    """
    trained_model = get_trained_model(version)

    raw_output_proba = float(trained_model.predict(processed_image, verbose=0)[0, 0])

    is_tumor = raw_output_proba > 0.5
    predicted_label = CLASS_LABELS[int(is_tumor)]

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

