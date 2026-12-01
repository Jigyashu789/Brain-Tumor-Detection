"""Which trained model the dashboard uses, and where to get it.

v5 is this project's own EfficientNetV2 model (trained with
src/machine_learning/train.py or notebooks/train_colab.ipynb). Its report
files live in outputs/v5/ and the model file itself is downloaded from the
latest GitHub Release. Until v5 has been published, the dashboard falls back
to the legacy v4 model.
"""
import os
from pathlib import Path

OUTPUTS = Path("outputs")
OWN_VERSION = "v5"
LEGACY_VERSION = "v4"
CLASS_LABELS = {0: "Healthy Brain", 1: "Tumor"}
FOLDER_NAMES = ["mri-non-tumor", "mri-tumor"]  # index == label
IMG_SIZE = 224
KAGGLE_DATASET = "jakeshbohaju/brain-tumor"
MODEL_URL = os.getenv(
    "BTD_MODEL_URL",
    "https://github.com/Jigyashu789/Brain-Tumor-Detection/releases/latest/download/brain_tumor_detect_model.keras",
)


def active_version() -> str:
    forced = os.getenv("BTD_MODEL_VERSION")
    if forced:
        return forced
    return OWN_VERSION if (OUTPUTS / OWN_VERSION / "evaluation.pkl").exists() else LEGACY_VERSION


def model_path(version: str) -> Path:
    keras_file = OUTPUTS / version / "brain_tumor_detect_model.keras"
    h5_file = OUTPUTS / version / "brain_tumor_detect_model.h5"
    return h5_file if h5_file.exists() and not keras_file.exists() else keras_file


def expects_raw_pixels(version: str) -> bool:
    """v5 has preprocessing inside the model (raw 0-255 input); v4 expects pixels / 255."""
    return model_path(version).suffix == ".keras"
