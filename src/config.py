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


RELEASE_FILES = [
    "evaluation.pkl", "image_shape.pkl", "class_indices.pkl", "metrics.json",
    "confusion_matrix.png", "model_training_acc.png", "model_training_losses.png",
    "labels_distribution.png", "avg_var_mri-non-tumor.png", "avg_var_mri-tumor.png", "avg_diff.png",
]
_release_checked = False


def sync_release_reports() -> bool:
    """Fetch v5 report files from the latest GitHub Release once per process.

    evaluation.pkl is downloaded last, so v5 only becomes active when every
    other file it needs is already on disk.
    """
    global _release_checked
    target = OUTPUTS / OWN_VERSION
    if (target / "evaluation.pkl").exists() or _release_checked:
        return (target / "evaluation.pkl").exists()
    _release_checked = True
    import urllib.request

    base = MODEL_URL.rsplit("/", 1)[0]
    target.mkdir(parents=True, exist_ok=True)
    try:
        for name in RELEASE_FILES[1:] + RELEASE_FILES[:1]:
            if not (target / name).exists():
                tmp = target / (name + ".part")
                urllib.request.urlretrieve(f"{base}/{name}", tmp)
                os.replace(tmp, target / name)
    except Exception:
        return False  # no release yet (or offline): keep using v4
    return True


def active_version() -> str:
    forced = os.getenv("BTD_MODEL_VERSION")
    if forced:
        return forced
    sync_release_reports()
    return OWN_VERSION if (OUTPUTS / OWN_VERSION / "evaluation.pkl").exists() else LEGACY_VERSION


def model_path(version: str) -> Path:
    keras_file = OUTPUTS / version / "brain_tumor_detect_model.keras"
    h5_file = OUTPUTS / version / "brain_tumor_detect_model.h5"
    return h5_file if h5_file.exists() and not keras_file.exists() else keras_file


def expects_raw_pixels(version: str) -> bool:
    """v5 has preprocessing inside the model (raw 0-255 input); v4 expects pixels / 255."""
    return model_path(version).suffix == ".keras"
