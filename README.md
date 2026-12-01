# 🧠 Brain Tumor MRI Detector

A Streamlit dashboard that detects brain tumors in MRI scans with a transfer-learning CNN. It also covers the analysis behind the model: what separates healthy and tumor scans visually, how the model was trained, and how it performs on data it has never seen.

> ⚠️ Educational project, not a medical device. Never use it for diagnosis.

## What the dashboard does

| Page | What you get |
|---|---|
| **Overview & Summary** | goals, dataset and approach at a glance |
| **MRI Feature Visualizer** | average and variability images per class, their difference, and image montages |
| **Model Diagnostics & Performance** | test loss/accuracy, confusion matrix, learning curves, label distribution |
| **Interactive Tumor Detection** | upload one or many scans, get tumor/healthy predictions with confidence, download a CSV report |
| **Hypothesis & Evaluation** | the hypotheses tested and what the results showed |

## Model (v5)

- **Backbone:** EfficientNetV2-B0 pretrained on ImageNet, with preprocessing built into the model (raw RGB pixels in, no normalization mismatch possible)
- **Head:** global average pooling, dropout 0.3, sigmoid output
- **Training:** two phases with early stopping. First the head on frozen features (LR 1e-3), then the whole backbone fine-tuned (LR 1e-4, BatchNorm frozen, LR reduced on plateau)
- **Augmentation:** horizontal flips, small rotations, zoom, contrast
- **Data split:** stratified 70 / 15 / 15 (train / validation / test) with a fixed seed. The test split is used only for the final evaluation.
- **Outputs:** `outputs/v5/` holds the metrics (`metrics.json`, `evaluation.pkl`) and every plot the dashboard shows. The model file is published as a GitHub Release asset.

The dashboard uses v5 as soon as its files are available (locally in `outputs/v5/` or from the latest release), and otherwise falls back to the earlier v4 model. You can force a version with `BTD_MODEL_VERSION=v4`.

## Dataset

[Brain Tumor dataset (Jakesh Bohaju, Kaggle)](https://www.kaggle.com/datasets/jakeshbohaju/brain-tumor): 3,762 axial MRI slices labelled tumor (1) or healthy (0). The training script downloads it via `kagglehub`. A small validation sample lives in `input/validation/` for the visualizer page.

## Train the model

**Easiest:** open [`notebooks/train_colab.ipynb`](notebooks/train_colab.ipynb) in Google Colab, choose a T4 GPU and click *Run all*. Then attach every file from the downloaded `btd_v5.zip` to a GitHub Release (tag `v5`). The dashboard fetches the model and reports from the latest release and switches to v5 on its own.

**Locally:**

```bash
pip install -r requirements-train.txt
python -m src.machine_learning.train            # or: --data-dir /path/to/dataset
```

## Run the dashboard

```bash
pip install -r requirements.txt
streamlit run app.py
```

With Docker:

```bash
docker build -t brain-tumor-detector .
docker run -p 8501:8501 brain-tumor-detector
```

## Project structure

```
app.py                              multipage Streamlit entry point
app_pages/                          one module per dashboard page
src/config.py                       active model version, labels, model URL
src/machine_learning/train.py       data split, training, evaluation, report plots
src/machine_learning/predictive_analysis.py   preprocessing, cached model, prediction
notebooks/train_colab.ipynb         one-click GPU training
outputs/v5/                         metrics and plots for the current model
tests/                              offline pytest suite
```

## Tests

```bash
pip install pytest pillow numpy joblib
pytest -q
```

## Tech stack

Python · TensorFlow/Keras · scikit-learn · Streamlit · Plotly · Matplotlib · Docker

## Acknowledgements

This project was inspired by [Brain Tumor Detector by Tomislav Dukez](https://github.com/tomdu3/brain-tumor-detector), whose dashboard structure and earlier CNN versions (up to v4) were the starting point. The v5 model, training pipeline, evaluation, model versioning and robustness fixes are my own work. Dataset by [Jakesh Bohaju](https://www.kaggle.com/datasets/jakeshbohaju/brain-tumor).
