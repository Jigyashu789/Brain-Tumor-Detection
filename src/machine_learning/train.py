"""Train this project's own tumor / healthy MRI classifier (model version v5).

    python -m src.machine_learning.train                   # downloads the Kaggle dataset
    python -m src.machine_learning.train --data-dir PATH   # folder containing "Brain Tumor.csv"

Pipeline: stratified 70/15/15 split -> EfficientNetV2-B0 transfer learning in two
phases (head, then fine-tuning) -> evaluation on the untouched test split.
Writes every file the dashboard reads into outputs/v5/.
"""
from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

from src.config import FOLDER_NAMES, IMG_SIZE, KAGGLE_DATASET, OUTPUTS, OWN_VERSION

SEED = 42


def locate_dataset(data_dir: str | None) -> Tuple[Path, Path]:
    """Return (csv_path, image_folder) for the Kaggle 'Brain Tumor' dataset."""
    if data_dir is None:
        import kagglehub

        data_dir = kagglehub.dataset_download(KAGGLE_DATASET)
    root = Path(data_dir)
    csv_path = next(root.rglob("Brain Tumor.csv"), None)
    image = next((p for p in root.rglob("Image1.jpg")), None)
    if csv_path is None or image is None:
        raise FileNotFoundError(f"'Brain Tumor.csv' and the Image*.jpg folder were not found under {root}")
    return csv_path, image.parent


def read_labels(csv_path: Path, image_dir: Path) -> List[Tuple[Path, int]]:
    """(image path, label) pairs; label 1 = tumor. Rows without an image file are skipped."""
    items = []
    with open(csv_path, newline="") as fh:
        for row in csv.DictReader(fh):
            path = image_dir / f"{row['Image']}.jpg"
            if path.exists():
                items.append((path, int(row["Class"])))
    return items


def stratified_split(items, val=0.15, test=0.15, seed=SEED) -> Dict[str, list]:
    rng = np.random.default_rng(seed)
    splits = {"train": [], "validation": [], "test": []}
    for label in sorted({y for _, y in items}):
        group = [it for it in items if it[1] == label]
        rng.shuffle(group)
        n_test, n_val = round(len(group) * test), round(len(group) * val)
        splits["test"] += group[:n_test]
        splits["validation"] += group[n_test:n_test + n_val]
        splits["train"] += group[n_test + n_val:]
    for v in splits.values():
        rng.shuffle(v)
    return splits


def make_dataset(items, batch_size: int, shuffle: bool):
    import tensorflow as tf

    paths = [str(p) for p, _ in items]
    labels = np.array([y for _, y in items], dtype=np.float32)

    def load(path, label):
        img = tf.io.decode_image(tf.io.read_file(path), channels=3, expand_animations=False)
        img = tf.image.resize(img, (IMG_SIZE, IMG_SIZE))  # raw 0-255; the model normalizes
        return img, label

    ds = tf.data.Dataset.from_tensor_slices((paths, labels))
    if shuffle:
        ds = ds.shuffle(len(paths), seed=SEED)
    return ds.map(load, num_parallel_calls=tf.data.AUTOTUNE).batch(batch_size).prefetch(tf.data.AUTOTUNE)


def build_model():
    import keras
    from keras import layers

    backbone = keras.applications.EfficientNetV2B0(
        include_top=False, weights="imagenet", input_shape=(IMG_SIZE, IMG_SIZE, 3), include_preprocessing=True)
    backbone.trainable = False
    inputs = keras.Input((IMG_SIZE, IMG_SIZE, 3))
    x = keras.Sequential([layers.RandomFlip("horizontal"), layers.RandomRotation(0.05),
                          layers.RandomZoom(0.1), layers.RandomContrast(0.15)], name="augment")(inputs)
    x = backbone(x, training=False)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(0.3)(x)
    outputs = layers.Dense(1, activation="sigmoid")(x)
    return keras.Model(inputs, outputs, name="brain_tumor_detector"), backbone


def save_reports(out: Path, splits, histories, model, test_ds):
    import joblib
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from PIL import Image
    from sklearn.metrics import ConfusionMatrixDisplay, classification_report, confusion_matrix

    # Learning curves (the dashboard expects these two file names)
    hist = {k: sum((h.history.get(k, []) for h in histories), []) for k in
            ("accuracy", "val_accuracy", "loss", "val_loss")}
    for metric, fname in (("accuracy", "model_training_acc.png"), ("loss", "model_training_losses.png")):
        plt.figure(figsize=(6, 4))
        plt.plot(hist[metric], label="train"); plt.plot(hist[f"val_{metric}"], label="validation")
        plt.axvline(len(histories[0].history["loss"]) - 0.5, ls="--", c="grey", lw=1, label="fine-tuning starts")
        plt.title(metric.capitalize()); plt.xlabel("epoch"); plt.legend(); plt.tight_layout()
        plt.savefig(out / fname, dpi=120); plt.close()

    # Test-set evaluation
    loss, acc = model.evaluate(test_ds, verbose=0)[:2]
    joblib.dump([float(loss), float(acc)], out / "evaluation.pkl")
    y_true = np.array([y for _, y in splits["test"]])
    y_prob = model.predict(test_ds, verbose=0).ravel()
    y_pred = (y_prob > 0.5).astype(int)
    ConfusionMatrixDisplay(confusion_matrix(y_true, y_pred), display_labels=FOLDER_NAMES).plot(
        cmap="Blues", colorbar=False)
    plt.title("Test set confusion matrix"); plt.tight_layout()
    plt.savefig(out / "confusion_matrix.png", dpi=120); plt.close()
    report = classification_report(y_true, y_pred, target_names=FOLDER_NAMES, output_dict=True)

    # Label distribution per split
    counts = {s: [sum(1 for _, y in items if y == c) for c in (0, 1)] for s, items in splits.items()}
    x = np.arange(3)
    plt.figure(figsize=(6, 4))
    for c, name in enumerate(FOLDER_NAMES):
        plt.bar(x + (c - 0.5) * 0.38, [counts[s][c] for s in counts], 0.38, label=name)
    plt.xticks(x, list(counts)); plt.ylabel("images"); plt.legend(); plt.title("Labels per split")
    plt.tight_layout(); plt.savefig(out / "labels_distribution.png", dpi=120); plt.close()

    # Average / variability images per class for the MRI visualizer page
    means = {}
    for c, name in enumerate(FOLDER_NAMES):
        paths = [p for p, y in splits["train"] if y == c][:400]
        stack = np.stack([np.asarray(Image.open(p).convert("L").resize((IMG_SIZE, IMG_SIZE)), np.float32) / 255
                          for p in paths])
        means[name] = stack.mean(0)
        fig, axes = plt.subplots(1, 2, figsize=(8, 4))
        for ax, img, title in zip(axes, (stack.mean(0), stack.std(0)), ("Average", "Variability")):
            ax.imshow(img, cmap="gray"); ax.set_title(f"{title}: {name}"); ax.axis("off")
        fig.tight_layout(); fig.savefig(out / f"avg_var_{name}.png", dpi=110); plt.close(fig)
    fig, axes = plt.subplots(1, 3, figsize=(12, 4))
    diff = means["mri-tumor"] - means["mri-non-tumor"]
    for ax, img, title in zip(axes, (means["mri-non-tumor"], means["mri-tumor"], diff),
                              ("Average healthy", "Average tumor", "Difference")):
        ax.imshow(img, cmap="gray" if title != "Difference" else "coolwarm"); ax.set_title(title); ax.axis("off")
    fig.tight_layout(); fig.savefig(out / "avg_diff.png", dpi=110); plt.close(fig)

    joblib.dump((IMG_SIZE, IMG_SIZE, 3), out / "image_shape.pkl")
    joblib.dump({name: i for i, name in enumerate(FOLDER_NAMES)}, out / "class_indices.pkl")
    metrics = {"test_loss": float(loss), "test_accuracy": float(acc),
               "precision_tumor": report["mri-tumor"]["precision"],
               "recall_tumor": report["mri-tumor"]["recall"],
               "f1_macro": report["macro avg"]["f1-score"],
               "split_sizes": {s: len(v) for s, v in splits.items()}}
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2))
    return metrics


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data-dir")
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--head-epochs", type=int, default=8)
    p.add_argument("--fine-tune-epochs", type=int, default=20)
    p.add_argument("--unfreeze", type=int, default=1000, help="backbone layers to fine-tune (default: all)")
    p.add_argument("--fine-tune-lr", type=float, default=1e-4)
    args = p.parse_args(argv)

    import keras

    keras.utils.set_random_seed(SEED)
    out = OUTPUTS / OWN_VERSION
    out.mkdir(parents=True, exist_ok=True)
    csv_path, image_dir = locate_dataset(args.data_dir)
    splits = stratified_split(read_labels(csv_path, image_dir))
    print({s: len(v) for s, v in splits.items()})
    train_ds = make_dataset(splits["train"], args.batch_size, shuffle=True)
    val_ds = make_dataset(splits["validation"], args.batch_size, shuffle=False)
    test_ds = make_dataset(splits["test"], args.batch_size, shuffle=False)

    model, backbone = build_model()
    stop = keras.callbacks.EarlyStopping(monitor="val_loss", patience=3, restore_best_weights=True)
    start = time.time()
    model.compile(keras.optimizers.Adam(1e-3), "binary_crossentropy", metrics=["accuracy"])
    h1 = model.fit(train_ds, validation_data=val_ds, epochs=args.head_epochs, callbacks=[stop])

    backbone.trainable = True
    for layer in backbone.layers[:-args.unfreeze]:
        layer.trainable = False
    for layer in backbone.layers:
        if isinstance(layer, keras.layers.BatchNormalization):
            layer.trainable = False
    model.compile(keras.optimizers.Adam(args.fine_tune_lr), "binary_crossentropy", metrics=["accuracy"])
    h2 = model.fit(train_ds, validation_data=val_ds, epochs=args.fine_tune_epochs, callbacks=[
        keras.callbacks.EarlyStopping(monitor="val_loss", patience=5, restore_best_weights=True),
        keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.3, patience=2, min_lr=1e-7)])

    model.save(out / "brain_tumor_detect_model.keras")
    metrics = save_reports(out, splits, [h1, h2], model, test_ds)
    metrics["training_minutes"] = round((time.time() - start) / 60, 1)
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2))
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
