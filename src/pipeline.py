"""Image audit, leakage-safe splitting, input pipeline and CNN definitions."""

from __future__ import annotations

import hashlib
import os
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

import numpy as np
import pandas as pd
from PIL import Image, ImageOps
from sklearn.model_selection import train_test_split

SEED = 42
CLASSES = ["cardboard", "paper", "metal", "plastic", "green-glass", "clothes", "shoes"]
IMAGE_SIZE = (224, 224)
BATCH = 32

# CNN-1 is the reference. Every other row changes one architectural feature.
ARCHITECTURES = {
    "cnn1_reference": {"filters": [32, 64], "kernel": 3, "head": "gap"},
    "cnn2_width": {"filters": [64, 128], "kernel": 3, "head": "gap"},
    "cnn3_depth": {"filters": [32, 64, 128], "kernel": 3, "head": "gap"},
    "cnn4_kernel": {"filters": [32, 64], "kernel": 5, "head": "gap"},
    "cnn5_flatten": {"filters": [32, 64], "kernel": 3, "head": "flatten"},
}


def pixel_hash(path) -> str:
    """Hash orientation-corrected RGB pixels, so re-encoded copies still match."""
    with Image.open(path) as im:
        rgb = ImageOps.exif_transpose(im).convert("RGB")
        return hashlib.sha256(str(rgb.size).encode() + rgb.tobytes()).hexdigest()


def audit_images(root) -> pd.DataFrame:
    """One row per file: class, true format, size, readability and pixel hash."""
    rows = []
    for cls in CLASSES:
        folder = Path(root) / cls
        if not folder.is_dir():
            raise FileNotFoundError(f"Expected a class folder at {folder}")
        for path in sorted(q for q in folder.iterdir() if q.is_file() and not q.name.startswith(".")):
            row = {"path": str(path), "label": cls, "readable": True}
            try:
                with Image.open(path) as im:
                    row.update(format=im.format, mode=im.mode, width=im.width, height=im.height)
                row["pixel_hash"] = pixel_hash(path)
            except (OSError, ValueError):
                row["readable"] = False
            rows.append(row)
    return pd.DataFrame(rows)


def clean(audit: pd.DataFrame) -> pd.DataFrame:
    """Drop unreadable files and repeat copies; refuse duplicates with conflicting labels."""
    ok = audit[audit["readable"]]
    if (ok.groupby("pixel_hash")["label"].nunique() > 1).any():
        raise ValueError("The same image appears under two labels; resolve this by hand first")
    return ok.drop_duplicates("pixel_hash").reset_index(drop=True)


def split(df: pd.DataFrame, seed=SEED):
    """Stratified 56/14/30 train/validation/test split, made after de-duplication."""
    dev, test = train_test_split(df, test_size=0.30, random_state=seed, stratify=df["label"])
    train, val = train_test_split(dev, test_size=0.20, random_state=seed, stratify=dev["label"])
    groups = [set(d["pixel_hash"]) for d in (train, val, test)]
    if groups[0] & groups[1] or groups[0] & groups[2] or groups[1] & groups[2]:
        raise AssertionError("An image appears in more than one split")
    return tuple(d.reset_index(drop=True) for d in (train, val, test))


def load_pixels(df: pd.DataFrame, size=IMAGE_SIZE) -> tuple[np.ndarray, np.ndarray]:
    """Decode by content rather than extension; keep uint8 so the set fits in memory."""
    x = np.empty((len(df), *size, 3), dtype="uint8")
    for i, path in enumerate(df["path"]):
        with Image.open(path) as im:
            rgb = ImageOps.exif_transpose(im).convert("RGB")
            x[i] = np.asarray(rgb.resize(size[::-1], Image.Resampling.BILINEAR))
    return x, df["label"].map(CLASSES.index).to_numpy("int32")


def make_dataset(x, y, training=False, seed=SEED):
    """Batches scaled to [0, 1]. Flip, rotation and zoom apply to training only."""
    import tensorflow as tf

    ds = tf.data.Dataset.from_tensor_slices((x, y))
    if training:
        ds = ds.shuffle(len(x), seed=seed, reshuffle_each_iteration=True)
    ds = ds.batch(BATCH).map(lambda a, b: (tf.cast(a, tf.float32) / 255.0, b), tf.data.AUTOTUNE)
    if training:
        augment = tf.keras.Sequential([
            tf.keras.layers.RandomFlip("horizontal", seed=seed),
            tf.keras.layers.RandomRotation(0.05, fill_mode="reflect", seed=seed + 1),
            tf.keras.layers.RandomZoom(0.10, 0.10, fill_mode="reflect", seed=seed + 2),
        ])
        ds = ds.map(lambda a, b: (tf.clip_by_value(augment(a, training=True), 0.0, 1.0), b),
                    tf.data.AUTOTUNE)
    return ds.prefetch(tf.data.AUTOTUNE)


def build_cnn(filters, kernel, head, size=IMAGE_SIZE, seed=SEED):
    import tensorflow as tf
    from tensorflow.keras import layers as kl

    tf.keras.utils.set_random_seed(seed)
    inputs = x = kl.Input((*size, 3))
    for f in filters:
        x = kl.MaxPooling2D()(kl.Conv2D(f, kernel, padding="same", activation="relu")(x))
    x = kl.GlobalAveragePooling2D()(x) if head == "gap" else kl.Flatten()(x)
    x = kl.Dropout(0.3)(kl.Dense(128, activation="relu")(x))
    model = tf.keras.Model(inputs, kl.Dense(len(CLASSES), activation="softmax")(x))
    model.compile(optimizer=tf.keras.optimizers.RMSprop(0.001),
                  loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    return model


def bootstrap_macro_f1(y_true, y_pred, iterations=1000, seed=SEED):
    """95% interval from resampling test images within each class."""
    rng = np.random.default_rng(seed)
    k = len(CLASSES)
    groups = [np.flatnonzero(y_true == c) for c in range(k)]
    out = []
    for _ in range(iterations):
        idx = np.concatenate([rng.choice(g, len(g)) for g in groups if len(g)])
        cm = np.bincount(y_true[idx] * k + y_pred[idx], minlength=k * k).reshape(k, k)
        out.append((2 * np.diag(cm) / np.maximum(cm.sum(0) + cm.sum(1), 1)).mean())
    return tuple(float(v) for v in np.percentile(out, [2.5, 97.5]))
