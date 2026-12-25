"""Train one architecture and score it on the held-out test images.

    python train.py --images path/to/images                    # selected model
    python train.py --images path/to/images --arch cnn1_reference
"""

from __future__ import annotations

import argparse
import json
import platform
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import classification_report, confusion_matrix, f1_score

from src import pipeline as p

ROOT = Path(__file__).parent


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--images", required=True, help="folder with one sub-folder per class")
    ap.add_argument("--arch", default="cnn3_depth", choices=list(p.ARCHITECTURES))
    ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--out", default=str(ROOT / "reports" / "rerun"))
    args = ap.parse_args()

    import tensorflow as tf

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    audit = p.audit_images(args.images)
    data = p.clean(audit)
    train, val, test = p.split(data)
    print(f"{len(audit)} files, {len(data)} kept; train/val/test = {len(train)}/{len(val)}/{len(test)}")

    (xtr, ytr), (xva, yva), (xte, yte) = (p.load_pixels(d) for d in (train, val, test))
    model = p.build_cnn(**p.ARCHITECTURES[args.arch])
    history = model.fit(
        p.make_dataset(xtr, ytr, training=True), validation_data=p.make_dataset(xva, yva),
        epochs=args.epochs, verbose=2,
        callbacks=[tf.keras.callbacks.EarlyStopping("val_loss", patience=8, restore_best_weights=True),
                   tf.keras.callbacks.CSVLogger(str(out / "history.csv"))])

    val_pred = model.predict(p.make_dataset(xva, yva), verbose=0).argmax(1)
    pred = model.predict(p.make_dataset(xte, yte), verbose=0).argmax(1)
    report = classification_report(yte, pred, labels=range(len(p.CLASSES)), target_names=p.CLASSES,
                                   output_dict=True, zero_division=0)
    pd.DataFrame({c: report[c] for c in p.CLASSES}).T.round(4).to_csv(
        out / "test_per_class.csv", index_label="class")
    pd.DataFrame(confusion_matrix(yte, pred, labels=range(len(p.CLASSES))), index=p.CLASSES,
                 columns=p.CLASSES).to_csv(out / "test_confusion_matrix.csv", index_label="actual")
    lo, hi = p.bootstrap_macro_f1(yte, pred)
    summary = {
        "architecture": args.arch, "seed": p.SEED, "parameters": int(model.count_params()),
        "files_audited": len(audit), "images_after_cleaning": len(data),
        "split": {"train": len(train), "validation": len(val), "test": len(test)},
        "epochs_run": len(history.history["loss"]),
        "best_epoch": int(np.argmin(history.history["val_loss"])) + 1,
        "validation_macro_f1": round(float(f1_score(yva, val_pred, average="macro")), 4),
        "test_accuracy": round(float((yte == pred).mean()), 4),
        "test_macro_f1": round(float(f1_score(yte, pred, average="macro")), 4),
        "test_macro_f1_95pct_bootstrap": [round(lo, 4), round(hi, 4)],
        "versions": {"python": platform.python_version(), "tensorflow": tf.__version__},
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
