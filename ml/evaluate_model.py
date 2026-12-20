"""
Evaluate the trained model on the held-out TEST split (plus train/validation for comparison).

    .venv\\Scripts\\python.exe -m ml.evaluate_model      (Windows)
    .venv/bin/python -m ml.evaluate_model               (Linux)

Writes reports/evaluation.json, classification_report.csv, confusion_matrix.png,
confusion_matrix.json and per_class_metrics.png.
"""
from __future__ import annotations

import json
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import keras  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.metrics import (accuracy_score, classification_report, confusion_matrix,  # noqa: E402
                             f1_score, precision_score, recall_score)

from ml.preprocessing import PreprocessingConfig  # noqa: E402
from ml.training_data import build_plain, load_split  # noqa: E402

MODEL_DIR = PROJECT_ROOT / "models" / "trained"
REPORTS = PROJECT_ROOT / "reports"


def main():
    model = keras.models.load_model(MODEL_DIR / "isl_model.keras")
    labels = json.loads((MODEL_DIR / "labels.json").read_text(encoding="utf-8"))["classes"]
    names = [c["display_name"] for c in labels]
    cfg = PreprocessingConfig.from_dict(json.loads((MODEL_DIR / "preprocessing.json").read_text(encoding="utf-8")))
    n = len(names)

    results = {}
    for split in ("train", "validation", "test"):
        items = load_split(split)
        X, y = build_plain(items, cfg)
        if len(X) == 0:
            results[split] = None
            continue
        loss, acc = model.evaluate(X, y, verbose=0)
        results[split] = {"videos": len(items), "accuracy": float(acc), "loss": float(loss),
                          "items": items, "X": X, "y": y}
        print(f"{split:<10} videos={len(items):>4}  accuracy={acc:.4f}  loss={loss:.4f}")

    test = results["test"]
    if test is None:
        sys.exit("Test split is empty - cannot evaluate.")
    X, y = test["X"], test["y"]
    probs = model.predict(X, verbose=0)
    pred = probs.argmax(1)

    # latency: single-sequence predictions, like live use
    one = X[:1]
    model.predict_on_batch(one)  # warm-up; same call as the live backend
    times = []
    for i in range(100):
        t0 = time.perf_counter()
        model.predict_on_batch(X[i % len(X)][None])
        times.append((time.perf_counter() - t0) * 1000)

    cm = confusion_matrix(y, pred, labels=list(range(n)))
    report = classification_report(y, pred, labels=list(range(n)), target_names=names,
                                   output_dict=True, zero_division=0)
    pd.DataFrame(report).transpose().to_csv(REPORTS / "classification_report.csv", float_format="%.4f")

    per_video = [{"video_id": it["video_id"], "expected": names[t], "predicted": names[p],
                  "confidence": round(float(pr[p]), 4), "correct": bool(t == p)}
                 for it, t, p, pr in zip(test["items"], y, pred, probs)]
    evaluation = {
        "created": datetime.now().isoformat(timespec="seconds"),
        "classes": names,
        "train_accuracy": results["train"]["accuracy"] if results["train"] else None,
        "validation_accuracy": results["validation"]["accuracy"] if results["validation"] else None,
        "validation_loss": results["validation"]["loss"] if results["validation"] else None,
        "test_accuracy": float(accuracy_score(y, pred)),
        "test_loss": test["loss"],
        "test_videos": int(len(y)),
        "correct_predictions": int((pred == y).sum()),
        "incorrect_predictions": int((pred != y).sum()),
        "precision_macro": float(precision_score(y, pred, average="macro", zero_division=0)),
        "recall_macro": float(recall_score(y, pred, average="macro", zero_division=0)),
        "f1_macro": float(f1_score(y, pred, average="macro", zero_division=0)),
        "precision_weighted": float(precision_score(y, pred, average="weighted", zero_division=0)),
        "recall_weighted": float(recall_score(y, pred, average="weighted", zero_division=0)),
        "f1_weighted": float(f1_score(y, pred, average="weighted", zero_division=0)),
        "per_class": {name: {k: float(report[name][k]) for k in ("precision", "recall", "f1-score", "support")}
                      for name in names},
        "confusion_matrix": cm.tolist(),
        "inference_latency_ms_median": round(float(np.median(times)), 2),
        "inference_latency_ms_p95": round(float(np.percentile(times, 95)), 2),
        "per_video_predictions": per_video,
        "notes": [
            "Test accuracy is measured on held-out test videos never used for training, model selection or threshold calibration.",
            "Live 'confidence' in the app is the model's softmax probability for one window, not a measured accuracy.",
        ],
    }
    (REPORTS / "evaluation.json").write_text(json.dumps(evaluation, indent=2), encoding="utf-8")
    (REPORTS / "confusion_matrix.json").write_text(json.dumps({"labels": names, "matrix": cm.tolist()}, indent=2),
                                                   encoding="utf-8")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import seaborn as sns
    fig, ax = plt.subplots(figsize=(6.5, 5.2))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Purples", xticklabels=names, yticklabels=names, cbar=False, ax=ax)
    ax.set_xlabel("Predicted sign"); ax.set_ylabel("True sign")
    ax.set_title(f"Confusion matrix - held-out test set ({len(y)} videos)")
    fig.tight_layout(); fig.savefig(REPORTS / "confusion_matrix.png", dpi=130); plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 4))
    xs = np.arange(n)
    for i, (k, c) in enumerate((("precision", "#4338CA"), ("recall", "#7C3AED"), ("f1-score", "#047857"))):
        ax.bar(xs + (i - 1) * 0.27, [report[nm][k] for nm in names], width=0.27, label=k, color=c)
    ax.set_xticks(xs, names); ax.set_ylim(0, 1.05); ax.legend(); ax.set_title("Per-class test performance")
    fig.tight_layout(); fig.savefig(REPORTS / "per_class_metrics.png", dpi=130); plt.close(fig)

    print(f"\nHeld-out TEST accuracy: {evaluation['test_accuracy']:.4f} "
          f"({evaluation['correct_predictions']}/{len(y)} correct)")
    print(f"Macro F1: {evaluation['f1_macro']:.4f}  Weighted F1: {evaluation['f1_weighted']:.4f}")
    print(f"Median single-sequence latency: {evaluation['inference_latency_ms_median']} ms")
    print("Confusion matrix (rows = true, cols = predicted):")
    print(pd.DataFrame(cm, index=names, columns=names))


if __name__ == "__main__":
    main()
