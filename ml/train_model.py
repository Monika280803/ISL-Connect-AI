"""
Train the ISL gesture classifier on REAL processed landmark features.

Run from the project root (folder that contains ml/ and backend/):
    Windows : .venv\\Scripts\\python.exe -m ml.train_model
    Linux   : .venv/bin/python -m ml.train_model

Useful options:
    --arch lstm|small_lstm|gru   model architecture (default lstm = the brief's baseline)
    --compare                    train all three, pick the best by VALIDATION accuracy
    --epochs 50 --batch-size 16 --lr 0.001 --seed 42 --augment-copies 10

Never touches the test split. An existing model in the output folder is backed up first.
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import keras  # noqa: E402
from sklearn.utils.class_weight import compute_class_weight  # noqa: E402

from ml.model import ARCHITECTURES  # noqa: E402
from ml.preprocessing import PreprocessingConfig  # noqa: E402
from ml.training_data import AugmentConfig, build_augmented, build_plain, load_split  # noqa: E402

PROCESSED = PROJECT_ROOT / "processed_data"
REPORTS = PROJECT_ROOT / "reports"


class LRLogger(keras.callbacks.Callback):
    def on_epoch_end(self, epoch, logs=None):
        lr = float(keras.ops.convert_to_numpy(self.model.optimizer.learning_rate))
        if logs is not None:
            logs["learning_rate"] = lr
        print(f"    learning rate after epoch {epoch + 1}: {lr:.6f}")


def measure_latency(model, cfg, n=50):
    x = np.zeros((1, cfg.sequence_length, cfg.features_per_frame), np.float32)
    model.predict_on_batch(x)  # warm-up (same call the live backend uses)
    times = []
    for _ in range(n):
        t0 = time.perf_counter()
        model.predict_on_batch(x)
        times.append((time.perf_counter() - t0) * 1000)
    return float(np.median(times))


def train_one(arch, args, cfg, n_classes, Xtr, ytr, Xval, yval, class_weight, ckpt_dir):
    keras.utils.set_random_seed(args.seed)
    model = ARCHITECTURES[arch](cfg.sequence_length, cfg.features_per_frame, n_classes,
                                dropout=args.dropout, lr=args.lr)
    model.summary(print_fn=lambda s, **k: print("   ", s))
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    callbacks = [
        keras.callbacks.EarlyStopping(monitor="val_loss", patience=args.patience, restore_best_weights=True,
                                      verbose=1),
        keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=max(2, args.patience // 2),
                                          min_lr=1e-5, verbose=1),
        keras.callbacks.ModelCheckpoint(str(ckpt_dir / f"{arch}_best.keras"), monitor="val_loss",
                                        save_best_only=True, verbose=0),
        LRLogger(),
    ]
    t0 = time.time()
    hist = model.fit(Xtr, ytr, validation_data=(Xval, yval), epochs=args.epochs, batch_size=args.batch_size,
                     class_weight=class_weight, callbacks=callbacks, shuffle=True, verbose=2)
    duration = time.time() - t0
    history = {k: [float(v) for v in vals] for k, vals in hist.history.items()}
    epochs_done = len(history["loss"])
    best_epoch = int(np.argmin(history["val_loss"])) + 1
    val_loss, val_acc = model.evaluate(Xval, yval, verbose=0)
    return model, {
        "architecture": arch,
        "history": history,
        "epochs_completed": epochs_done,
        "best_epoch": best_epoch,
        "best_val_loss": float(val_loss),
        "best_val_accuracy": float(val_acc),
        "training_seconds": round(duration, 1),
        "parameters": int(model.count_params()),
        "inference_latency_ms_median": round(measure_latency(model, cfg), 2),
    }


def save_curves(history, out_dir: Path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    ep = range(1, len(history["loss"]) + 1)
    for key, name, fname in (("accuracy", "Accuracy", "accuracy_curve.png"), ("loss", "Loss", "loss_curve.png")):
        fig, ax = plt.subplots(figsize=(6.5, 4))
        ax.plot(ep, history[key], label=f"Training {name.lower()} (augmented batches)", color="#4338CA", lw=2)
        ax.plot(ep, history[f"val_{key}"], label=f"Validation {name.lower()}", color="#047857", lw=2)
        ax.set_xlabel("Epoch"); ax.set_ylabel(name); ax.set_title(f"{name} per epoch (actual training run)")
        ax.grid(alpha=0.3); ax.legend()
        fig.tight_layout(); fig.savefig(out_dir / fname, dpi=130); plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--arch", default="lstm", choices=list(ARCHITECTURES))
    ap.add_argument("--compare", action="store_true", help="train all architectures, keep the best on validation")
    ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--dropout", type=float, default=0.4)
    ap.add_argument("--patience", type=int, default=10)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--augment-copies", type=int, default=10)
    ap.add_argument("--output-dir", default=str(PROJECT_ROOT / "models" / "trained"))
    args = ap.parse_args()

    labels_info = json.loads((PROCESSED / "labels.json").read_text(encoding="utf-8"))
    cfg = PreprocessingConfig.from_dict(json.loads((PROCESSED / "preprocessing.json").read_text(encoding="utf-8")))
    classes = labels_info["classes"]
    n_classes = len(classes)

    train_items, val_items = load_split("train"), load_split("validation")
    if not train_items or not val_items:
        sys.exit("No processed features found. Run: python -m ml.extract_features")
    aug = AugmentConfig(copies_per_video=args.augment_copies)
    Xtr, ytr = build_augmented(train_items, cfg, aug, seed=args.seed)
    Xtr_plain, ytr_plain = build_plain(train_items, cfg)
    Xval, yval = build_plain(val_items, cfg)
    print(f"Classes ({n_classes}): {[c['display_name'] for c in classes]}")
    print(f"Training videos: {len(train_items)} -> {len(Xtr)} sequences after augmentation "
          f"(x{args.augment_copies} copies, training split only)")
    print(f"Validation videos: {len(val_items)} (no augmentation). Test split is NOT loaded here.")
    print(f"Input shape: {Xtr.shape[1:]}")

    counts = np.bincount(ytr_plain, minlength=n_classes)
    class_weight = None
    if counts.min() > 0 and counts.max() / counts.min() > 1.2:
        w = compute_class_weight("balanced", classes=np.arange(n_classes), y=ytr_plain)
        class_weight = {i: float(v) for i, v in enumerate(w)}
        print(f"Class imbalance detected {counts.tolist()} -> class weights {class_weight}")
    else:
        print(f"Training class counts {counts.tolist()} are balanced -> no class weights")

    out_dir = Path(args.output_dir)
    ckpt_dir = PROJECT_ROOT / "models" / "checkpoints" / datetime.now().strftime("%Y%m%d_%H%M%S")
    archs = list(ARCHITECTURES) if args.compare else [args.arch]
    results, models = [], {}
    for arch in archs:
        print(f"\n===== Training architecture: {arch} =====")
        m, r = train_one(arch, args, cfg, n_classes, Xtr, ytr, Xval, yval, class_weight, ckpt_dir)
        _, r["train_accuracy_unaugmented"] = m.evaluate(Xtr_plain, ytr_plain, verbose=0)
        r["train_accuracy_unaugmented"] = float(r["train_accuracy_unaugmented"])
        print(f"--> {arch}: epochs={r['epochs_completed']} best_epoch={r['best_epoch']} "
              f"train_acc={r['train_accuracy_unaugmented']:.3f} val_acc={r['best_val_accuracy']:.3f} "
              f"val_loss={r['best_val_loss']:.3f} latency={r['inference_latency_ms_median']}ms")
        results.append(r); models[arch] = m

    # choose by validation accuracy, then lower validation loss (never the test set)
    best = sorted(results, key=lambda r: (-r["best_val_accuracy"], r["best_val_loss"]))[0]
    model = models[best["architecture"]]
    print(f"\nSelected architecture: {best['architecture']} (highest validation accuracy, ties -> lower val loss)")

    # back up any existing model instead of overwriting it
    out_dir.mkdir(parents=True, exist_ok=True)
    if (out_dir / "isl_model.keras").exists():
        backup = out_dir.parent / "previous" / datetime.now().strftime("%Y%m%d_%H%M%S")
        backup.mkdir(parents=True, exist_ok=True)
        for f in out_dir.iterdir():
            if f.is_file():
                shutil.copy2(f, backup / f.name)
        print(f"Existing model backed up to {backup.relative_to(PROJECT_ROOT)}")

    model.save(out_dir / "isl_model.keras")
    (out_dir / "labels.json").write_text(json.dumps(labels_info, indent=2), encoding="utf-8")
    (out_dir / "preprocessing.json").write_text(json.dumps(cfg.to_dict(), indent=2), encoding="utf-8")
    lines = []
    model.summary(print_fn=lambda s, **k: lines.append(s))
    (out_dir / "model_summary.txt").write_text("\n".join(lines), encoding="utf-8")
    train_cfg = {
        "created": datetime.now().isoformat(timespec="seconds"),
        "selected_architecture": best["architecture"],
        "max_epochs": args.epochs, "batch_size": args.batch_size, "learning_rate": args.lr,
        "dropout": args.dropout, "early_stopping_patience": args.patience, "seed": args.seed,
        "optimizer": "Adam", "loss": "sparse_categorical_crossentropy",
        "augmentation": aug.to_dict(), "class_weight": class_weight,
        "train_videos": len(train_items), "train_sequences_after_augmentation": int(len(Xtr)),
        "validation_videos": len(val_items), "sequence_length": cfg.sequence_length,
        "features_per_frame": cfg.features_per_frame,
    }
    (out_dir / "training_config.json").write_text(json.dumps(train_cfg, indent=2), encoding="utf-8")

    REPORTS.mkdir(exist_ok=True)
    history_report = {**train_cfg, **{k: v for k, v in best.items()}, "note":
                      "'accuracy'/'loss' are measured on augmented training batches with dropout active; "
                      "'train_accuracy_unaugmented' re-evaluates the final model on the original training videos."}
    (REPORTS / "training_history.json").write_text(json.dumps(history_report, indent=2), encoding="utf-8")
    (REPORTS / "model_comparison.json").write_text(json.dumps(
        [{k: v for k, v in r.items() if k != "history"} for r in results], indent=2), encoding="utf-8")
    save_curves(best["history"], REPORTS)
    print(f"\nSaved model to {(out_dir / 'isl_model.keras').relative_to(PROJECT_ROOT)}")
    print("Saved reports/training_history.json, accuracy_curve.png, loss_curve.png, model_comparison.json")
    print("Next: python -m ml.calibrate_thresholds  then  python -m ml.evaluate_model")


if __name__ == "__main__":
    main()
