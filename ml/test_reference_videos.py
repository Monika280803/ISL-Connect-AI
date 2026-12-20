"""
End-to-end pipeline test on the ACTUAL reference video of every sign (plus, with --all, every
test-split video):

  decode -> MediaPipe landmarks -> shared preprocessing -> 30-frame sequence -> trained model
  and, separately, a frame-by-frame "live simulation" through the same Recognizer as the backend.

    .venv\\Scripts\\python.exe -m ml.test_reference_videos [--all-test]

Writes reports/reference_video_results.csv. The 'split' column shows whether a video was used
for training: a correct answer on a TRAINING video is NOT evidence that the model generalises.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import keras  # noqa: E402

from ml.calibrate_thresholds import cached_predictor, run_stream  # noqa: E402
from ml.dataset_loader import load_targets, local_path  # noqa: E402
from ml.landmarks import extract_video_landmarks  # noqa: E402
from ml.preprocessing import PreprocessingConfig, frame_to_features, frames_to_sequence  # noqa: E402
from ml.recognizer import RecognizerConfig  # noqa: E402

MODEL_DIR = PROJECT_ROOT / "models" / "trained"
REPORTS = PROJECT_ROOT / "reports"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--all-test", action="store_true", help="also run every test-split video")
    args = ap.parse_args()

    model = keras.models.load_model(MODEL_DIR / "isl_model.keras")
    labels = [c["display_name"] for c in json.loads((MODEL_DIR / "labels.json").read_text())["classes"]]
    cfg = PreprocessingConfig.from_dict(json.loads((MODEL_DIR / "preprocessing.json").read_text()))
    rcfg = RecognizerConfig.from_dict(json.loads((MODEL_DIR / "recognizer.json").read_text())) \
        if (MODEL_DIR / "recognizer.json").exists() else RecognizerConfig()
    splits = json.loads((PROJECT_ROOT / "dataset" / "manifests" / "split_manifest.json").read_text())
    targets = load_targets()
    predict = cached_predictor(model)

    videos = []
    for c in targets["classes"]:
        rel = f"{c['category']}/{c['official_label']}/{targets['reference_videos'][c['id']]}"
        videos.append((rel, c["display_name"], "reference"))
        if args.all_test:
            for t in splits["test"]:
                if t.startswith(f"{c['category']}/{c['official_label']}/"):
                    videos.append((t, c["display_name"], "test"))

    rows = []
    for rel, expected, kind in videos:
        p = local_path(rel)
        split = next((s for s in ("train", "validation", "test") if rel in splits.get(s, [])), "not in split")
        if not p.exists():
            rows.append({"video": Path(rel).name, "rel_path": rel, "kind": kind, "expected": expected, "split": split,
                         "error": "video file missing"})
            continue
        frames = extract_video_landmarks(p, cfg)  # 1-2. decode + landmarks
        feats = np.stack([frame_to_features(f, cfg) for f in frames])  # 3. shared preprocessing
        ts = [f.timestamp_ms for f in frames]
        seq = frames_to_sequence(ts, feats, cfg)  # 4. temporal sequence
        probs = predict(seq)  # 5. model
        order = np.argsort(probs)[::-1]
        item = {"timestamps_ms": np.array(ts), "features": feats}
        accepted, reasons = run_stream(item, predict, labels, cfg, rcfg)  # live-rule simulation
        row = {
            "video": Path(rel).name, "rel_path": rel, "kind": kind, "expected": expected, "split": split,
            "frames": len(frames), "hand_frames_pct": round(100 * float(np.mean([f.num_hands > 0 for f in frames])), 1),
            "pose_frames_pct": round(100 * float(np.mean([f.has_pose for f in frames])), 1),
            "whole_clip_prediction": labels[order[0]], "whole_clip_confidence": round(float(probs[order[0]]), 4),
            "second_choice": f"{labels[order[1]]} ({probs[order[1]]:.2f})",
            "whole_clip_correct": labels[order[0]] == expected,
            "live_simulation_accepted": " ".join(accepted),
            "live_simulation_correct": bool(accepted) and accepted[0] == expected,
            "live_rejection_reasons": json.dumps(reasons), "error": "",
        }
        rows.append(row)
        print(f"{kind:<9} {expected:<13} {Path(rel).name:<14} split={split:<10} -> {row['whole_clip_prediction']} "
              f"({row['whole_clip_confidence']:.2f}) live accepted={accepted or 'nothing'} reasons={reasons}")

    REPORTS.mkdir(exist_ok=True)
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(REPORTS / "reference_video_results.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    ok = [r for r in rows if not r.get("error")]
    print(f"\nWhole-clip correct: {sum(r['whole_clip_correct'] for r in ok)}/{len(ok)}; "
          f"live-simulation correct first word: {sum(r['live_simulation_correct'] for r in ok)}/{len(ok)}")
    print("Saved reports/reference_video_results.csv")


if __name__ == "__main__":
    main()
