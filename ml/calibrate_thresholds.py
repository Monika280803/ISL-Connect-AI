"""
Calibrate the live recognition rules (confidence threshold + stability count) on the
VALIDATION split only, by streaming each validation video frame-by-frame through the
exact same Recognizer class the live backend uses.

    .venv\\Scripts\\python.exe -m ml.calibrate_thresholds

Simulation detail (disclosed in reports/calibration.json): each clip is surrounded by
1 second of the clip's own first/last frame repeated, imitating a person standing still
before and after signing in front of a webcam (live windows are a fixed length, while
dataset clips vary in length). No frames are invented beyond these repeats.

Score per configuration = correct_first_accepts - 2 x wrong_first_accepts
(a wrong word is worse than no word). Saves models/trained/recognizer.json.
"""
from __future__ import annotations

import itertools
import json
import sys
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import keras  # noqa: E402

from ml.preprocessing import HAND_FEATURES, PreprocessingConfig  # noqa: E402
from ml.recognizer import Recognizer, RecognizerConfig  # noqa: E402
from ml.training_data import load_split  # noqa: E402

MODEL_DIR = PROJECT_ROOT / "models" / "trained"
REPORTS = PROJECT_ROOT / "reports"
PAD_MS = 1000.0


def stream_frames(item, cfg):
    """Yield (ts, features, n_hands) for a clip with 1 s still padding on both sides."""
    ts, f = item["timestamps_ms"], item["features"]
    step = 1000.0 / cfg.processing_fps
    out = []
    t = 0.0
    for _ in range(int(PAD_MS / step)):
        out.append((t, f[0])); t += step
    base = t - ts[0]
    for ti, fi in zip(ts, f):
        out.append((base + ti, fi))
    t = out[-1][0] + step
    for _ in range(int(PAD_MS / step)):
        out.append((t, f[-1])); t += step
    for ti, fi in out:
        n_hands = int(np.any(fi[:HAND_FEATURES] != 0)) + int(np.any(fi[HAND_FEATURES:2 * HAND_FEATURES] != 0))
        yield ti, fi, n_hands


def run_stream(item, predict, labels, cfg, rcfg):
    rec = Recognizer(predict, labels, cfg, rcfg)
    accepted = []
    reasons = {}
    for ts, f, nh in stream_frames(item, cfg):
        d = rec.add_frame(ts, f, nh)
        if d.accepted:
            accepted.append(d.accepted)
        elif d.ran_model or d.rejection_reason in ("no_hands",):
            reasons[d.rejection_reason] = reasons.get(d.rejection_reason, 0) + 1
    return accepted, reasons


def cached_predictor(model):
    cache = {}

    def predict(seq):
        key = seq.tobytes()
        if key not in cache:
            cache[key] = model.predict_on_batch(seq[None])[0]
        return cache[key]
    return predict


def main():
    model = keras.models.load_model(MODEL_DIR / "isl_model.keras")
    labels_info = json.loads((MODEL_DIR / "labels.json").read_text(encoding="utf-8"))
    labels = [c["display_name"] for c in labels_info["classes"]]
    cfg = PreprocessingConfig.from_dict(json.loads((MODEL_DIR / "preprocessing.json").read_text(encoding="utf-8")))
    items = load_split("validation")
    predict = cached_predictor(model)
    print(f"Calibrating on {len(items)} VALIDATION videos (test split untouched)")

    grid = []
    for thr, stab in itertools.product([0.5, 0.6, 0.7, 0.8, 0.9], [2, 3, 4]):
        rcfg = RecognizerConfig(confidence_threshold=thr, stability_count=stab)
        correct = wrong = none = 0
        for it in items:
            acc, _ = run_stream(it, predict, labels, cfg, rcfg)
            truth = labels[it["class_id"]]
            if not acc:
                none += 1
            elif acc[0] == truth:
                correct += 1
            else:
                wrong += 1
        score = correct - 2 * wrong
        grid.append({"confidence_threshold": thr, "stability_count": stab, "correct_first_word": correct,
                     "wrong_first_word": wrong, "no_word": none, "score": score})
        print(f"  threshold={thr:.2f} stability={stab}  correct={correct:>3} wrong={wrong:>3} none={none:>3}  score={score}")

    # best score; ties -> stricter (higher threshold, then higher stability)
    best = sorted(grid, key=lambda g: (-g["score"], -g["confidence_threshold"], -g["stability_count"]))[0]
    rcfg = RecognizerConfig(confidence_threshold=best["confidence_threshold"],
                            stability_count=best["stability_count"],
                            calibrated_on=f"validation split ({len(items)} videos), streamed simulation")
    (MODEL_DIR / "recognizer.json").write_text(json.dumps(rcfg.to_dict(), indent=2), encoding="utf-8")
    REPORTS.mkdir(exist_ok=True)
    (REPORTS / "calibration.json").write_text(json.dumps({
        "validation_videos": len(items), "grid": grid, "selected": best,
        "simulation": "each validation clip streamed at processing_fps with 1 s of its first/last frame repeated "
                      "before/after, through ml.recognizer.Recognizer (same code as live backend)",
        "objective": "correct_first_word - 2 * wrong_first_word",
    }, indent=2), encoding="utf-8")
    print(f"\nSelected threshold={best['confidence_threshold']} stability={best['stability_count']} "
          f"-> saved models/trained/recognizer.json")


if __name__ == "__main__":
    main()
