"""
Run MediaPipe on every video of the split manifest and save per-frame features.

    .venv\\Scripts\\python.exe -m ml.extract_features [--force] [--workers 2]

For each video: processed_data/<split>/<video_id>.npz with
    timestamps_ms (T,), features (T, 225) float32, hand_counts (T,), label, class_id
Also writes processed_data/preprocessing.json (window_seconds = median training-clip duration)
and processed_data/<split>/X.npy, y.npy (30 x 225 sequences) for inspection.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from ml.preprocessing import PreprocessingConfig, frame_to_features  # noqa: E402

PROCESSED = PROJECT_ROOT / "processed_data"
MANIFEST = PROJECT_ROOT / "dataset" / "manifests" / "manifest.csv"


def video_id(rel_path: str) -> str:
    p = Path(rel_path)
    return f"{p.parent.name.split('.')[0].strip()}_{p.stem}"


def process_one(args):
    rel_path, abs_path, split, class_index, label, cfg_dict, out_path = args
    from ml.landmarks import extract_video_landmarks
    cfg = PreprocessingConfig.from_dict(cfg_dict)
    t0 = time.time()
    frames = extract_video_landmarks(Path(abs_path), cfg)
    if not frames:
        return rel_path, None, "no frames decoded"
    feats = np.stack([frame_to_features(f, cfg) for f in frames]).astype(np.float32)
    ts = np.array([f.timestamp_ms for f in frames], dtype=np.float64)
    hands = np.array([f.num_hands for f in frames], dtype=np.int8)
    pose = np.array([f.has_pose for f in frames], dtype=bool)
    if not np.all(np.isfinite(feats)):
        return rel_path, None, "non-finite features"
    np.savez_compressed(out_path, timestamps_ms=ts, features=feats, hand_counts=hands, pose_present=pose,
                        label=label, class_id=class_index, rel_path=rel_path)
    stats = {"frames": len(frames), "duration_ms": float(ts[-1] - ts[0]),
             "hand_frame_fraction": float((hands > 0).mean()), "pose_frame_fraction": float(pose.mean()),
             "seconds": round(time.time() - t0, 1)}
    return rel_path, stats, None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true", help="re-extract videos that already have features")
    ap.add_argument("--workers", type=int, default=2)
    args = ap.parse_args()

    import pandas as pd
    if not MANIFEST.exists():
        sys.exit("Run python -m ml.prepare_dataset first")
    df = pd.read_csv(MANIFEST)
    df = df[df["split"].isin(["train", "validation", "test"])]
    cfg = PreprocessingConfig()
    # live window length = median duration of TRAINING clips (clamped to a sensible range)
    med = float(df[df.split == "train"]["duration_s"].median())
    cfg.window_seconds = round(float(np.clip(med, 1.5, 4.0)), 2)
    print(f"{len(df)} videos | processing at {cfg.processing_fps} fps, width {cfg.frame_width}px | "
          f"live window = median train duration = {cfg.window_seconds}s")

    for s in ("train", "validation", "test"):
        (PROCESSED / s).mkdir(parents=True, exist_ok=True)
    # remove stale files from a previous split assignment
    wanted = {(r.split, video_id(r.rel_path)) for r in df.itertuples()}
    for s in ("train", "validation", "test"):
        for f in (PROCESSED / s).glob("*.npz"):
            if (s, f.stem) not in wanted:
                f.unlink()

    jobs = []
    for r in df.itertuples():
        out = PROCESSED / r.split / f"{video_id(r.rel_path)}.npz"
        if out.exists() and not args.force:
            continue
        jobs.append((r.rel_path, str(PROJECT_ROOT / r.video_path), r.split, int(r.class_index), r.display_name,
                     cfg.to_dict(), str(out)))
    print(f"To extract: {len(jobs)} (already done: {len(df) - len(jobs)})")
    stats_all, failures = {}, []
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=max(1, args.workers)) as ex:
        futs = [ex.submit(process_one, j) for j in jobs]
        for i, fut in enumerate(as_completed(futs), 1):
            rel, stats, err = fut.result()
            if err:
                failures.append((rel, err))
                print(f"[{i}/{len(jobs)}] FAILED {rel}: {err}")
            else:
                stats_all[rel] = stats
                print(f"[{i}/{len(jobs)}] {rel}: {stats['frames']} frames, hands in "
                      f"{stats['hand_frame_fraction']:.0%}, pose in {stats['pose_frame_fraction']:.0%} ({stats['seconds']}s)")
    print(f"Extraction time: {time.time() - t0:.0f}s, failures: {len(failures)}")

    (PROCESSED / "preprocessing.json").write_text(json.dumps(cfg.to_dict(), indent=2), encoding="utf-8")
    from ml.training_data import build_plain, load_split
    for s in ("train", "validation", "test"):
        items = load_split(s)
        X, y = build_plain(items, cfg)
        np.save(PROCESSED / s / "X.npy", X)
        np.save(PROCESSED / s / "y.npy", y)
        hand_frac = float(np.mean([np.mean(it["features"][:, :126].any(axis=1)) for it in items])) if items else 0
        print(f"{s:<10} sequences {X.shape}  mean hand-visible frames {hand_frac:.0%}")
    stats_path = PROCESSED / "extraction_stats.json"
    old = json.loads(stats_path.read_text()) if stats_path.exists() else {}
    old.update(stats_all)
    stats_path.write_text(json.dumps({"failures": failures, **old}, indent=1), encoding="utf-8")
    print("Saved processed_data/. Next: python -m ml.train_model")


if __name__ == "__main__":
    main()
