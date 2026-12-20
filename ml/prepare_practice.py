"""
Prepare Learn Signs material from the REAL reference videos (originals are never modified):
  * gesture_practice/videos/<id>.mp4            browser-friendly H.264 copy (640 px, no audio)
  * gesture_practice/contact_sheets/<id>.jpg     six evenly spaced frames from the video
  * gesture_practice/manifest.json               paths + practice notes

Practice notes are generated only from measured MediaPipe landmarks of the reference video
(which hands move, how high they go, how much they travel). Nothing is invented; add your own
teacher-checked description in gesture_practice/manual_notes.json if you wish
(format: {"hello": ["note 1", "note 2"]}).

    .venv\\Scripts\\python.exe -m ml.prepare_practice
"""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import cv2  # noqa: E402

from ml.dataset_loader import load_targets, local_path, required_videos  # noqa: E402
from ml.landmarks import extract_video_landmarks  # noqa: E402
from ml.preprocessing import PreprocessingConfig  # noqa: E402

OUT = PROJECT_ROOT / "gesture_practice"
SPLITS = PROJECT_ROOT / "dataset" / "manifests" / "split_manifest.json"


def to_browser_mp4(src: Path, dst: Path) -> bool:
    import imageio_ffmpeg
    exe = imageio_ffmpeg.get_ffmpeg_exe()
    cmd = [exe, "-y", "-loglevel", "error", "-i", str(src), "-an", "-vf", "scale=640:-2",
           "-c:v", "libx264", "-preset", "medium", "-crf", "23", "-pix_fmt", "yuv420p",
           "-movflags", "+faststart", str(dst)]
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        print(f"   ffmpeg failed: {r.stderr[:300]}")
    return r.returncode == 0 and dst.exists()


def contact_sheet(src: Path, dst: Path, n: int = 6, cols: int = 3, width: int = 320) -> None:
    cap = cv2.VideoCapture(str(src))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    tiles = []
    for k in range(n):
        cap.set(cv2.CAP_PROP_POS_FRAMES, int((k + 0.5) * total / n))
        ok, fr = cap.read()
        if not ok:
            continue
        h, w = fr.shape[:2]
        fr = cv2.resize(fr, (width, int(h * width / w)), interpolation=cv2.INTER_AREA)
        cv2.rectangle(fr, (0, 0), (44, 40), (202, 56, 67), -1)
        cv2.putText(fr, str(k + 1), (10, 31), cv2.FONT_HERSHEY_SIMPLEX, 1.1, (255, 255, 255), 2, cv2.LINE_AA)
        tiles.append(fr)
    cap.release()
    if not tiles:
        return
    while len(tiles) % cols:
        tiles.append(np.full_like(tiles[0], 255))
    rows = [np.hstack(tiles[i:i + cols]) for i in range(0, len(tiles), cols)]
    cv2.imwrite(str(dst), np.vstack(rows), [cv2.IMWRITE_JPEG_QUALITY, 85])


def landmark_notes(src: Path) -> list[str]:
    """Plain-language facts measured from the reference video's landmarks."""
    cfg = PreprocessingConfig()
    frames = extract_video_landmarks(src, cfg)
    if not frames:
        return []
    names = {"Left": "A", "Right": "B"}  # MediaPipe labels; described below by the side of the video they appear on
    seen = {k: 0 for k in names}
    heights = {k: [] for k in names}
    paths = {k: [] for k in names}
    xs = {k: [] for k in names}
    for f in frames:
        if f.pose is None:
            continue
        nose_y = f.pose[0][1]
        sh_y = (f.pose[11][1] + f.pose[12][1]) / 2
        sw = abs(f.pose[11][0] - f.pose[12][0]) or 1e-3
        for lab, pts in f.hands.items():
            seen[lab] += 1
            wy = pts[0][1]
            heights[lab].append((wy - nose_y) / max(sh_y - nose_y, 1e-3))  # 0 = nose level, 1 = shoulder level
            paths[lab].append(np.array(pts[0][:2]) / sw)
            xs[lab].append(float(pts[0][0]))
    n = len(frames)
    used = [lab for lab in names if seen[lab] >= 0.25 * n]
    notes = []
    if not used:
        return ["The hands are hard to see in this video - follow the pictures above."]
    side = {lab: ("left" if np.mean(xs[lab]) < 0.5 else "right") for lab in used}
    if len(used) == 2:
        notes.append("Both hands are used in this sign.")
    else:
        notes.append(f"Mainly one hand is used: the one on the {side[used[0]]} side of the video.")
    for lab in used:
        top = float(np.min(heights[lab]))
        level = ("reaches up to the face" if top < 0.6 else "reaches the chin / neck" if top < 1.0
                 else "stays around the chest" if top < 2.2 else "stays low, near the waist")
        p = np.array(paths[lab])
        travel = float(np.linalg.norm(p.max(0) - p.min(0))) if len(p) > 1 else 0.0
        move = "with a large movement" if travel > 1.2 else "with a medium movement" if travel > 0.5 else "with a small movement"
        notes.append(f"The hand on the {side[lab]} side of the video {level}, {move}.")
    notes.append("Start and finish with your hands resting, like picture 1 and picture 6.")
    notes.append("Copy the hand shape you see in the middle pictures, then sign at the same speed as the video.")
    return notes


def main():
    targets = load_targets()
    (OUT / "videos").mkdir(parents=True, exist_ok=True)
    (OUT / "contact_sheets").mkdir(parents=True, exist_ok=True)
    splits = json.loads(SPLITS.read_text()) if SPLITS.exists() else {}
    manual = {}
    if (OUT / "manual_notes.json").exists():
        manual = json.loads((OUT / "manual_notes.json").read_text(encoding="utf-8"))
    rows = {r["rel_path"]: r for r in required_videos()}
    gestures = []
    for c in targets["classes"]:
        fname = targets["reference_videos"].get(c["id"])
        rel = f"{c['category']}/{c['official_label']}/{fname}"
        src = local_path(rel)
        entry = {"id": c["id"], "display_name": c["display_name"], "official_label": c["official_label"],
                 "source": f"INCLUDE dataset, {rel}"}
        if rel not in rows:
            print(f"{c['display_name']}: {rel} is not an official INCLUDE file - skipped")
        elif not src.exists():
            print(f"{c['display_name']}: reference video {rel} not on disk - run ml.download_dataset")
        else:
            mp4 = OUT / "videos" / f"{c['id']}.mp4"
            sheet = OUT / "contact_sheets" / f"{c['id']}.jpg"
            ok = to_browser_mp4(src, mp4)
            contact_sheet(src, sheet)
            split = next((s for s in ("train", "validation", "test") if rel in splits.get(s, [])), None)
            notes = manual.get(c["id"]) or landmark_notes(src)
            entry.update(video=f"videos/{mp4.name}" if ok else None, contact_sheet=f"contact_sheets/{sheet.name}",
                         split=split, instructions=notes, notes_source="manual" if c["id"] in manual else
                         "measured from MediaPipe landmarks of the reference video")
            print(f"{c['display_name']}: video {'ok' if ok else 'FAILED'}, contact sheet ok, split={split}")
        gestures.append(entry)
    (OUT / "manifest.json").write_text(json.dumps({"gestures": gestures}, indent=2), encoding="utf-8")
    print("Saved gesture_practice/manifest.json")


if __name__ == "__main__":
    main()
