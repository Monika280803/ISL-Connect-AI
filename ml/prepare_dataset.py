"""
Build the dataset manifest, check integrity, detect duplicates and create a reproducible split.

    .venv\\Scripts\\python.exe -m ml.prepare_dataset            (default strategy: official_test)

Split strategies
  official_test (default)  keep the INCLUDE authors' official TEST videos untouched; validation =
                           official validation + seeded random training videos until each class has
                           --val-per-class videos. Reference (Learn Signs) videos stay in training.
  stratified               fresh 70/15/15 stratified split with --seed.

INCLUDE publishes no signer IDs, so signer-independent splitting cannot be verified (disclosed in
reports/dataset_summary.json).

Outputs: dataset/manifests/manifest.csv, dataset/manifests/split_manifest.json,
         processed_data/labels.json, reports/dataset_summary.json
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import cv2  # noqa: E402
import pandas as pd  # noqa: E402

from ml.dataset_loader import DATASET, META, load_targets, local_path, required_videos  # noqa: E402
from ml.landmarks import video_info  # noqa: E402

PROCESSED = PROJECT_ROOT / "processed_data"
REPORTS = PROJECT_ROOT / "reports"
NEAR_DUP_HAMMING = 2      # max differing bits (of 64) in EVERY sampled frame
NEAR_DUP_FRAME_DIFF = 2   # and frame counts within 2 frames
NEAR_DUP_MAX_FRACTION = 0.05  # if more videos than this are flagged, the check is not trusted (report only)


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def dhash_frames(path: Path, positions=(0.25, 0.5, 0.75)) -> list[int]:
    """64-bit difference hashes of a few frames - used to find near-duplicate videos."""
    cap = cv2.VideoCapture(str(path))
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    out = []
    for p in positions:
        cap.set(cv2.CAP_PROP_POS_FRAMES, max(0, int(n * p)))
        ok, fr = cap.read()
        if not ok:
            continue
        g = cv2.resize(cv2.cvtColor(fr, cv2.COLOR_BGR2GRAY), (9, 8), interpolation=cv2.INTER_AREA)
        bits = (g[:, 1:] > g[:, :-1]).flatten()
        out.append(int("".join("1" if b else "0" for b in bits), 2))
    cap.release()
    return out


def hamming(a: int, b: int) -> int:
    return bin(a ^ b).count("1")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--strategy", choices=["official_test", "stratified"], default="official_test")
    ap.add_argument("--val-per-class", type=int, default=3)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    rng = np.random.default_rng(args.seed)

    targets = load_targets()
    classes = targets["classes"]
    cls_by_id = {c["id"]: c for c in classes}
    refs = {cid: fname for cid, fname in targets["reference_videos"].items()}
    rows = required_videos()
    print(f"Official INCLUDE videos for {len(classes)} signs: {len(rows)}")

    records = []
    for i, r in enumerate(rows, 1):
        p = local_path(r["rel_path"])
        rec = {"video_path": str(Path("dataset/raw") / r["rel_path"]), "rel_path": r["rel_path"],
               "file": Path(r["rel_path"]).name, "class_id": r["class_id"],
               "class_index": [c["id"] for c in classes].index(r["class_id"]),
               "official_label": cls_by_id[r["class_id"]]["official_label"],
               "display_name": cls_by_id[r["class_id"]]["display_name"],
               "signer_id": "not provided by dataset", "source": "INCLUDE (Zenodo 4010759)",
               "official_split": r["official_split"],
               "is_reference_video": refs.get(r["class_id"]) == Path(r["rel_path"]).name}
        if not p.exists():
            rec.update(integrity="missing")
        else:
            info = video_info(p)
            rec.update(bytes=p.stat().st_size, fps=info.get("fps"), frame_count=info.get("frame_count"),
                       duration_s=info.get("duration_s"), width=info.get("width"), height=info.get("height"),
                       sha256=file_sha256(p))
            ok = info.get("readable") and (info.get("frame_count") or 0) > 5
            rec["integrity"] = "ok" if ok else "unreadable"
            if ok:
                rec["_dhash"] = dhash_frames(p)
        if i % 10 == 0 or i == len(rows):
            print(f"  checked {i}/{len(rows)} videos", flush=True)
        records.append(rec)
    pass

    ok_recs = [r for r in records if r["integrity"] == "ok"]
    # exact duplicates
    by_hash = defaultdict(list)
    for r in ok_recs:
        by_hash[r["sha256"]].append(r)
    exact_dups = [[x["rel_path"] for x in g] for g in by_hash.values() if len(g) > 1]
    for g in by_hash.values():
        for dup in g[1:]:
            dup["integrity"] = "duplicate_of:" + g[0]["rel_path"]
    ok_recs = [r for r in records if r["integrity"] == "ok"]

    # near duplicates (same scene & pose at the same moments)
    near = []
    for i in range(len(ok_recs)):
        for j in range(i + 1, len(ok_recs)):
            a, b = ok_recs[i]["_dhash"], ok_recs[j]["_dhash"]
            same_len = abs((ok_recs[i]["frame_count"] or 0) - (ok_recs[j]["frame_count"] or 0)) <= NEAR_DUP_FRAME_DIFF
            if a and b and len(a) == len(b) and same_len:
                dists = [hamming(x, y) for x, y in zip(a, b)]
                if max(dists) <= NEAR_DUP_HAMMING:
                    near.append((ok_recs[i], ok_recs[j], float(np.mean(dists))))
    flagged = {r["rel_path"] for a, b, _ in near for r in (a, b)}
    near_dup_trusted = len(flagged) <= NEAR_DUP_MAX_FRACTION * max(1, len(ok_recs))

    # ---- split
    if args.strategy == "official_test":
        for r in ok_recs:
            r["split"] = r["official_split"]
        for c in classes:
            val = [r for r in ok_recs if r["class_id"] == c["id"] and r["split"] == "validation"]
            pool = [r for r in ok_recs if r["class_id"] == c["id"] and r["split"] == "train" and not r["is_reference_video"]]
            need = max(0, args.val_per_class - len(val))
            for idx in rng.permutation(len(pool))[:need]:
                pool[idx]["split"] = "validation"
    else:
        from sklearn.model_selection import train_test_split
        idx = np.arange(len(ok_recs))
        y = [r["class_id"] for r in ok_recs]
        tr, rest = train_test_split(idx, test_size=0.30, stratify=y, random_state=args.seed)
        va, te = train_test_split(rest, test_size=0.50, stratify=[y[i] for i in rest], random_state=args.seed)
        for s, ids in (("train", tr), ("validation", va), ("test", te)):
            for i in ids:
                ok_recs[i]["split"] = s

    # near-duplicates across splits: keep both in the same split (prefer the training split)
    leak_fixes = []
    order = {"train": 0, "validation": 1, "test": 2}
    for a, b, d in (near if near_dup_trusted else []):
        if a["split"] != b["split"]:
            keep = min(a["split"], b["split"], key=order.get)
            moved = b if a["split"] == keep else a
            leak_fixes.append({"pair": [a["rel_path"], b["rel_path"]], "hamming": d,
                               "moved": moved["rel_path"], "from": moved["split"], "to": keep})
            moved["split"] = keep

    for r in records:
        r.setdefault("split", "excluded")
        r.pop("_dhash", None)

    DATASET.joinpath("manifests").mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(records)
    df.to_csv(DATASET / "manifests" / "manifest.csv", index=False)
    split_manifest = {s: sorted(r["rel_path"] for r in records if r["split"] == s) for s in ("train", "validation", "test")}
    (DATASET / "manifests" / "split_manifest.json").write_text(json.dumps(
        {"strategy": args.strategy, "seed": args.seed, "val_per_class": args.val_per_class, **split_manifest},
        indent=2), encoding="utf-8")

    PROCESSED.mkdir(exist_ok=True)
    labels = {"dataset": "INCLUDE", "classes": [
        {"index": i, "id": c["id"], "official_label": c["official_label"], "category": c["category"],
         "display_name": c["display_name"]} for i, c in enumerate(classes)]}
    (PROCESSED / "labels.json").write_text(json.dumps(labels, indent=2), encoding="utf-8")

    ok_df = df[df["split"].isin(["train", "validation", "test"])]
    per_class = {c["display_name"]: {s: int(((ok_df.class_id == c["id"]) & (ok_df.split == s)).sum())
                                     for s in ("train", "validation", "test")} for c in classes}
    src = json.loads((META / "dataset_source.json").read_text(encoding="utf-8"))
    zen = META / "zenodo_record_4010759.json"
    license_txt = None
    if zen.exists():
        lic = json.loads(zen.read_text(encoding="utf-8")).get("metadata", {}).get("license")
        license_txt = lic.get("id") if isinstance(lic, dict) else lic
    summary = {
        "created": datetime.now().isoformat(timespec="seconds"),
        "dataset": src["name"], "dataset_short": "INCLUDE (AI4Bharat)", "citation": src["citation"],
        "license": license_txt or "see Zenodo record 4010759",
        "classes": [c["display_name"] for c in classes],
        "official_videos_for_classes": len(records),
        "total_videos": int(len(ok_df)),
        "missing_videos": [r["rel_path"] for r in records if r["integrity"] == "missing"],
        "unreadable_videos": [r["rel_path"] for r in records if r["integrity"] == "unreadable"],
        "exact_duplicates": exact_dups,
        "near_duplicate_pairs": [[a["rel_path"], b["rel_path"], round(d, 2)] for a, b, d in near],
        "near_duplicate_leak_fixes": leak_fixes,
        "near_duplicate_check_trusted": near_dup_trusted,
        "split_strategy": args.strategy, "seed": args.seed,
        "split_counts": {s: int((ok_df.split == s).sum()) for s in ("train", "validation", "test")},
        "per_class": per_class,
        "num_signers": None,
        "signer_note": "INCLUDE does not publish signer IDs, so signer overlap between splits cannot be ruled out; "
                       "test accuracy may overestimate performance on completely new people.",
        "duration_seconds": {
            "min": float(ok_df.duration_s.min()) if len(ok_df) else None,
            "median": float(ok_df.duration_s.median()) if len(ok_df) else None,
            "max": float(ok_df.duration_s.max()) if len(ok_df) else None},
        "resolutions": dict(Counter(f"{int(w)}x{int(h)}" for w, h in zip(ok_df.width, ok_df.height))) if len(ok_df) else {},
        "note_on_size": "INCLUDE contains 21 videos per sign for these 5 signs; 100-200 per class is not available "
                        "in this dataset. No videos were duplicated or synthesised to inflate the count.",
    }
    REPORTS.mkdir(exist_ok=True)
    (REPORTS / "dataset_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print(f"Videos OK: {len(ok_df)} | missing: {len(summary['missing_videos'])} | unreadable: "
          f"{len(summary['unreadable_videos'])} | exact duplicates: {len(exact_dups)} | near-duplicate pairs: {len(near)}")
    print(f"Split ({args.strategy}, seed {args.seed}): {summary['split_counts']}")
    print(pd.DataFrame(per_class).T.to_string())
    if not near_dup_trusted:
        print(f"WARNING: {len(flagged)} videos look alike by frame hash - too many to trust (same room/background?). "
              "No videos were moved; review reports/dataset_summary.json manually.")
    if leak_fixes:
        print(f"Moved {len(leak_fixes)} near-duplicate videos so pairs share a split")
    if summary["missing_videos"]:
        print("Some videos are missing - run python -m ml.download_dataset first for the full dataset.")
    print("Next: python -m ml.extract_features")


if __name__ == "__main__":
    main()
