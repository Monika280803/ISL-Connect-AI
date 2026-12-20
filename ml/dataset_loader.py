"""Knows the target classes and the official INCLUDE file lists; finds videos on disk."""
from __future__ import annotations

import json
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATASET = PROJECT_ROOT / "dataset"
RAW = DATASET / "raw"
META = DATASET / "metadata"
VIDEO_EXT = {".mov", ".mp4", ".avi", ".mkv", ".m4v"}


def load_targets() -> dict:
    return json.loads((META / "target_classes.json").read_text(encoding="utf-8"))


def official_split_lists() -> dict:
    """{'train': [...], 'validation': [...], 'test': [...]} of 'Category/NN. label/FILE.MOV' paths."""
    out = {}
    for split, fname in (("train", "include_train.txt"), ("validation", "include_val.txt"),
                         ("test", "include_test.txt")):
        lines = (META / "include_official" / fname).read_text(encoding="utf-8").splitlines()
        out[split] = sorted({l.strip().replace("\\", "/") for l in lines if l.strip()})
    return out


def required_videos() -> list[dict]:
    """Every official INCLUDE video of the target classes, with its official split."""
    targets = load_targets()["classes"]
    splits = official_split_lists()
    rows = []
    seen = set()
    for c in targets:
        prefix = f"{c['category']}/{c['official_label']}/"
        for split, paths in splits.items():
            for p in paths:
                if p.startswith(prefix) and p not in seen:
                    seen.add(p)
                    rows.append({"rel_path": p, "class_id": c["id"], "official_split": split})
    return rows


def local_path(rel_path: str) -> Path:
    return RAW / rel_path


def normalise(p: str) -> str:
    return p.replace("\\", "/").strip("/").lower()
