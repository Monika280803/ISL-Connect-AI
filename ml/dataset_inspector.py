"""Print a readable summary of the dataset state (what is on disk, splits, feature files).

    .venv\\Scripts\\python.exe -m ml.dataset_inspector
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from ml.dataset_loader import load_targets, local_path, required_videos  # noqa: E402


def main():
    rows = required_videos()
    print(f"Target signs: {[c['display_name'] for c in load_targets()['classes']]}")
    by_class = {}
    for r in rows:
        d = by_class.setdefault(r["class_id"], {"official": 0, "on_disk": 0})
        d["official"] += 1
        d["on_disk"] += local_path(r["rel_path"]).exists()
    for k, v in by_class.items():
        print(f"  {k:<13} official videos {v['official']:>3}   on disk {v['on_disk']:>3}")
    sm = PROJECT_ROOT / "dataset" / "manifests" / "split_manifest.json"
    if sm.exists():
        s = json.loads(sm.read_text())
        print(f"Split ({s['strategy']}): train {len(s['train'])}, validation {len(s['validation'])}, test {len(s['test'])}")
    else:
        print("No split yet - run python -m ml.prepare_dataset")
    for split in ("train", "validation", "test"):
        n = len(list((PROJECT_ROOT / "processed_data" / split).glob("*.npz")))
        print(f"Feature files in processed_data/{split}: {n}")
    m = PROJECT_ROOT / "models" / "trained" / "isl_model.keras"
    print(f"Trained model: {'present' if m.exists() else 'not trained yet'}")


if __name__ == "__main__":
    main()
