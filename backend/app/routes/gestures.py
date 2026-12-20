"""Supported gestures + reference material (from gesture_practice/manifest.json)."""
import json

from fastapi import APIRouter

from .. import config, state
from ..schemas import GestureInfo

router = APIRouter()


def _labels():
    if state.model_service.labels:
        return state.model_service.labels
    p = config.PROCESSED_DIR / "labels.json"
    if p.exists():
        return json.loads(p.read_text(encoding="utf-8"))["classes"]
    return []


@router.get("/api/gestures", response_model=list[GestureInfo])
def gestures():
    manifest = {}
    mp = config.PRACTICE_DIR / "manifest.json"
    if mp.exists():
        manifest = {g["id"]: g for g in json.loads(mp.read_text(encoding="utf-8"))["gestures"]}
    out = []
    for c in _labels():
        ref = manifest.get(c["id"], {})
        out.append(GestureInfo(
            id=c["id"], official_label=c["official_label"], display_name=c["display_name"],
            class_index=c["index"],
            reference_video=f"/media/{ref['video']}" if ref.get("video") else None,
            contact_sheet=f"/media/{ref['contact_sheet']}" if ref.get("contact_sheet") else None,
            instructions=ref.get("instructions", []), reference_split=ref.get("split"),
            source=ref.get("source"),
        ))
    return out
