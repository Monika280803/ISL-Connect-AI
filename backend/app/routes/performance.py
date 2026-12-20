"""Model information and SAVED evaluation reports (nothing here is computed or invented on the fly)."""
import json
from pathlib import Path

from fastapi import APIRouter, HTTPException
from fastapi.responses import FileResponse

from .. import config, state
from ..schemas import ModelInfo

router = APIRouter()

DOWNLOADABLE = {
    "evaluation.json", "classification_report.csv", "confusion_matrix.png", "confusion_matrix.json",
    "training_history.json", "accuracy_curve.png", "loss_curve.png", "dataset_summary.json",
    "reference_video_results.csv", "calibration.json", "model_comparison.json", "per_class_metrics.png",
    "test_results.json",
}


def _read(name: str):
    p: Path = config.REPORTS_DIR / name
    if not p.exists():
        return None
    return json.loads(p.read_text(encoding="utf-8"))


@router.get("/api/model/info", response_model=ModelInfo)
def model_info():
    return ModelInfo(**state.model_service.info())


@router.get("/api/model/performance")
def performance():
    ev = _read("evaluation.json")
    if ev is not None:
        ev = {k: v for k, v in ev.items() if k != "per_video_predictions"}
    return {
        "evaluation": ev,
        "dataset_summary": _read("dataset_summary.json"),
        "calibration": _read("calibration.json"),
        "model_comparison": _read("model_comparison.json"),
        "test_results": _read("test_results.json"),
        "reference_videos": _reference_rows(),
    }


def _reference_rows():
    p = config.REPORTS_DIR / "reference_video_results.csv"
    if not p.exists():
        return None
    import csv
    with open(p, encoding="utf-8") as f:
        return list(csv.DictReader(f))


@router.get("/api/model/history")
def history():
    h = _read("training_history.json")
    if h is None:
        raise HTTPException(404, "training_history.json not found - model has not been trained yet")
    return h


@router.get("/api/model/confusion-matrix")
def confusion():
    c = _read("confusion_matrix.json")
    if c is None:
        raise HTTPException(404, "confusion matrix not found - run ml.evaluate_model")
    return c


@router.get("/api/reports/{name}")
def download_report(name: str):
    if name not in DOWNLOADABLE:
        raise HTTPException(404, "unknown report")
    p = config.REPORTS_DIR / name
    if not p.exists():
        raise HTTPException(404, "report not generated yet")
    return FileResponse(p, filename=name)
