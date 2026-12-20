"""Pydantic response/request schemas."""
from __future__ import annotations

from typing import Any, Optional

from pydantic import BaseModel, Field


class HealthResponse(BaseModel):
    status: str
    model_loaded: bool
    model_error: Optional[str] = None
    num_classes: int = 0
    mediapipe_models_present: bool
    active_sessions: int
    local_camera_active: bool
    speech_fallback_available: bool


class GestureInfo(BaseModel):
    id: str
    official_label: str
    display_name: str
    class_index: int
    reference_video: Optional[str] = None
    contact_sheet: Optional[str] = None
    instructions: list[str] = []
    reference_split: Optional[str] = None
    source: Optional[str] = None


class ModelInfo(BaseModel):
    loaded: bool
    error: Optional[str] = None
    input_shape: Optional[list] = None
    output_shape: Optional[list] = None
    classes: list[str] = []
    preprocessing: Optional[dict] = None
    recognizer: Optional[dict] = None
    training_config: Optional[dict] = None


class SpeakRequest(BaseModel):
    text: str = Field(min_length=1, max_length=500)
    rate: Optional[int] = Field(default=None, ge=50, le=400)


class TopPrediction(BaseModel):
    label: str
    confidence: float


class HandOut(BaseModel):
    mediapipe_label: str
    slot: str
    points: list[list[float]]   # [[x, y], ...] normalised to the un-mirrored image


class RecognitionResult(BaseModel):
    type: str = "result"
    frame_id: int
    timestamp_ms: float
    camera_mode: str
    hands_detected: int
    pose_detected: bool
    hands: list[HandOut] = []
    pose: Optional[list[list[float]]] = None   # [[x, y, visibility], ...]
    buffer_frames: int
    buffer_span_ms: float
    window_ms: float
    expected_sequence_length: int
    ran_model: bool
    raw_prediction: Optional[str] = None
    confidence: float = 0.0
    top3: list[TopPrediction] = []
    threshold: float = 0.0
    stability: int = 0
    stability_required: int = 0
    accepted_gesture: Optional[str] = None
    rejection_reason: Optional[str] = None
    inference_ms: float = 0.0
    processing_ms: float = 0.0
    frames_received: int = 0
    frames_processed: int = 0
    frames_dropped: int = 0
    processing_fps: float = 0.0
    model_loaded: bool = False
    error: Optional[str] = None
    extra: dict[str, Any] = {}
