from fastapi import APIRouter

from .. import state
from ..schemas import HealthResponse
from ..services.landmarks import models_present

router = APIRouter()


@router.get("/api/health", response_model=HealthResponse)
def health():
    ms = state.model_service
    return HealthResponse(
        status="ok",
        model_loaded=ms.loaded,
        model_error=ms.error,
        num_classes=len(ms.labels),
        mediapipe_models_present=models_present(),
        active_sessions=state.sessions.count,
        local_camera_active=state.local_camera.active,
        speech_fallback_available=bool(state.offline_speech._available),
    )
