"""Process-wide singletons (created once in main.py lifespan)."""
from __future__ import annotations

from . import config
from .services.camera import LocalCamera
from .services.inference import ModelService
from .services.session_manager import SessionManager
from .services.speech import OfflineSpeech

model_service = ModelService(config.MODEL_DIR)
sessions = SessionManager(config.MAX_SESSIONS)
local_camera = LocalCamera()
offline_speech = OfflineSpeech()
