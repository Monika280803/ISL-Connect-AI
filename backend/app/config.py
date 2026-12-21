"""Backend settings. Values can be overridden with environment variables (see .env.example)."""
from __future__ import annotations

import os
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
# make the shared `ml` package importable when uvicorn is started from backend/
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

MODEL_DIR = Path(os.getenv("ISL_MODEL_DIR", PROJECT_ROOT / "models" / "trained"))
REPORTS_DIR = PROJECT_ROOT / "reports"
PRACTICE_DIR = PROJECT_ROOT / "gesture_practice"
PROCESSED_DIR = PROJECT_ROOT / "processed_data"
DATASET_DIR = PROJECT_ROOT / "dataset"

FRONTEND_ORIGINS = [o.strip() for o in os.getenv(
    "ISL_FRONTEND_ORIGINS",
    "http://localhost:5173,http://127.0.0.1:5173,https://isl-connect-ai.vercel.app",
).split(",") if o.strip()]
FRONTEND_ORIGINS = [origin.rstrip("/") for origin in FRONTEND_ORIGINS]

MAX_FRAME_BYTES = int(os.getenv("ISL_MAX_FRAME_BYTES", 1_000_000))   # 1 MB per JPEG frame
MAX_SESSIONS = int(os.getenv("ISL_MAX_SESSIONS", 4))
LOCAL_CAMERA_FPS = float(os.getenv("ISL_LOCAL_CAMERA_FPS", 12))
