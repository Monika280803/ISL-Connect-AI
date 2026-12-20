"""
ISL Connect AI - FastAPI backend.

Start (from the backend folder):
    Windows: ..\\.venv\\Scripts\\python.exe -m uvicorn app.main:app --host 127.0.0.1 --port 8000
    Linux  : ../.venv/bin/python -m uvicorn app.main:app --host 127.0.0.1 --port 8000
Listens on 127.0.0.1 only: camera frames never leave this computer.
"""
from __future__ import annotations

import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

from . import config, state  # config first: puts the project root on sys.path
from .routes import camera_speech, gestures, health, performance, recognition

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")


@asynccontextmanager
async def lifespan(app: FastAPI):
    state.model_service.load()  # once; failures are reported, never hidden
    yield
    state.local_camera.stop()


app = FastAPI(title="ISL Connect AI", version="1.0.0", lifespan=lifespan)
app.add_middleware(CORSMiddleware, allow_origins=config.FRONTEND_ORIGINS, allow_credentials=False,
                   allow_methods=["GET", "POST"], allow_headers=["*"])
for r in (health.router, gestures.router, performance.router, camera_speech.router, recognition.router):
    app.include_router(r)

config.PRACTICE_DIR.mkdir(exist_ok=True)
# reference videos + contact sheets for Learn Signs (only this folder is exposed)
app.mount("/media", StaticFiles(directory=config.PRACTICE_DIR), name="media")


@app.get("/")
def root():
    return {"app": "ISL Connect AI backend", "docs": "/docs", "health": "/api/health"}
