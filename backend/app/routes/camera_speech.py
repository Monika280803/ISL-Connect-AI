"""Optional local OpenCV camera fallback + optional offline (pyttsx3) speech."""
import asyncio

from fastapi import APIRouter, HTTPException
from fastapi.responses import StreamingResponse

from .. import config, state
from ..schemas import SpeakRequest

router = APIRouter()


@router.post("/api/camera/local/start")
async def local_start(index: int = 0):
    return await asyncio.to_thread(state.local_camera.start, index)


@router.post("/api/camera/local/stop")
async def local_stop():
    return await asyncio.to_thread(state.local_camera.stop)


@router.get("/api/camera/local/status")
def local_status():
    return state.local_camera.status()


@router.get("/api/camera/local/stream")
async def local_stream():
    if not state.local_camera.active:
        raise HTTPException(409, "local camera is not running")

    async def gen():
        interval = 1.0 / max(1.0, config.LOCAL_CAMERA_FPS * 2)
        while state.local_camera.active:
            jpg = await asyncio.to_thread(state.local_camera.latest_jpeg)
            if jpg:
                yield b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + jpg + b"\r\n"
            await asyncio.sleep(interval)

    return StreamingResponse(gen(), media_type="multipart/x-mixed-replace; boundary=frame")


@router.get("/api/speech/status")
async def speech_status():
    ok = await asyncio.to_thread(state.offline_speech.available)
    return {"available": ok, "error": state.offline_speech.error}


@router.post("/api/speech/speak")
async def speak(req: SpeakRequest):
    ok = await asyncio.to_thread(state.offline_speech.speak, req.text, req.rate)
    if not ok:
        raise HTTPException(503, state.offline_speech.error or "offline speech not available")
    return {"speaking": True}
