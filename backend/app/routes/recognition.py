"""
WS /ws/recognition - real-time recognition, one session per connection.

Client -> server
  binary : 12-byte little-endian header [uint32 frame_id][float64 timestamp_ms] + JPEG bytes
           (frame must be the UN-mirrored camera image)
  text   : {"type": "reset"} | {"type": "ping"} | {"type": "start_local"} | {"type": "stop_local"}

Server -> client
  {"type": "ready", ...}            once, after the session is created
  {"type": "result", ...}           one per processed frame (see schemas.RecognitionResult)
  {"type": "error", "message": ...} on bad input (the connection stays open)

Backpressure: only the NEWEST waiting frame is processed; older waiting frames are dropped
and counted. The browser also waits for a result before sending the next frame.
"""
from __future__ import annotations

import asyncio
import json
import logging
import struct
import uuid

import anyio
from fastapi import APIRouter, WebSocket, WebSocketDisconnect

from .. import config, state
from ..services.landmarks import decode_jpeg

router = APIRouter()
log = logging.getLogger("isl.ws")
HEADER = struct.Struct("<Id")


def parse_frame(data: bytes):
    if len(data) <= HEADER.size:
        raise ValueError("frame message too short")
    if len(data) > config.MAX_FRAME_BYTES + HEADER.size:
        raise ValueError(f"frame larger than {config.MAX_FRAME_BYTES} bytes")
    frame_id, ts = HEADER.unpack_from(data)
    if not (ts == ts) or ts < 0:  # NaN or negative
        raise ValueError("invalid timestamp")
    return frame_id, ts, decode_jpeg(data[HEADER.size:])


@router.websocket("/ws/recognition")
async def recognition_ws(ws: WebSocket):
    origin = ws.headers.get("origin", "").rstrip("/")
    if origin not in config.FRONTEND_ORIGINS:
        log.warning("Rejected WebSocket connection from untrusted origin %r", origin or None)
        await ws.close(code=1008, reason="Origin not allowed")
        return
    await ws.accept()
    sid = uuid.uuid4().hex[:8]
    try:
        session = await asyncio.to_thread(state.sessions.create, sid, state.model_service)
    except Exception as e:
        try:
            await ws.send_json({"type": "error", "message": str(e), "fatal": True})
            await ws.close()
        except (WebSocketDisconnect, OSError):
            log.info("client disconnected while reporting session initialization failure")
        return

    ms = state.model_service
    latest: dict = {"item": None}
    new_frame = asyncio.Event()
    mode = {"local": False}
    send_lock = asyncio.Lock()

    async def send(obj):
        async with send_lock:
            await ws.send_json(obj)

    async def receiver():
        while True:
            msg = await ws.receive()
            if msg["type"] == "websocket.disconnect":
                raise WebSocketDisconnect(msg.get("code", 1000))
            if msg.get("bytes") is not None:
                session.frames_received += 1
                if mode["local"]:
                    continue
                try:
                    item = await asyncio.to_thread(parse_frame, msg["bytes"])
                except ValueError as e:
                    await send({"type": "error", "message": str(e)})
                    continue
                if latest["item"] is not None:
                    session.frames_dropped += 1  # older unprocessed frame replaced by newer one
                latest["item"] = item
                new_frame.set()
            elif msg.get("text") is not None:
                try:
                    cmd = json.loads(msg["text"]).get("type")
                except Exception:
                    await send({"type": "error", "message": "invalid JSON command"})
                    continue
                if cmd == "reset":
                    session.reset()
                    await send({"type": "reset_done"})
                elif cmd == "ping":
                    await send({"type": "pong"})
                elif cmd == "start_local":
                    if not state.local_camera.active:
                        await send({"type": "error", "message": "local camera is not running"})
                    else:
                        mode["local"] = True
                        session.camera_mode = "local_opencv"
                        session.reset()
                elif cmd == "stop_local":
                    mode["local"] = False
                    session.camera_mode = "browser"
                    session.reset()
                else:
                    await send({"type": "error", "message": f"unknown command {cmd!r}"})

    async def processor():
        last_local = -1
        while True:
            if mode["local"]:
                await asyncio.sleep(1.0 / config.LOCAL_CAMERA_FPS)
                frame, ts, count = state.local_camera.latest()
                if frame is None or count == last_local:
                    continue
                last_local = count
                session.frames_received += 1
                result = await asyncio.to_thread(session.process_frame, frame, ts, count)
                await send(result)
                continue
            try:
                await asyncio.wait_for(new_frame.wait(), timeout=0.5)
            except asyncio.TimeoutError:
                continue
            new_frame.clear()
            item, latest["item"] = latest["item"], None
            if item is None:
                continue
            frame_id, ts, img = item
            result = await asyncio.to_thread(session.process_frame, img, ts, frame_id)
            await send(result)

    tasks: list[asyncio.Task] = []
    try:
        try:
            await ws.send_json({"type": "ready", "session_id": sid, "model_loaded": ms.loaded,
                                "model_error": ms.error, "classes": ms.display_names,
                                "sequence_length": ms.pcfg.sequence_length,
                                "window_ms": ms.pcfg.window_seconds * 1000,
                                "threshold": ms.rcfg.confidence_threshold})
        except (WebSocketDisconnect, OSError):
            log.info("session %s disconnected during initialization", sid)
            return

        tasks = [asyncio.create_task(receiver()), asyncio.create_task(processor())]
        done, pending = await asyncio.wait(tasks, return_when=asyncio.FIRST_EXCEPTION)
        for t in done:
            exc = t.exception()
            if isinstance(exc, (WebSocketDisconnect, OSError)):
                log.info("session %s disconnected", sid)
            elif exc:
                log.exception("session %s failed", sid, exc_info=exc)
    finally:
        with anyio.CancelScope(shield=True):
            for t in tasks:
                t.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
            await asyncio.to_thread(state.sessions.remove, sid)
            log.info("session %s closed", sid)
