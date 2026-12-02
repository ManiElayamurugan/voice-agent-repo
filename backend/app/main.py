"""LinguaBridge local POC service.

WebSocket protocol (ws://127.0.0.1:8765/ws)

Client -> server
  text   {"type": "config", "target": "en"|"ta"|"hi", "source": "auto"|"en"|"ta"|"hi",
          "latency": "balanced"|"low",          low = translate while speaking (short chunks)
          "voice": "auto"|"male"|"female",      auto = match the speaker's gender
          "own_voice": false}                   experimental: re-voice as the speaker
  binary raw PCM16 little-endian, mono, 16 kHz (any frame size)
  text   {"type": "flush"}   finish the phrase in progress (pause/stop)
  text   {"type": "ping"}

Server -> client
  {"type": "ready", "engine": {...}}
  {"type": "config_ok", "target": "...", "source": "...", "voice": "..."}
  {"type": "segment", "id": n, "duration_ms": ms, "queue": q}
  {"type": "caption", "id": n, "original": "...", "translated": "...",          (stage 1)
   "source_lang": "en", "target_lang": "ta", "gender": "male", "f0_hz": 112.0,
   "timings_ms": {...}, "latency_ms": ms}
  {"type": "audio", "id": n, "audio": "<base64 WAV>", "voice": "...",           (stage 2)
   "gender": "male", "tts_ms": ms, "latency_ms": ms, "part": k, "final": bool}
     (own-voice mode sends a phrase in several parts; play them in order)
  {"type": "dropped", "id": n, "reason": "backlog"}
  {"type": "error", "message": "..."}

Audio is processed in memory only and never written to disk.
"""
from __future__ import annotations

import asyncio
import base64
import json
import logging
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from dataclasses import asdict

import numpy as np
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, HTMLResponse
from starlette.concurrency import run_in_threadpool

from . import config
from .languages import CATALOG
from .pipeline import VOICE_MODES, Engine
from .clone import SpeakerTracker, split_for_streaming
from .segmenter import Segmenter
from .stt import LanguageTracker

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
log = logging.getLogger("linguabridge")

engine = Engine()
text_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="stt-mt")
tts_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="tts")
SAMPLES_DIR = config.BASE_DIR / "samples"


@asynccontextmanager
async def lifespan(_: FastAPI):
    await run_in_threadpool(engine.load)
    log.info("LinguaBridge ready on ws://%s:%d/ws", config.HOST, config.PORT)
    yield
    text_executor.shutdown(wait=False, cancel_futures=True)
    tts_executor.shutdown(wait=False, cancel_futures=True)


app = FastAPI(title="LinguaBridge POC", version="1.0", lifespan=lifespan)


def _origin_allowed(origin: str | None) -> bool:
    # Browser pages on arbitrary websites must not be able to drive this
    # service; only the extension (and local tools without an Origin) may.
    if origin is None:
        return True
    return origin.startswith("chrome-extension://") or origin.startswith(
        ("http://127.0.0.1", "http://localhost")
    )


@app.get("/health")
async def health() -> dict:
    return {"status": "ok" if engine.ready else "loading", **engine.describe()}


@app.get("/languages")
async def languages() -> dict:
    return {"languages": [lang.as_dict() for lang in CATALOG]}


@app.get("/demo", response_class=HTMLResponse)
async def demo() -> str:
    """A page that plays English sample speech — handy for testing tab capture
    without joining a real meeting."""
    clips = sorted(p.name for p in SAMPLES_DIR.glob("*.wav")) if SAMPLES_DIR.exists() else []
    items = "".join(
        f'<li><p>{c}</p><audio controls src="/samples/{c}"></audio></li>' for c in clips
    ) or "<li>No samples yet. Run <code>python scripts/make_samples.py</code>.</li>"
    return f"""<!doctype html><html><head><meta charset="utf-8">
<title>LinguaBridge demo audio</title>
<style>body{{font-family:system-ui;max-width:720px;margin:40px auto;padding:0 16px}}
li{{margin:16px 0;list-style:none}}audio{{width:100%}}</style></head><body>
<h1>LinguaBridge demo audio</h1>
<p>Open the LinguaBridge popup on this tab, click <b>Start translation</b>, then press play.</p>
<ul>{items}</ul></body></html>"""


@app.get("/samples/{name}")
async def sample(name: str):
    path = (SAMPLES_DIR / name).resolve()
    if path.parent != SAMPLES_DIR.resolve() or not path.exists():
        return HTMLResponse("not found", status_code=404)
    return FileResponse(path, media_type="audio/wav")


class Session:
    def __init__(self, ws: WebSocket) -> None:
        self.ws = ws
        self.target = "ta"
        self.source = "auto"
        self.latency = "balanced"
        self.languages = LanguageTracker()
        self.voice_mode = "auto"
        self.last_gender = "male"
        self.own_voice = False             # experimental: re-voice as the speaker
        self.speakers = SpeakerTracker()
        self.speaker_no = 0
        self.segmenter = Segmenter(**config.LATENCY_PROFILES[self.latency])
        self.queue: asyncio.Queue = asyncio.Queue()       # phrases waiting for stage 1
        self.tts_queue: asyncio.Queue = asyncio.Queue()   # captions waiting for stage 2
        self.next_id = 0
        self.send_lock = asyncio.Lock()

    async def send(self, msg: dict) -> None:
        async with self.send_lock:
            await self.ws.send_text(json.dumps(msg, ensure_ascii=False))

    async def enqueue(self, audio: np.ndarray) -> None:
        self.next_id += 1
        seg_id = self.next_id
        # Bound latency: if processing falls behind, drop the oldest phrases.
        while self.queue.qsize() >= config.MAX_QUEUE:
            old_id, *_ = self.queue.get_nowait()
            await self.send({"type": "dropped", "id": old_id, "reason": "backlog"})
        self.queue.put_nowait((seg_id, audio, time.perf_counter()))
        await self.send({
            "type": "segment", "id": seg_id,
            "duration_ms": round(audio.size / config.SAMPLE_RATE * 1000),
            "queue": self.queue.qsize(),
        })

    async def text_worker(self) -> None:
        """Stage 1: gender + STT + translation, then send subtitles immediately."""
        loop = asyncio.get_running_loop()
        while True:
            seg_id, audio, t_enq = await self.queue.get()
            try:
                result = await loop.run_in_executor(
                    text_executor, engine.text, audio, self.source, self.target,
                    self.voice_mode, self.last_gender, self.languages)
            except Exception as exc:  # keep the session alive on per-phrase errors
                log.exception("Text stage failed")
                await self.send({"type": "error", "id": seg_id, "message": str(exc)})
                continue
            if result is None:
                await self.send({"type": "empty", "id": seg_id})
                continue
            if result.detected_gender:
                self.last_gender = result.detected_gender
            msg = {"type": "caption", "id": seg_id, **asdict(result),
                   "latency_ms": round((time.perf_counter() - t_enq) * 1000)}
            speaker_se = None
            if self.own_voice and engine.cloner:
                se = await loop.run_in_executor(text_executor, engine.embed_speaker, audio)
                speaker_se, self.speaker_no, sim = self.speakers.update(se)
                speaker_se = speaker_se.clone()
                msg.update(speaker=self.speaker_no, speaker_similarity=round(sim, 3))
            await self.send(msg)
            if result.translated and not result.skipped_translation:
                self.tts_queue.put_nowait((seg_id, result, t_enq, speaker_se))

    async def tts_worker(self) -> None:
        """Stage 2: synthesise the translation in the voice matching the speaker."""
        loop = asyncio.get_running_loop()
        while True:
            seg_id, result, t_enq, speaker_se = await self.tts_queue.get()
            if result.target_lang != self.target:  # language switched meanwhile
                continue
            if speaker_se is not None:
                await self.speak_as_speaker(seg_id, result, t_enq, speaker_se)
                continue
            try:
                wav, voice, tts_ms, rate = await loop.run_in_executor(
                    tts_executor, engine.speak, result.translated, result.target_lang, result.gender,
                    result.duration_s)
            except Exception as exc:
                log.exception("TTS stage failed")
                await self.send({"type": "error", "id": seg_id, "message": str(exc)})
                continue
            latency = round((time.perf_counter() - t_enq) * 1000)
            log.info("#%d %s->%s %s(%s Hz) | %s tts=%d x%.2f | total %d ms | %s",
                     seg_id, result.source_lang, result.target_lang, result.gender, result.f0_hz,
                     result.timings_ms, tts_ms, rate, latency, result.translated[:50])
            await self.send({
                "type": "audio", "id": seg_id, "voice": voice, "gender": result.gender,
                "audio": base64.b64encode(wav).decode() if wav else "",
                "tts_ms": tts_ms, "latency_ms": latency, "part": 0, "final": True,
                "speaking_rate": round(rate, 2),
            })

    async def speak_as_speaker(self, seg_id: int, result, t_enq: float, speaker_se) -> None:
        """Own-voice mode: TTS, then convert to the speaker's timbre piece by piece
        so the first part can start playing while the rest is converted."""
        loop = asyncio.get_running_loop()
        try:
            audio, sr, src_se, voice, tts_ms = await loop.run_in_executor(
                tts_executor, engine.render, result.translated, result.target_lang, result.gender,
                result.duration_s)
            if src_se is None:
                return
            pieces = split_for_streaming(audio, sr)
            for k, piece in enumerate(pieces):
                wav, conv_ms = await loop.run_in_executor(
                    tts_executor, engine.convert_piece, piece, sr, src_se, speaker_se)
                latency = round((time.perf_counter() - t_enq) * 1000)
                if k == 0:
                    log.info("#%d %s->%s own-voice speaker %d | %s tts=%d conv=%d | first audio %d ms | %s",
                             seg_id, result.source_lang, result.target_lang, self.speaker_no,
                             result.timings_ms, tts_ms, conv_ms, latency, result.translated[:50])
                await self.send({
                    "type": "audio", "id": seg_id, "voice": f"{voice}>{engine.cloner.name}",
                    "gender": result.gender, "audio": base64.b64encode(wav).decode(),
                    "tts_ms": tts_ms, "convert_ms": conv_ms, "latency_ms": latency,
                    "part": k, "final": k == len(pieces) - 1,
                })
        except Exception as exc:
            log.exception("Own-voice stage failed")
            await self.send({"type": "error", "id": seg_id, "message": str(exc)})


@app.websocket("/ws")
async def ws_endpoint(ws: WebSocket) -> None:
    if not _origin_allowed(ws.headers.get("origin")):
        await ws.close(code=1008)
        return
    await ws.accept()
    session = Session(ws)
    workers = [asyncio.create_task(session.text_worker()),
               asyncio.create_task(session.tts_worker())]
    await session.send({"type": "ready", "engine": engine.describe()})
    try:
        while True:
            msg = await ws.receive()
            if msg["type"] == "websocket.disconnect":
                break
            if msg.get("bytes") is not None:
                pcm = np.frombuffer(msg["bytes"], dtype="<i2").astype(np.float32) / 32768.0
                for seg in session.segmenter.push(pcm):
                    await session.enqueue(seg)
            elif msg.get("text") is not None:
                data = json.loads(msg["text"])
                kind = data.get("type")
                if kind == "config":
                    target = data.get("target", session.target)
                    if target not in config.TARGET_LANGUAGES:
                        await session.send({"type": "error", "message": f"Unsupported target {target}"})
                        continue
                    session.target = target
                    source = data.get("source", session.source) or "auto"
                    session.source = source if source in config.SOURCE_LANGUAGES else "auto"
                    latency = data.get("latency", session.latency)
                    if latency in config.LATENCY_PROFILES and latency != session.latency:
                        seg = session.segmenter.flush()
                        if seg is not None:
                            await session.enqueue(seg)
                        session.latency = latency
                        session.segmenter = Segmenter(**config.LATENCY_PROFILES[latency])
                    voice = data.get("voice", session.voice_mode)
                    session.voice_mode = voice if voice in VOICE_MODES else "auto"
                    session.own_voice = bool(data.get("own_voice", session.own_voice)) and engine.cloner is not None
                    await session.send({"type": "config_ok", "target": session.target,
                                        "source": session.source, "voice": session.voice_mode,
                                        "latency": session.latency,
                                        "own_voice": session.own_voice})
                elif kind == "flush":
                    seg = session.segmenter.flush()
                    if seg is not None:
                        await session.enqueue(seg)
                elif kind == "ping":
                    await session.send({"type": "pong"})
    except WebSocketDisconnect:
        pass
    finally:
        for w in workers:
            w.cancel()
        log.info("Session closed")
