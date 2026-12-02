"""End-to-end test: stream a WAV to the running service exactly like the
extension does (100 ms PCM16 frames in real time) and print the results.

    python scripts/ws_client_test.py samples/01_standup_male.wav --target ta
    python scripts/ws_client_test.py samples/02_release_female.wav --target hi --save out
    python scripts/ws_client_test.py samples/02_release_female.wav --voice male

Latency columns:
  subtitle  = phrase detected -> translated subtitle ready
  audio     = phrase detected -> translated speech ready
The speaker's pause (LB_SEG_SILENCE_MS, default 400 ms) comes on top of both.
"""
from __future__ import annotations

import argparse
import asyncio
import base64
import json
import statistics
import sys
import wave
from pathlib import Path

import numpy as np
import websockets


def load_wav_16k(path: Path) -> np.ndarray:
    with wave.open(str(path), "rb") as w:
        sr, ch, width = w.getframerate(), w.getnchannels(), w.getsampwidth()
        data = np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16 if width == 2 else np.uint8)
    audio = data.astype(np.float32).reshape(-1, ch).mean(axis=1)
    if sr != 16000:
        idx = np.arange(0, len(audio), sr / 16000)
        audio = np.interp(idx, np.arange(len(audio)), audio)
    return audio.astype(np.int16)


async def run(args) -> int:
    audio = load_wav_16k(Path(args.wav))
    # Trailing silence so the segmenter closes the last phrase naturally.
    audio = np.concatenate([audio, np.zeros(16000, dtype=np.int16)])
    frame = 1600  # 100 ms
    captions: dict[int, dict] = {}
    audios: dict[int, dict] = {}
    pending: set[int] = set()
    out_dir = Path(args.save) if args.save else None
    if out_dir:
        out_dir.mkdir(parents=True, exist_ok=True)

    async with websockets.connect(args.url, max_size=None) as ws:
        print(json.loads(await ws.recv())["engine"])
        await ws.send(json.dumps({"type": "config", "target": args.target, "source": args.source,
                                  "voice": args.voice, "own_voice": args.own_voice,
                                  "latency": args.latency}))

        async def reader():
            async for raw in ws:
                msg = json.loads(raw)
                t, i = msg["type"], msg.get("id")
                if t == "segment":
                    pending.add(i)
                elif t == "caption":
                    captions[i] = msg
                    lid = " (language identified)" if msg.get("language_checked") else ""
                    print(f"  #{i} [{msg['source_lang']}]{lid} {msg['original']}  ({msg['duration_s']} s)")
                    print(f"      -> [{msg['target_lang']}] {msg['translated']}")
                    spk = f" speaker#{msg['speaker']} (sim {msg['speaker_similarity']})" if "speaker" in msg else ""
                    print(f"      speaker {msg['detected_gender']} ({msg['f0_hz']} Hz) -> voice {msg['gender']}{spk}"
                          f" | {msg['timings_ms']} | subtitle {msg['latency_ms']} ms")
                    if msg.get("skipped_translation"):
                        pending.discard(i)
                elif t == "audio":
                    part = msg.get("part", 0)
                    if part == 0:
                        audios[i] = msg  # first audible part = perceived latency
                    if msg.get("final", True):
                        pending.discard(i)
                    conv = f" convert {msg['convert_ms']} ms" if "convert_ms" in msg else ""
                    if "speaking_rate" in msg:
                        conv += f" rate x{msg['speaking_rate']}"
                    print(f"      audio part {part}: {msg['voice']} tts {msg['tts_ms']} ms{conv}"
                          f" | ready {msg['latency_ms']} ms")
                    if out_dir and msg["audio"]:
                        tag = "own" if args.own_voice else msg["gender"]
                        (out_dir / f"{i:02d}_{args.target}_{tag}_p{part}.wav").write_bytes(
                            base64.b64decode(msg["audio"]))
                elif t in ("empty", "dropped", "error"):
                    pending.discard(i)
                    print(f"  {t}: {msg}")

        task = asyncio.create_task(reader())
        for i in range(0, len(audio), frame):
            await ws.send(audio[i:i + frame].tobytes())
            if not args.fast:
                await asyncio.sleep(0.1)
        await ws.send(json.dumps({"type": "flush"}))
        for _ in range(600):  # wait up to 60 s for processing to finish
            await asyncio.sleep(0.1)
            if not pending and captions:
                break
        task.cancel()

    ok = bool(captions) and all(c["translated"] for c in captions.values()) and \
        all(i in audios for i, c in captions.items() if not c.get("skipped_translation"))
    if captions:
        sub = [c["latency_ms"] for c in captions.values()]
        aud = [a["latency_ms"] for a in audios.values()] or [0]
        print(f"median subtitle {statistics.median(sub):.0f} ms, median first audio {statistics.median(aud):.0f} ms")
    print("PASS" if ok else "FAIL", f"({len(captions)} phrases)")
    return 0 if ok else 1


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("wav")
    ap.add_argument("--target", default="ta", choices=["en", "ta", "hi"])
    ap.add_argument("--source", default="auto", choices=["auto", "en", "ta", "hi"])
    ap.add_argument("--latency", default="balanced", choices=["balanced", "low"])
    ap.add_argument("--voice", default="auto", choices=["auto", "male", "female"])
    ap.add_argument("--own-voice", action="store_true", help="experimental: re-voice as the speaker")
    ap.add_argument("--url", default="ws://127.0.0.1:8765/ws")
    ap.add_argument("--fast", action="store_true", help="send audio faster than real time")
    ap.add_argument("--save", help="directory to save translated WAVs")
    sys.exit(asyncio.run(run(ap.parse_args())))
