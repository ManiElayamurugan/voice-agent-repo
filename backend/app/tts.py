"""Text-to-speech engines.

* Piper (ONNX) — fast, natural; used for Hindi (male + female voices).
* Meta MMS-TTS (VITS) — used for Tamil, which has no Piper voice. Runs through
  ONNX Runtime (exported by scripts/download_models.py), ~2x faster than
  PyTorch; falls back to PyTorch if the ONNX file is missing.

Engines return (float32 samples, sample_rate); Voice applies an optional
transform (e.g. female -> male) and encodes the result as a WAV file so the
browser can decode it with AudioContext.decodeAudioData.
"""
from __future__ import annotations

import io
import logging
import threading
import wave

import numpy as np

from . import config
from .voice import TRANSFORMS

log = logging.getLogger(__name__)


def float_to_wav(samples: np.ndarray, sample_rate: int, normalize: bool = True) -> bytes:
    """normalize=False keeps relative levels (needed when a phrase is sent in pieces)."""
    peak = float(np.max(np.abs(samples))) if samples.size else 0.0
    if normalize and peak > 0:
        samples = samples / peak * 0.9
    pcm = (np.clip(samples, -1, 1) * 32767).astype("<i2")
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sample_rate)
        w.writeframes(pcm.tobytes())
    return buf.getvalue()


class PiperTTS:
    def __init__(self, voice: str) -> None:
        from piper import PiperVoice

        model_path = config.PIPER_DIR / f"{voice}.onnx"
        if not model_path.exists():
            raise RuntimeError(f"Piper voice missing: {model_path}. Run scripts/download_models.py")
        log.info("Loading Piper voice %s…", voice)
        self.voice = PiperVoice.load(str(model_path))
        self.name = f"piper:{voice}"

    def synthesize(self, text: str, rate: float = 1.0) -> tuple[np.ndarray, int]:
        from piper import SynthesisConfig

        default = self.voice.config.length_scale if hasattr(self.voice.config, "length_scale") else 1.0
        cfg = SynthesisConfig(length_scale=default / rate)
        chunks = list(self.voice.synthesize(text, syn_config=cfg))
        if not chunks:
            return np.zeros(0, dtype=np.float32), 22050
        audio = np.concatenate([c.audio_float_array for c in chunks]).astype(np.float32)
        return audio, chunks[0].sample_rate


def mms_onnx_path(model_id: str):
    return config.MMS_DIR / model_id.split("/")[-1] / "model.onnx"


_mms_download_lock = threading.Lock()


def ensure_mms_model(model_id: str):
    """Download an MMS-TTS checkpoint on first use into backend/models/mms/."""
    local = config.MMS_DIR / model_id.split("/")[-1]
    if (local / "config.json").exists():
        return local
    from huggingface_hub import snapshot_download

    with _mms_download_lock:
        if (local / "config.json").exists():
            return local
        log.info("Downloading TTS %s (first time this language is used)…", model_id)
        snapshot_download(model_id, local_dir=str(local))
    return local


class MmsTTS:
    def __init__(self, model_id: str) -> None:
        from transformers import AutoTokenizer

        local = ensure_mms_model(model_id)
        source = str(local) if (local / "config.json").exists() else model_id
        self.tokenizer = AutoTokenizer.from_pretrained(source)
        onnx_path = mms_onnx_path(model_id)
        if onnx_path.exists():
            import json

            import onnxruntime as ort

            log.info("Loading MMS-TTS %s (ONNX Runtime)…", model_id)
            so = ort.SessionOptions()
            so.intra_op_num_threads = config.CPU_THREADS
            self.session = ort.InferenceSession(str(onnx_path), so, providers=["CPUExecutionProvider"])
            # Exports made by this POC take a speaking_rate input (older ones don't).
            self.has_rate = any(i.name == "speaking_rate" for i in self.session.get_inputs())
            self.sample_rate = int(json.loads((local / "config.json").read_text())["sampling_rate"])
            self.model = None
            self.name = f"mms-onnx:{model_id}"
        else:
            import torch
            from transformers import VitsModel

            log.warning("ONNX export not found for %s; using slower PyTorch path", model_id)
            torch.set_num_threads(config.CPU_THREADS)
            self.torch = torch
            self.model = VitsModel.from_pretrained(source).eval()
            self.sample_rate = int(self.model.config.sampling_rate)
            self.name = f"mms-torch:{model_id}"

    def synthesize(self, text: str, rate: float = 1.0) -> tuple[np.ndarray, int]:
        ids = self.tokenizer(text, return_tensors="np")["input_ids"].astype(np.int64)
        if ids.shape[-1] == 0:
            return np.zeros(0, dtype=np.float32), self.sample_rate
        if self.model is None:
            feed = {"input_ids": ids}
            if self.has_rate:
                feed["speaking_rate"] = np.array(rate, dtype=np.float32)
            wav = self.session.run(None, feed)[0][0]
        else:
            with self.torch.inference_mode():
                wav = self.model(input_ids=self.torch.from_numpy(ids),
                                 speaking_rate=rate).waveform[0].numpy()
        return wav.astype(np.float32), self.sample_rate


class Voice:
    """An engine plus an optional post-synthesis transform.

    It also learns how long this voice takes per character, so a speaking rate
    can be chosen *before* synthesis that makes the translation about as long as
    the original phrase (one synthesis pass, no time-stretching afterwards).
    """

    def __init__(self, engine, transform: str | None = None) -> None:
        self.engine = engine
        self.transform = TRANSFORMS[transform] if transform else None
        self.name = engine.name + (f"+{transform}" if transform else "")
        self.sec_per_char = 0.075  # refined after every synthesis

    def rate_for(self, text: str, target_s: float | None) -> float:
        """Speaking rate (>= 1) so the speech fits in target_s seconds."""
        if not target_s or not text:
            return 1.0
        predicted = len(text) * self.sec_per_char
        return float(np.clip(predicted / target_s, 1.0, config.MAX_SPEAKING_RATE))

    def render(self, text: str, target_s: float | None = None) -> tuple[np.ndarray, int, float]:
        """Peak-normalised float audio, its sample rate and the speaking rate used."""
        rate = self.rate_for(text, target_s)
        audio, sr = self.engine.synthesize(text, rate)
        if audio.size:
            natural = audio.size / sr * rate  # duration at rate 1
            self.sec_per_char = 0.8 * self.sec_per_char + 0.2 * natural / max(1, len(text))
            if self.transform:
                audio = self.transform(audio, sr)
        peak = float(np.max(np.abs(audio))) if audio.size else 0.0
        return (audio / peak * 0.9 if peak > 0 else audio).astype(np.float32), sr, rate

    def synthesize(self, text: str, target_s: float | None = None) -> bytes:
        audio, sr, _ = self.render(text, target_s)
        return float_to_wav(audio, sr) if audio.size else b""


_engine_cache: dict[tuple, object] = {}


def build_voice(spec: dict) -> Voice:
    """Instantiate a voice described in config.TARGET_LANGUAGES; engines are shared."""
    if spec["engine"] == "piper":
        key = ("piper", spec["voice"])
        if key not in _engine_cache:
            _engine_cache[key] = PiperTTS(spec["voice"])
    elif spec["engine"] == "mms":
        key = ("mms", spec["model"])
        if key not in _engine_cache:
            _engine_cache[key] = MmsTTS(spec["model"])
    else:
        raise ValueError(f"Unknown TTS engine {spec['engine']}")
    return Voice(_engine_cache[key], spec.get("transform"))
