"""STT -> translation -> TTS pipeline shared by all WebSocket sessions.

The work is split into two stages with separate locks so they overlap:
  stage 1  text(): speaker gender + language identification + speech
           recognition (per-language model) + translation
  stage 2  speak(): speech synthesis in the matching voice, sped up when needed
           so it is no longer than the original phrase
While phrase N is being synthesised, phrase N+1 is already being transcribed,
and subtitles are sent as soon as stage 1 finishes.
"""
from __future__ import annotations

import logging
import threading
import time
from dataclasses import dataclass, field

import numpy as np

from . import clone, config
from .stt import LanguageTracker, SpeechToText
from .translate import Translator
from .tts import build_voice, float_to_wav
from .voice import detect_gender

log = logging.getLogger(__name__)

VOICE_MODES = ("auto", "male", "female")


@dataclass
class TextResult:
    original: str
    translated: str
    source_lang: str
    target_lang: str
    gender: str  # voice gender that will be used for synthesis
    detected_gender: str | None
    f0_hz: float
    duration_s: float = 0.0  # length of the original phrase (sync target for TTS)
    language_checked: bool = False  # language identification ran for this phrase
    skipped_translation: bool = False
    timings_ms: dict = field(default_factory=dict)


class Engine:
    def __init__(self) -> None:
        self.stt: SpeechToText | None = None
        self.translator: Translator | None = None
        self.voices: dict[str, dict] = {}  # target -> gender -> Voice
        self.cloner: clone.VoiceCloner | None = None  # experimental own-voice mode
        self.ready = False
        # Models aren't guaranteed thread-safe; one lock per stage lets the two
        # stages run concurrently on different phrases.
        self._text_lock = threading.Lock()
        self._tts_lock = threading.RLock()

    def load(self) -> None:
        t0 = time.perf_counter()
        self.stt = SpeechToText()
        self.translator = Translator()
        for code in config.PRELOAD_TTS:
            self._ensure_voices(code)
        if clone.available():
            try:
                self.cloner = clone.VoiceCloner()
            except Exception:
                log.exception("Own-voice converter failed to load; feature disabled")
        self._warmup()
        self.ready = True
        log.info("All models loaded in %.1fs", time.perf_counter() - t0)

    def _warmup(self) -> None:
        silence = np.zeros(config.SAMPLE_RATE, dtype=np.float32)
        for code in ("en", "ta", "hi"):
            self.stt.transcribe(silence, language=code)
        self.stt.detect(silence)
        for code in config.PRELOAD_TTS:
            lang = config.TARGET_LANGUAGES[code]
            text = self.translator.translate("Hello.", "eng_Latn", lang["nllb"]) or "Hello"
            for voice in self.voices[code].values():
                voice.synthesize(text)
        if self.cloner:
            audio, sr, _ = self.voices["hi"]["male"].render("नमस्ते, आप कैसे हैं?")
            se = self.cloner.embed(audio, sr)
            self.cloner.convert(audio, sr, se, se)

    def describe(self) -> dict:
        return {
            "ready": self.ready,
            "stt": self.stt.names if self.stt else {},
            "language_id": f"whisper-{config.LID_MODEL}",
            "source_languages": {k: v["name"] for k, v in config.SOURCE_LANGUAGES.items()},
            "latency_modes": list(config.LATENCY_PROFILES),
            "translation": config.NLLB_HF_ID,
            "tts": {code: {g: v.name for g, v in voices.items()} for code, voices in self.voices.items()},
            "languages": {k: v["name"] for k, v in config.TARGET_LANGUAGES.items()},
            "language_count": len(config.TARGET_LANGUAGES),
            "voice_modes": list(VOICE_MODES),
            "own_voice": self.cloner.name if self.cloner else None,
        }

    def text(self, audio: np.ndarray, source: str, target: str, voice_mode: str = "auto",
             last_gender: str = "male", languages: LanguageTracker | None = None) -> TextResult | None:
        """source: a SOURCE_LANGUAGES code or 'auto'; target: key of TARGET_LANGUAGES."""
        if target not in config.TARGET_LANGUAGES:
            raise ValueError(f"Unsupported target language: {target}")
        lang = config.TARGET_LANGUAGES[target]
        timings: dict[str, int] = {}
        with self._text_lock:
            t = time.perf_counter()
            info = detect_gender(audio)
            if voice_mode in ("male", "female"):
                gender = voice_mode
            else:
                gender = info.gender or last_gender
            timings["voice"] = round((time.perf_counter() - t) * 1000)

            checked = False
            if source in config.SOURCE_LANGUAGES:
                language = source
            else:  # auto-detect, sticky per session
                languages = languages or LanguageTracker()
                # Identify from this phrase plus the speaker's preceding speech:
                # low-latency chunks alone are too short to identify reliably.
                lid_input = languages.lid_audio(audio, info.gender)
                too_short = lid_input.size < config.LID_MIN_SECONDS * config.SAMPLE_RATE
                if languages.needs_check(info.gender) and not (too_short and languages.language):
                    t = time.perf_counter()
                    detected, confidence = self.stt.detect(lid_input)
                    languages.observe(detected, confidence)
                    timings["lid"] = round((time.perf_counter() - t) * 1000)
                    checked = True
                languages.remember(audio)
                languages.used(info.gender)
                language = languages.language or "en"

            t = time.perf_counter()
            tr = self.stt.transcribe(audio, language=language)
            timings["stt"] = round((time.perf_counter() - t) * 1000)
            if not tr.text:
                return None
            duration = round(audio.size / config.SAMPLE_RATE, 2)

            # Speaker already talks in the listener's language: show it, don't re-voice it.
            if tr.language == target:
                return TextResult(tr.text, tr.text, tr.language, target, gender, info.gender,
                                  info.f0_hz, duration, checked, skipped_translation=True,
                                  timings_ms=timings)

            src_nllb = config.WHISPER_TO_NLLB.get(tr.language, "eng_Latn")
            t = time.perf_counter()
            translated = self.translator.translate(tr.text, src_nllb, lang["nllb"])
            timings["translate"] = round((time.perf_counter() - t) * 1000)

        return TextResult(tr.text, translated, tr.language, target, gender, info.gender,
                          info.f0_hz, duration, checked, timings_ms=timings)

    def _ensure_voices(self, target: str) -> dict:
        with self._tts_lock:
            if target not in self.voices:
                spec = config.TARGET_LANGUAGES[target]
                log.info("Loading TTS voices for %s…", spec["name"])
                self.voices[target] = {g: build_voice(s) for g, s in spec["voices"].items()}
            return self.voices[target]

    def _voice(self, target: str, gender: str):
        voices = self._ensure_voices(target)
        return voices.get(gender) or next(iter(voices.values()))

    def speak(self, text: str, target: str, gender: str,
              fit_s: float | None = None) -> tuple[bytes, str, int, float]:
        """Returns (wav_bytes, voice_name, elapsed_ms, speaking_rate).

        fit_s: duration of the original phrase; speech is sped up (up to
        MAX_SPEAKING_RATE) so it is not longer than that.
        """
        voice = self._voice(target, gender)
        with self._tts_lock:
            t = time.perf_counter()
            if not text:
                return b"", voice.name, 0, 1.0
            audio, sr, rate = voice.render(text, fit_s)
            wav = float_to_wav(audio, sr) if audio.size else b""
            return wav, voice.name, round((time.perf_counter() - t) * 1000), rate

    # ---- experimental own-voice mode -------------------------------------
    def embed_speaker(self, audio: np.ndarray):
        """Speaker embedding of a meeting phrase (16 kHz)."""
        return self.cloner.embed(audio, config.SAMPLE_RATE)

    def render(self, text: str, target: str, gender: str,
               fit_s: float | None = None) -> tuple[np.ndarray, int, object, str, int]:
        """TTS without encoding: (audio, sr, tts_voice_embedding, voice_name, elapsed_ms)."""
        voice = self._voice(target, gender)
        with self._tts_lock:
            t = time.perf_counter()
            audio, sr, _ = voice.render(text, fit_s)
            src_se = self.cloner.embed(audio, sr) if audio.size else None
            return audio, sr, src_se, voice.name, round((time.perf_counter() - t) * 1000)

    def convert_piece(self, piece: np.ndarray, sr: int, src_se, tgt_se) -> tuple[bytes, int]:
        """Re-voice one piece of TTS audio as the speaker: (wav_bytes, elapsed_ms)."""
        with self._tts_lock:
            t = time.perf_counter()
            out, out_sr = self.cloner.convert(piece, sr, src_se, tgt_se)
            return float_to_wav(out, out_sr, normalize=False), round((time.perf_counter() - t) * 1000)
