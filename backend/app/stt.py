"""Speech-to-text with faster-whisper (CTranslate2, CPU int8).

* One recogniser per source language (stock Whisper for English, fine-tuned
  Whisper for Tamil / Hindi, see config.SOURCE_LANGUAGES).
* Language identification with a small Whisper model, restricted to the
  configured source languages so e.g. Hindi is never mistaken for Urdu.
* LanguageTracker keeps the language "sticky" per session so identification
  only runs when the language may have changed.
* "Short window" decoding: Whisper normally pads every input to 30 s, so a 3 s
  phrase costs as much as 30 s of audio. CTranslate2 accepts shorter inputs, so
  the phrase plus ~4 s of padding is encoded instead. Measured on an i7-8700:
  Tamil/Hindi small 2.3 s -> 0.65 s, English base 0.53 s -> 0.08 s, with at
  most ~1 wrong character per phrase. Runaway/looping output falls back to the
  standard full-window decode.
"""
from __future__ import annotations

import logging
import re
from dataclasses import dataclass

import ctranslate2
import numpy as np
from faster_whisper import WhisperModel
from faster_whisper.tokenizer import Tokenizer

from . import config

log = logging.getLogger(__name__)

# Phrases Whisper is known to hallucinate on near-silent or music-only audio.
_HALLUCINATIONS = {
    "thank you.", "thank you", "thanks for watching!", "thanks for watching.",
    "you", "bye.", "subtitles by the amara.org community", ".",
}


@dataclass
class Transcript:
    text: str
    language: str


def asr_location(spec: str) -> str:
    """Stock size ('base') or the local CTranslate2 dir of a fine-tuned HF model."""
    if "/" in spec:
        return str(config.WHISPER_CT2_DIR / spec.split("/")[-1])
    return spec


class SpeechToText:
    def __init__(self) -> None:
        loaded: dict[str, WhisperModel] = {}
        self.by_lang: dict[str, WhisperModel] = {}
        self.names: dict[str, str] = {}
        for code, spec in config.SOURCE_LANGUAGES.items():
            loc = asr_location(spec["asr"])
            if loc not in loaded:
                log.info("Loading speech recogniser for %s: %s…", spec["name"], spec["asr"])
                loaded[loc] = self._load(loc)
                self.names[code] = spec["asr"]
            self.by_lang[code] = loaded[loc]
        lid_loc = asr_location(config.LID_MODEL)
        self.lid = loaded.get(lid_loc) or self._load(lid_loc)
        self._tokenizers: dict[str, Tokenizer] = {}
        self.fast_fallbacks = 0

    @staticmethod
    def _load(location: str) -> WhisperModel:
        return WhisperModel(location, device="cpu", compute_type=config.WHISPER_COMPUTE_TYPE,
                            cpu_threads=config.CPU_THREADS, download_root=str(config.WHISPER_DIR))

    def detect(self, audio: np.ndarray) -> tuple[str, float]:
        """Most likely language among SOURCE_LANGUAGES and its renormalised probability."""
        if config.ASR_SHORT_WINDOW:
            enc = self._encode_short(self.lid, audio)
            probs = [(t.strip("<|>"), p) for t, p in self.lid.model.detect_language(enc)[0]]
        else:
            _, _, probs = self.lid.detect_language(audio)
        allowed = [(lang, p) for lang, p in probs if lang in config.SOURCE_LANGUAGES]
        if not allowed:
            return "en", 0.0
        total = sum(p for _, p in allowed) or 1.0
        lang, p = max(allowed, key=lambda x: x[1])
        return lang, p / total

    def transcribe(self, audio: np.ndarray, language: str) -> Transcript:
        language = language if language in config.SOURCE_LANGUAGES else "en"
        model = self.by_lang.get(language) or self.by_lang["en"]
        if config.ASR_SHORT_WINDOW:
            text = self._short_window(model, audio, language)
            if text is not None:
                return Transcript(self._clean(text), language)
            self.fast_fallbacks += 1
            log.info("Short-window decode looked unreliable; using full window")
        return Transcript(self._clean(self._full_window(model, audio, language)), language)

    def _tokenizer(self, model: WhisperModel, language: str) -> Tokenizer:
        key = f"{id(model)}:{language}"
        if key not in self._tokenizers:
            self._tokenizers[key] = Tokenizer(model.hf_tokenizer, True, task="transcribe", language=language)
        return self._tokenizers[key]

    @staticmethod
    def _encode_short(model: WhisperModel, audio: np.ndarray):
        """Encoder output for the phrase + ASR_PAD_FRAMES of padding (not 30 s)."""
        feats = model.feature_extractor(audio)
        n = min(feats.shape[-1], 3000 - config.ASR_PAD_FRAMES)
        frames = n + config.ASR_PAD_FRAMES
        frames += frames % 2
        padded = np.zeros((feats.shape[0], frames), dtype=np.float32)
        padded[:, :n] = feats[:, :n]
        return model.model.encode(ctranslate2.StorageView.from_array(padded[None]), to_cpu=False)

    def _short_window(self, model: WhisperModel, audio: np.ndarray, language: str) -> str | None:
        """Encode only the phrase (+ padding). Returns None if the result looks unreliable."""
        enc = self._encode_short(model, audio)
        tok = self._tokenizer(model, language)
        seconds = audio.size / config.SAMPLE_RATE
        max_len = min(220, int(seconds * 25) + 12)  # ~12 tokens/s for Tamil; generous
        res = model.model.generate(enc, [tok.sot_sequence + [tok.no_timestamps]], beam_size=1,
                                   max_length=max_len, return_no_speech_prob=True,
                                   suppress_blank=True)[0]
        ids = res.sequences_ids[0]
        if res.no_speech_prob > 0.6:
            return ""
        if len(ids) >= max_len - 1 or _looping(ids):
            return None
        return tok.decode(ids)

    @staticmethod
    def _full_window(model: WhisperModel, audio: np.ndarray, language: str) -> str:
        segments, _ = model.transcribe(
            audio,
            language=language,
            beam_size=1,
            vad_filter=True,
            vad_parameters={"min_silence_duration_ms": 300},
            condition_on_previous_text=False,
            without_timestamps=True,
        )
        return " ".join(s.text.strip() for s in segments
                        if not (s.no_speech_prob > 0.6 and s.avg_logprob < -1.0))

    @staticmethod
    def _clean(text: str) -> str:
        text = re.sub(r"\s+", " ", text).strip()
        return "" if text.lower() in _HALLUCINATIONS else text


def _looping(ids: list[int], n: int = 4, repeats: int = 4) -> bool:
    """True if the last n-gram repeats `repeats` times in a row (Whisper runaway)."""
    if len(ids) < n * repeats:
        return False
    tail = ids[-n:]
    return all(ids[-(k + 1) * n: len(ids) - k * n] == tail for k in range(repeats))


class LanguageTracker:
    """Per-session language state.

    With short-window decoding, identification costs only ~50 ms, so by default
    (LID_RECHECK_EVERY=1) it runs on every phrase; a low-confidence result keeps
    the previous language instead of flipping. With LID_RECHECK_EVERY > 1 the
    language becomes "sticky": identification runs until the same language is
    seen twice, then every N phrases or when the speaker's voice gender changes.
    """

    def __init__(self, recheck_every: int = config.LID_RECHECK_EVERY,
                 min_confidence: float = config.LID_MIN_CONFIDENCE) -> None:
        self.recheck_every = recheck_every
        self.min_confidence = min_confidence
        self.language: str | None = None
        self.streak = 0
        self.since_check = 0
        self.last_gender: str | None = None
        self.recent = np.zeros(0, dtype=np.float32)  # recent speech, for context
        self.voice_changed = False

    def lid_audio(self, audio: np.ndarray, gender: str | None) -> np.ndarray:
        """Audio to identify the language from: this phrase plus the speaker's
        preceding speech (up to LID_CONTEXT_S). Short low-latency chunks alone
        are too short to identify reliably. A voice change resets the context."""
        self.voice_changed = gender is not None and self.last_gender is not None and gender != self.last_gender
        if self.voice_changed:
            self.recent = np.zeros(0, dtype=np.float32)
        keep = max(int(config.LID_CONTEXT_S * config.SAMPLE_RATE), audio.size)  # never cut this phrase
        return np.concatenate([self.recent, audio])[-keep:]

    def remember(self, audio: np.ndarray) -> None:
        keep = int(config.LID_CONTEXT_S * config.SAMPLE_RATE)
        self.recent = np.concatenate([self.recent, audio])[-keep:]

    def needs_check(self, gender: str | None) -> bool:
        return (self.recheck_every <= 1 or self.language is None or self.streak < 2 or self.since_check >= self.recheck_every
                or (gender is not None and self.last_gender is not None and gender != self.last_gender))

    def observe(self, language: str, confidence: float = 1.0) -> None:
        # A new voice (likely a new speaker) may switch language on weaker evidence.
        needed = config.LID_MIN_CONFIDENCE_NEW_VOICE if self.voice_changed else self.min_confidence
        if self.language is not None and language != self.language and confidence < needed:
            self.since_check = 0  # unsure: keep the current language
            return
        if language == self.language:
            self.streak += 1
        else:
            self.language, self.streak = language, 1
        self.since_check = 0

    def used(self, gender: str | None) -> None:
        self.since_check += 1
        if gender is not None:
            self.last_gender = gender
