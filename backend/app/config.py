"""Central configuration for the LinguaBridge local POC service.

Every value can be overridden with an environment variable so the service can be
tuned (model size, thresholds, port) without code changes.
"""
from __future__ import annotations

import os
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
MODELS_DIR = Path(os.getenv("LB_MODELS_DIR", BASE_DIR / "models"))

# Keep every Hugging Face download inside the project so nothing leaks into a
# global cache and the whole POC can be deleted in one go.
os.environ.setdefault("HF_HOME", str(MODELS_DIR / ".hf_cache"))
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")


def _env_int(name: str, default: int) -> int:
    return int(os.getenv(name, default))


def _env_float(name: str, default: float) -> float:
    return float(os.getenv(name, default))


# --- Server -----------------------------------------------------------------
HOST = os.getenv("LB_HOST", "127.0.0.1")  # localhost only; never expose publicly
PORT = _env_int("LB_PORT", 8765)

# --- Compute ------------------------------------------------------------------
CPU_THREADS = _env_int("LB_CPU_THREADS", max(1, (os.cpu_count() or 4) // 2))

# --- Speech-to-text (faster-whisper) -----------------------------------------
WHISPER_MODEL = os.getenv("LB_WHISPER_MODEL", "base")  # English model: tiny | base | small
WHISPER_COMPUTE_TYPE = os.getenv("LB_WHISPER_COMPUTE", "int8")
WHISPER_DIR = MODELS_DIR / "whisper"
WHISPER_CT2_DIR = MODELS_DIR / "whisper-ct2"  # converted fine-tuned models
# Small model used only to identify the spoken language (restricted to SOURCE_LANGUAGES).
LID_MODEL = os.getenv("LB_LID_MODEL", "tiny")
# Identify the language every N phrases (1 = every phrase; cheap with the
# short-window encoder). A switch with confidence below LID_MIN_CONFIDENCE is ignored.
LID_RECHECK_EVERY = _env_int("LB_LID_RECHECK_EVERY", 1)
LID_MIN_CONFIDENCE = _env_float("LB_LID_MIN_CONFIDENCE", 0.75)
LID_MIN_CONFIDENCE_NEW_VOICE = _env_float("LB_LID_MIN_CONFIDENCE_NEW_VOICE", 0.5)
LID_MIN_SECONDS = _env_float("LB_LID_MIN_SECONDS", 1.5)  # shorter phrases keep the current language
LID_CONTEXT_S = _env_float("LB_LID_CONTEXT_S", 3.0)  # identify from the last N s of the speaker's speech

# Encode only the phrase + padding instead of Whisper's fixed 30 s window
# (3-7x faster; see stt.py). 100 frames = 1 s of padding.
ASR_SHORT_WINDOW = os.getenv("LB_ASR_SHORT_WINDOW", "1") == "1"
ASR_PAD_FRAMES = _env_int("LB_ASR_PAD_FRAMES", 400)

from .languages import PRELOAD_TTS, source_languages, target_languages, whisper_to_nllb  # noqa: E402

# Languages the speaker may use. Stock Whisper for most; Tamil/Hindi use
# vasista22 fine-tunes. Full catalog: Whisper ∩ NLLB-200 ∩ MMS/Piper TTS.
SOURCE_LANGUAGES: dict[str, dict] = source_languages(
    WHISPER_MODEL,
    os.getenv("LB_ASR_TA", "vasista22/whisper-tamil-small"),
    os.getenv("LB_ASR_HI", "vasista22/whisper-hindi-small"),
)

# --- Translation (NLLB-200 via CTranslate2) ----------------------------------
NLLB_HF_ID = "facebook/nllb-200-distilled-600M"
NLLB_DIR = MODELS_DIR / "nllb-200-distilled-600M-ct2-int8"
MT_BEAM = _env_int("LB_MT_BEAM", 2)  # 1 = greedy (~35 ms faster, more mistakes); 4 = best (~60 ms slower)

# --- Text-to-speech -------------------------------------------------------------
PIPER_DIR = MODELS_DIR / "piper"
MMS_DIR = MODELS_DIR / "mms"

# --- Audio segmentation -------------------------------------------------------
SAMPLE_RATE = 16000  # the extension always sends 16 kHz mono PCM16
SEG_SILENCE_MS = _env_int("LB_SEG_SILENCE_MS", 400)  # pause that ends a phrase
SEG_SOFT_MAX_S = _env_float("LB_SEG_SOFT_MAX_S", 3.5)  # after this, cut at a short pause
SEG_HARD_MAX_S = _env_float("LB_SEG_HARD_MAX_S", 7.0)  # never buffer more than this
SEG_MIN_SPEECH_MS = _env_int("LB_SEG_MIN_SPEECH_MS", 300)
MAX_QUEUE = _env_int("LB_MAX_QUEUE", 4)  # drop oldest phrases beyond this backlog

# Latency profiles selectable per session from the extension.
#   balanced: wait for a natural pause -> whole phrases, best translation.
#   low:      "translate while speaking" -> cut ~1-2 s chunks at tiny pauses;
#             speech starts sooner but each chunk is translated with less context.
LATENCY_PROFILES: dict[str, dict] = {
    "balanced": {"silence_ms": SEG_SILENCE_MS, "soft_max_s": SEG_SOFT_MAX_S,
                 "hard_max_s": SEG_HARD_MAX_S, "short_pause_ms": 180},
    "low": {"silence_ms": 250, "soft_max_s": 1.6, "hard_max_s": 3.5, "short_pause_ms": 90},
}

# --- Synchronisation -------------------------------------------------------------
# Translated speech is sped up (pitch-preserving, via the TTS duration model) so
# it is not longer than the original phrase; otherwise the listener's queue
# grows and the delay creeps up over a meeting. Never faster than this:
MAX_SPEAKING_RATE = _env_float("LB_MAX_SPEAKING_RATE", 1.3)

# --- Speaker gender (voice matching) -------------------------------------------
# Median pitch below this is treated as a male voice, above as female.
# Typical adult ranges: male ~85-155 Hz, female ~165-255 Hz.
GENDER_F0_SPLIT_HZ = _env_float("LB_GENDER_F0_SPLIT_HZ", 160.0)

# --- Experimental "own voice" (OpenVoice v2 tone-colour conversion) ------------
# Strength of the conversion towards the speaker (OpenVoice "tau"; lower = closer
# to the speaker but more artefacts).
CLONE_TAU = _env_float("LB_CLONE_TAU", 0.3)
# Cosine similarity above which two phrases are treated as the same speaker.
# Measured: same speaker >= 0.79, different speakers 0.35-0.69 (two male voices).
CLONE_SAME_SPEAKER = _env_float("LB_CLONE_SAME_SPEAKER", 0.75)

# --- Languages ------------------------------------------------------------------
# Target (listening) languages: one voice per speaker gender. MMS languages
# other than Tamil are downloaded the first time you listen in that language.
TARGET_LANGUAGES: dict[str, dict] = target_languages()
WHISPER_TO_NLLB: dict[str, str] = whisper_to_nllb()
