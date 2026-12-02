"""Speaker voice analysis and voice transforms (WORLD vocoder).

* detect_gender(): estimates the speaker's median pitch (F0) of a phrase and
  classifies it as male / female. Pitch is a strong but imperfect cue: deep
  female or high male voices can be misclassified; the extension lets the user
  force a voice.
* to_male(): turns a female TTS voice into a male-sounding one by lowering the
  pitch and shifting the formants (vocal-tract size) down. Used for Tamil,
  where only a female neural voice is available.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pyworld as pw

from . import config


@dataclass
class VoiceInfo:
    gender: str | None  # "male" | "female" | None (not enough voiced speech)
    f0_hz: float


def detect_gender(audio: np.ndarray, sr: int = config.SAMPLE_RATE) -> VoiceInfo:
    x = audio.astype(np.float64)
    f0, _ = pw.dio(x, sr, f0_floor=60.0, f0_ceil=400.0, frame_period=10.0)
    voiced = f0[f0 > 0]
    if voiced.size < 15:  # < 150 ms of voiced speech: don't guess
        return VoiceInfo(None, 0.0)
    median = float(np.median(voiced))
    return VoiceInfo("male" if median < config.GENDER_F0_SPLIT_HZ else "female", round(median, 1))


def to_male(audio: np.ndarray, sr: int, pitch: float = 0.6, formant: float = 0.86) -> np.ndarray:
    """audio: float32 mono in [-1, 1]. Returns float32 of the same length."""
    x = audio.astype(np.float64)
    fp = 5.0
    f0, t = pw.dio(x, sr, f0_floor=70.0, f0_ceil=500.0, frame_period=fp)
    f0 = pw.stonemask(x, f0, t, sr)
    sp = pw.cheaptrick(x, f0, t, sr)
    ap = pw.d4c(x, f0, t, sr)
    # Formant shift: new_envelope(f) = envelope(f / formant), linear interpolation.
    bins = sp.shape[1]
    idx = np.minimum(np.arange(bins) / formant, bins - 1)
    lo = np.floor(idx).astype(int)
    hi = np.minimum(lo + 1, bins - 1)
    frac = idx - lo
    sp_shifted = np.ascontiguousarray(sp[:, lo] * (1 - frac) + sp[:, hi] * frac)
    y = pw.synthesize(f0 * pitch, sp_shifted, ap, sr, fp)
    return y.astype(np.float32)


TRANSFORMS = {"male": to_male}
