import numpy as np
import pyworld as pw

from app.voice import detect_gender, to_male

SR = 16000


def voiced(f0: float, seconds: float = 1.5) -> np.ndarray:
    """Harmonic-rich synthetic 'vowel' at pitch f0."""
    t = np.arange(int(SR * seconds)) / SR
    x = sum(np.sin(2 * np.pi * f0 * k * t) / k for k in range(1, 15))
    return (0.3 * x / np.max(np.abs(x))).astype(np.float32)


def median_f0(x: np.ndarray) -> float:
    f0, _ = pw.dio(x.astype(np.float64), SR, f0_floor=60, f0_ceil=400)
    return float(np.median(f0[f0 > 0]))


def test_male_pitch_detected():
    info = detect_gender(voiced(110))
    assert info.gender == "male" and 100 < info.f0_hz < 120


def test_female_pitch_detected():
    info = detect_gender(voiced(210))
    assert info.gender == "female" and 195 < info.f0_hz < 225


def test_silence_is_undetermined():
    assert detect_gender(np.zeros(SR, dtype=np.float32)).gender is None


def test_to_male_lowers_pitch_and_keeps_length():
    x = voiced(210)
    y = to_male(x, SR)
    assert abs(len(y) - len(x)) < SR * 0.02
    assert 110 < median_f0(y) < 145
