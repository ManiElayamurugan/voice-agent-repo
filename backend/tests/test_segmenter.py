import numpy as np

from app.segmenter import Segmenter

SR = 16000


def tone(seconds: float, amp: float = 0.2) -> np.ndarray:
    t = np.arange(int(SR * seconds)) / SR
    return (amp * np.sin(2 * np.pi * 220 * t)).astype(np.float32)


def silence(seconds: float) -> np.ndarray:
    return np.zeros(int(SR * seconds), dtype=np.float32)


def feed(seg: Segmenter, audio: np.ndarray, chunk: int = 1600) -> list[np.ndarray]:
    out = []
    for i in range(0, len(audio), chunk):
        out += seg.push(audio[i:i + chunk])
    return out


def test_two_phrases_split_on_pause():
    s = Segmenter()
    out = feed(s, np.concatenate([silence(0.5), tone(1.0), silence(0.8), tone(1.5), silence(0.8)]))
    assert len(out) == 2
    assert 0.9 < len(out[0]) / SR < 1.6
    assert 1.4 < len(out[1]) / SR < 2.1


def test_silence_produces_nothing():
    assert feed(Segmenter(), silence(5)) == []


def test_short_click_ignored():
    assert feed(Segmenter(), np.concatenate([tone(0.1), silence(1)])) == []


def test_long_speech_cut_at_hard_max():
    s = Segmenter(hard_max_s=4.0, soft_max_s=3.0)
    out = feed(s, tone(10))
    assert len(out) >= 2
    assert all(len(o) / SR <= 4.3 for o in out)


def test_flush_returns_in_progress_phrase():
    s = Segmenter()
    assert feed(s, tone(1.0)) == []
    seg = s.flush()
    assert seg is not None and len(seg) / SR > 0.8
