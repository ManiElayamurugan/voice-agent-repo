import numpy as np
import torch

from app.clone import SpeakerTracker, split_for_streaming


def voice(seed: int, noise: float = 0.0, base=None) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    v = torch.randn(1, 256, 1, generator=g) if base is None else base
    return v + noise * torch.randn(1, 256, 1, generator=g)


def test_tracker_follows_speaker_changes_and_returns():
    a, b = voice(1), voice(2)
    t = SpeakerTracker(same_speaker=0.65)
    assert t.update(voice(10, 0.2, a))[1] == 1
    assert t.update(voice(11, 0.2, a))[1] == 1      # same speaker refines
    assert t.update(voice(12, 0.2, b))[1] == 2      # new speaker
    _, no, sim = t.update(voice(13, 0.2, a))        # first speaker returns
    assert no == 1 and sim > 0.65


def test_tracker_evicts_least_recent():
    t = SpeakerTracker(max_speakers=2)
    for s in (1, 2, 3):
        t.update(voice(s))
    assert [s["no"] for s in t.speakers] == [2, 3]


def test_split_cuts_at_quiet_points_and_preserves_audio():
    sr = 22050
    word = 0.5 * np.sin(2 * np.pi * 200 * np.arange(int(0.4 * sr)) / sr)
    gap = np.zeros(int(0.1 * sr))
    audio = np.concatenate([np.concatenate([word, gap]) for _ in range(8)]).astype(np.float32)
    pieces = split_for_streaming(audio.copy(), sr)
    assert len(pieces) >= 2
    assert len(pieces[0]) <= 1.2 * sr + 1
    assert sum(len(p) for p in pieces) == len(audio)
    # first cut lands inside a silent gap
    cut = len(pieces[0])
    assert np.abs(audio[cut - 50: cut + 50]).max() < 1e-6
