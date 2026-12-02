"""Energy-based phrase segmenter.

The extension streams ~100 ms PCM frames continuously. Sending fixed 1-3 s
chunks to Whisper cuts words in half, so instead we group audio into phrases:
a phrase starts when energy rises above an adaptive noise floor and ends at a
pause. Long monologues are cut at the first short pause after SEG_SOFT_MAX_S,
and unconditionally at SEG_HARD_MAX_S, which bounds end-to-end delay.
"""
from __future__ import annotations

from collections import deque

import numpy as np

from . import config

FRAME_MS = 30


class Segmenter:
    def __init__(
        self,
        sample_rate: int = config.SAMPLE_RATE,
        silence_ms: int = config.SEG_SILENCE_MS,
        soft_max_s: float = config.SEG_SOFT_MAX_S,
        hard_max_s: float = config.SEG_HARD_MAX_S,
        min_speech_ms: int = config.SEG_MIN_SPEECH_MS,
        pre_roll_ms: int = 240,
        short_pause_ms: int = 180,
        start_ms: int = 90,
        abs_threshold: float = 0.006,
    ) -> None:
        self.sr = sample_rate
        self.frame_len = sample_rate * FRAME_MS // 1000
        f = lambda ms: max(1, int(ms / FRAME_MS))  # noqa: E731
        self.silence_frames = f(silence_ms)
        self.short_pause_frames = f(short_pause_ms)
        self.start_frames = f(start_ms)
        self.min_speech_frames = f(min_speech_ms)
        self.soft_max_frames = int(soft_max_s * 1000 / FRAME_MS)
        self.hard_max_frames = int(hard_max_s * 1000 / FRAME_MS)
        self.abs_threshold = abs_threshold

        self._pending = np.zeros(0, dtype=np.float32)
        self._pre_roll: deque[np.ndarray] = deque(maxlen=f(pre_roll_ms))
        self._noise = abs_threshold / 3
        self.reset()

    def reset(self) -> None:
        self._in_speech = False
        self._segment: list[np.ndarray] = []
        self._speech_frames = 0
        self._silence_run = 0
        self._start_run = 0

    @property
    def threshold(self) -> float:
        return max(self.abs_threshold, self._noise * 3.0)

    def push(self, samples: np.ndarray) -> list[np.ndarray]:
        """Feed float32 mono samples in [-1, 1]; returns completed phrases."""
        if samples.size == 0:
            return []
        buf = np.concatenate([self._pending, samples.astype(np.float32, copy=False)])
        n_frames = buf.size // self.frame_len
        self._pending = buf[n_frames * self.frame_len :]
        out: list[np.ndarray] = []
        for i in range(n_frames):
            frame = buf[i * self.frame_len : (i + 1) * self.frame_len]
            seg = self._process_frame(frame)
            if seg is not None:
                out.append(seg)
        return out

    def flush(self) -> np.ndarray | None:
        """Return whatever phrase is in progress (used on pause/stop)."""
        seg = self._emit() if self._in_speech else None
        self._pending = np.zeros(0, dtype=np.float32)
        self._pre_roll.clear()
        return seg

    def _process_frame(self, frame: np.ndarray) -> np.ndarray | None:
        rms = float(np.sqrt(np.mean(frame * frame)) + 1e-12)
        loud = rms > self.threshold

        if not self._in_speech:
            # Track the noise floor only while nobody is speaking.
            self._noise = 0.98 * self._noise + 0.02 * min(rms, self.abs_threshold * 4)
            self._pre_roll.append(frame)
            self._start_run = self._start_run + 1 if loud else 0
            if self._start_run >= self.start_frames:
                self._in_speech = True
                self._segment = list(self._pre_roll)
                self._speech_frames = self._start_run
                self._silence_run = 0
                self._pre_roll.clear()
            return None

        self._segment.append(frame)
        if loud:
            self._speech_frames += 1
            self._silence_run = 0
        else:
            self._silence_run += 1

        n = len(self._segment)
        if (
            self._silence_run >= self.silence_frames
            or (n >= self.soft_max_frames and self._silence_run >= self.short_pause_frames)
            or n >= self.hard_max_frames
        ):
            return self._emit()
        return None

    def _emit(self) -> np.ndarray | None:
        frames, speech = self._segment, self._speech_frames
        # Keep ~150 ms of trailing silence; drop the rest of the pause.
        keep_tail = max(0, self._silence_run - 5)
        if keep_tail:
            frames = frames[:-keep_tail]
        self.reset()
        if speech < self.min_speech_frames or not frames:
            return None
        return np.concatenate(frames)
