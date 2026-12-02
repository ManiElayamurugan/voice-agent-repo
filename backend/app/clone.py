"""Experimental "own voice" mode: re-voice the translated speech so it sounds
like the person who is speaking in the meeting.

Uses the OpenVoice v2 tone-colour converter (MIT): the TTS output keeps its
words, pronunciation and rhythm, while its timbre is converted from the TTS
voice's embedding to the speaker's embedding. The speaker embedding is taken
from the meeting audio of each phrase itself, so no enrolment is needed and
speaker changes are followed automatically (see SpeakerTracker).

Off by default; only use it with the consent of the people being voiced.
"""
from __future__ import annotations

import json
import logging
from math import gcd

import numpy as np
import torch
from scipy.signal import resample_poly

from . import config

log = logging.getLogger(__name__)

CONVERTER_DIR = config.MODELS_DIR / "openvoice_v2" / "converter"
ONNX_PATH = CONVERTER_DIR / "voice_conversion.onnx"


def available() -> bool:
    return (CONVERTER_DIR / "checkpoint.pth").exists()


def _resample(audio: np.ndarray, sr_from: int, sr_to: int) -> np.ndarray:
    if sr_from == sr_to:
        return audio.astype(np.float32, copy=False)
    g = gcd(sr_from, sr_to)
    return resample_poly(audio, sr_to // g, sr_from // g).astype(np.float32)


class VoiceCloner:
    def __init__(self) -> None:
        from .openvoice.models import SynthesizerTrn

        cfg = json.loads((CONVERTER_DIR / "config.json").read_text(encoding="utf-8"))
        d = cfg["data"]
        self.sr = d["sampling_rate"]
        self.n_fft, self.hop, self.win = d["filter_length"], d["hop_length"], d["win_length"]
        log.info("Loading OpenVoice v2 tone-colour converter…")
        torch.set_num_threads(config.CPU_THREADS)
        self.model = SynthesizerTrn(0, self.n_fft // 2 + 1, n_speakers=d["n_speakers"], **cfg["model"]).eval()
        ckpt = torch.load(CONVERTER_DIR / "checkpoint.pth", map_location="cpu", weights_only=True)
        missing, unexpected = self.model.load_state_dict(ckpt["model"], strict=False)
        if missing:
            log.warning("OpenVoice: %d missing keys", len(missing))
        self.window = torch.hann_window(self.win)
        # The HiFi-GAN decoder is ~95% of the cost; ONNX Runtime runs it ~2x faster.
        self.session = None
        if ONNX_PATH.exists():
            import onnxruntime as ort

            so = ort.SessionOptions()
            so.intra_op_num_threads = config.CPU_THREADS
            self.session = ort.InferenceSession(str(ONNX_PATH), so, providers=["CPUExecutionProvider"])
        self.name = "openvoice-v2" + ("-onnx" if self.session else "-torch")

    def _spec(self, audio: np.ndarray, sr: int) -> torch.Tensor:
        y = _resample(audio, sr, self.sr)
        if y.size < self.n_fft:  # too short for one STFT frame
            y = np.pad(y, (0, self.n_fft - y.size))
        y = torch.from_numpy(y).unsqueeze(0)
        pad = (self.n_fft - self.hop) // 2
        y = torch.nn.functional.pad(y.unsqueeze(1), (pad, pad), mode="reflect").squeeze(1)
        s = torch.stft(y, self.n_fft, hop_length=self.hop, win_length=self.win, window=self.window,
                       center=False, normalized=False, onesided=True, return_complex=True)
        return torch.sqrt(s.real.pow(2) + s.imag.pow(2) + 1e-6)

    @torch.inference_mode()
    def embed(self, audio: np.ndarray, sr: int) -> torch.Tensor:
        """Speaker (tone-colour) embedding, shape (1, 256, 1)."""
        spec = self._spec(audio, sr)
        return self.model.ref_enc(spec.transpose(1, 2)).unsqueeze(-1)

    @torch.inference_mode()
    def convert(self, audio: np.ndarray, sr: int, src_se: torch.Tensor, tgt_se: torch.Tensor,
                tau: float = config.CLONE_TAU) -> tuple[np.ndarray, int]:
        """Re-voice `audio` from the src_se timbre to tgt_se. Returns audio at self.sr."""
        spec = self._spec(audio, sr)
        lengths = torch.LongTensor([spec.size(-1)])
        if self.session is not None:
            out = self.session.run(None, {
                "spec": spec.numpy(), "lengths": lengths.numpy(),
                "src_se": src_se.numpy(), "tgt_se": tgt_se.numpy(),
                "tau": np.array([tau], dtype=np.float32),
            })[0]
            return out[0, 0].astype(np.float32), self.sr
        out = self.model.voice_conversion(spec, lengths, sid_src=src_se, sid_tgt=tgt_se, tau=tau)[0]
        return out[0, 0].numpy().astype(np.float32), self.sr


def split_for_streaming(audio: np.ndarray, sr: int, first_max_s: float = 1.2,
                        rest_max_s: float = 3.0, min_s: float = 0.5) -> list[np.ndarray]:
    """Cut speech into pieces at the quietest 20 ms frame (gaps between words).

    The first piece is short so the listener hears the converted voice sooner;
    later pieces are converted while earlier ones are playing.
    """
    frame = int(sr * 0.02)
    pieces, start, max_s = [], 0, first_max_s
    while len(audio) - start > int(max_s * sr):
        lo, hi = start + int(min_s * sr), start + int(max_s * sr)
        n = (hi - lo) // frame
        energies = [float(np.mean(audio[lo + i * frame: lo + (i + 1) * frame] ** 2)) for i in range(n)]
        cut = lo + int(np.argmin(energies)) * frame + frame // 2
        pieces.append(audio[start:cut])
        start, max_s = cut, rest_max_s
    pieces.append(audio[start:])
    fade = int(sr * 0.008)
    ramp = np.linspace(0, 1, fade, dtype=np.float32)
    for p in pieces:  # avoid clicks at the cut points
        if len(p) > 2 * fade:
            p[:fade] *= ramp
            p[-fade:] *= ramp[::-1]
    return pieces


def cosine(a: torch.Tensor, b: torch.Tensor) -> float:
    return float(torch.nn.functional.cosine_similarity(a.flatten(), b.flatten(), dim=0))


class SpeakerTracker:
    """Remembers the voices heard in this session (up to `max_speakers`).

    Each phrase's embedding is matched to the most similar known speaker. A
    match refines that speaker's running average (more audio -> more stable
    voice, and a returning speaker gets their voice back); no match above
    `same_speaker` registers a new speaker, evicting the least recently heard.
    """

    def __init__(self, same_speaker: float = config.CLONE_SAME_SPEAKER,
                 max_phrases: int = 8, max_speakers: int = 8) -> None:
        self.same_speaker = same_speaker
        self.max_phrases = max_phrases
        self.max_speakers = max_speakers
        self.speakers: list[dict] = []  # {"no", "se", "count", "last"}
        self._clock = 0
        self._next_no = 1

    def update(self, se: torch.Tensor) -> tuple[torch.Tensor, int, float]:
        """Returns (embedding to use, speaker number, similarity to that speaker)."""
        self._clock += 1
        best, best_sim = None, -1.0
        for spk in self.speakers:
            sim = cosine(spk["se"], se)
            if sim > best_sim:
                best, best_sim = spk, sim
        if best is None or best_sim < self.same_speaker:
            if len(self.speakers) >= self.max_speakers:
                self.speakers.remove(min(self.speakers, key=lambda s: s["last"]))
            best = {"no": self._next_no, "se": se, "count": 1, "last": self._clock}
            self._next_no += 1
            self.speakers.append(best)
            return best["se"], best["no"], max(best_sim, 0.0)
        n = min(best["count"], self.max_phrases - 1)
        best["se"] = (best["se"] * n + se) / (n + 1)
        best["count"] += 1
        best["last"] = self._clock
        return best["se"], best["no"], best_sim
