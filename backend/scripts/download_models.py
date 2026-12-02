"""Download / convert every model the POC needs into backend/models/.

    python scripts/download_models.py            # everything
    python scripts/download_models.py --whisper small

Total download is ~3 GB (mostly the NLLB checkpoint, converted once to an
int8 CTranslate2 model of ~600 MB). Safe to re-run: finished steps are skipped.
"""
from __future__ import annotations

import argparse
import sys

import numpy as np
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app import config  # noqa: E402  (sets HF_HOME before HF libs import)


def whisper(size: str) -> None:
    """Stock Whisper models, plus fine-tuned ones converted to CTranslate2."""
    import ctranslate2
    from faster_whisper import WhisperModel
    from huggingface_hub import list_repo_files
    from transformers import WhisperTokenizerFast

    specs = {size, config.LID_MODEL} | {s["asr"] for s in config.SOURCE_LANGUAGES.values()}
    for spec in sorted(specs):
        if "/" not in spec:
            print(f"[1/5] faster-whisper '{spec}'…")
            WhisperModel(spec, device="cpu", compute_type="int8", download_root=str(config.WHISPER_DIR))
            continue
        out = config.WHISPER_CT2_DIR / spec.split("/")[-1]
        if (out / "model.bin").exists():
            continue
        print(f"[1/5] {spec}: downloading and converting to CTranslate2 int8…")
        files = list_repo_files(spec)
        copy = [f for f in ("tokenizer.json", "preprocessor_config.json") if f in files]
        ctranslate2.converters.TransformersConverter(spec, copy_files=copy).convert(
            str(out), quantization="int8", force=True)
        if not (out / "tokenizer.json").exists():
            WhisperTokenizerFast.from_pretrained(spec).save_pretrained(str(out))


def nllb() -> None:
    out = config.NLLB_DIR
    if (out / "model.bin").exists():
        print("[2/5] NLLB-200 already converted.")
        return
    import ctranslate2
    from transformers import AutoTokenizer

    print("[2/5] NLLB-200 distilled 600M: downloading and converting to CTranslate2 int8…")
    converter = ctranslate2.converters.TransformersConverter(config.NLLB_HF_ID)
    converter.convert(str(out), quantization="int8", force=True)
    AutoTokenizer.from_pretrained(config.NLLB_HF_ID).save_pretrained(str(out))


def _voice_specs(engine: str) -> list[dict]:
    # Only the voices that ship with the POC. Other languages download on first use.
    langs = {code: config.TARGET_LANGUAGES[code] for code in config.PRELOAD_TTS}
    return [spec for lang in langs.values()
            for spec in lang["voices"].values() if spec["engine"] == engine]


def piper() -> None:
    from huggingface_hub import hf_hub_download

    for spec in {s["voice"]: s for s in _voice_specs("piper")}.values():
        print(f"[3/5] Piper voice {spec['voice']}…")
        for ext in (".onnx", ".onnx.json"):
            dst = config.PIPER_DIR / f"{spec['voice']}{ext}"
            if dst.exists():
                continue
            src = hf_hub_download(
                "rhasspy/piper-voices",
                f"{spec['repo_path']}/{spec['voice']}{ext}",
                local_dir=str(config.PIPER_DIR / "_repo"),
            )
            dst.write_bytes(Path(src).read_bytes())


def _waveform_only(model):
    """Wrap VitsModel so torch.onnx.export sees (input_ids, speaking_rate) -> waveform."""
    import torch

    class Wrap(torch.nn.Module):
        def __init__(self, m):
            super().__init__()
            self.m = m

        def forward(self, input_ids, speaking_rate):
            return self.m(input_ids=input_ids, speaking_rate=speaking_rate).waveform

    return Wrap(model)


def _has_rate_input(path: Path) -> bool:
    import onnxruntime as ort

    sess = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    return any(i.name == "speaking_rate" for i in sess.get_inputs())


def export_mms_onnx(model_id: str, local: Path) -> None:
    """Export MMS-TTS (VITS) to ONNX: ~2x faster synthesis on CPU via ONNX Runtime."""
    import torch
    from transformers import AutoTokenizer, VitsModel

    out = local / "model.onnx"
    if out.exists() and _has_rate_input(out):
        return
    print(f"      exporting {model_id} to ONNX…")
    model = VitsModel.from_pretrained(str(local)).eval()
    tok = AutoTokenizer.from_pretrained(str(local))
    # Tracing needs an input longer than the attention window; any real sentence works.
    ids = tok("வணக்கம், இன்று நாம் புதிய வடிவமைப்பைப் பற்றி பேசுவோம்.", return_tensors="pt")["input_ids"]
    with torch.inference_mode(False), torch.no_grad():
        torch.onnx.export(
            _waveform_only(model), (ids, torch.tensor(1.0)), str(out),
            input_names=["input_ids", "speaking_rate"], output_names=["waveform"],
            dynamic_axes={"input_ids": {1: "tokens"}, "waveform": {1: "samples"}},
            opset_version=17, dynamo=False,
        )


def mms() -> None:
    from huggingface_hub import snapshot_download

    for model_id in sorted({s["model"] for s in _voice_specs("mms")}):
        print(f"[4/5] MMS-TTS {model_id}…")
        local = config.MMS_DIR / model_id.split("/")[-1]
        snapshot_download(model_id, local_dir=str(local))
        export_mms_onnx(model_id, local)


def own_voice() -> None:
    """Experimental own-voice mode: OpenVoice v2 tone-colour converter (+ ONNX export)."""
    import torch
    from huggingface_hub import hf_hub_download

    from app import clone

    print("[5/5] OpenVoice v2 tone-colour converter (experimental own-voice mode)…")
    for f in ("converter/config.json", "converter/checkpoint.pth"):
        hf_hub_download("myshell-ai/OpenVoiceV2", f, local_dir=str(config.MODELS_DIR / "openvoice_v2"))
    if clone.ONNX_PATH.exists():
        return
    print("      exporting voice conversion to ONNX…")
    vc = clone.VoiceCloner()

    class Convert(torch.nn.Module):
        def __init__(self, m):
            super().__init__()
            self.m = m

        def forward(self, spec, lengths, src_se, tgt_se, tau):
            return self.m.voice_conversion(spec, lengths, sid_src=src_se, sid_tgt=tgt_se, tau=tau)[0]

    sr = vc.sr
    t = np.arange(sr * 2) / sr
    audio = (0.3 * np.sin(2 * np.pi * 150 * t)).astype(np.float32)
    spec = vc._spec(audio, sr).clone()
    se = vc.embed(audio, sr).clone()
    with torch.no_grad():
        torch.onnx.export(
            Convert(vc.model), (spec, torch.LongTensor([spec.size(-1)]), se, se.clone(), torch.tensor([0.3])),
            str(clone.ONNX_PATH),
            input_names=["spec", "lengths", "src_se", "tgt_se", "tau"], output_names=["audio"],
            dynamic_axes={"spec": {2: "frames"}, "audio": {2: "samples"}},
            opset_version=17, dynamo=False,
        )


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--whisper", default=config.WHISPER_MODEL)
    ap.add_argument("--no-own-voice", action="store_true", help="skip the experimental voice converter")
    args = ap.parse_args()
    config.MODELS_DIR.mkdir(parents=True, exist_ok=True)
    whisper(args.whisper)
    nllb()
    piper()
    mms()
    if not args.no_own_voice:
        own_voice()
    print(f"Done. Models are in {config.MODELS_DIR}")
