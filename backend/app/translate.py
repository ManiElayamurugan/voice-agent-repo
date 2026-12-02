"""Machine translation with NLLB-200 (distilled 600M) running on CTranslate2.

Argos Translate (suggested in the POC doc) has English->Hindi but no Tamil
model, so NLLB is used for both target languages.
"""
from __future__ import annotations

import logging
import re

import ctranslate2
from transformers import AutoTokenizer

from . import config

log = logging.getLogger(__name__)

_SENTENCE_SPLIT = re.compile(r"(?<=[.!?])\s+")


class Translator:
    def __init__(self) -> None:
        model_dir = config.NLLB_DIR
        if not (model_dir / "model.bin").exists():
            raise RuntimeError(
                f"NLLB model not found in {model_dir}. Run: python scripts/download_models.py"
            )
        log.info("Loading NLLB-200 (CTranslate2 int8)…")
        self.translator = ctranslate2.Translator(
            str(model_dir),
            device="cpu",
            compute_type="int8",
            inter_threads=1,
            intra_threads=config.CPU_THREADS,
        )
        self.tokenizer = AutoTokenizer.from_pretrained(str(model_dir))

    def translate(self, text: str, src: str, tgt: str) -> str:
        """src/tgt are NLLB codes such as 'eng_Latn' or 'tam_Taml'."""
        sentences = [s for s in _SENTENCE_SPLIT.split(text.strip()) if s]
        if not sentences:
            return ""
        self.tokenizer.src_lang = src
        batch = [self.tokenizer.convert_ids_to_tokens(self.tokenizer.encode(s)) for s in sentences]
        results = self.translator.translate_batch(
            batch,
            target_prefix=[[tgt]] * len(batch),
            beam_size=config.MT_BEAM,
            max_decoding_length=200,
            repetition_penalty=1.1,
        )
        out = []
        for r in results:
            tokens = r.hypotheses[0][1:]  # drop the target-language prefix token
            out.append(
                self.tokenizer.decode(
                    self.tokenizer.convert_tokens_to_ids(tokens), skip_special_tokens=True
                )
            )
        return " ".join(out).strip()
