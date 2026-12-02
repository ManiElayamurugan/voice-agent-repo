from faster_whisper.tokenizer import _LANGUAGE_CODES

from app import config
from app.languages import CATALOG, BY_CODE


def test_catalog_codes_are_unique_and_in_whisper():
    codes = [lang.code for lang in CATALOG]
    assert len(codes) == len(set(codes))
    assert set(codes) <= set(_LANGUAGE_CODES)
    assert len(CATALOG) >= 90


def test_config_exposes_the_full_catalog():
    assert set(config.TARGET_LANGUAGES) == set(BY_CODE)
    assert set(config.SOURCE_LANGUAGES) == set(BY_CODE)
    assert config.WHISPER_TO_NLLB["ml"] == "mal_Mlym"
    assert config.WHISPER_TO_NLLB["fr"] == "fra_Latn"
    assert config.WHISPER_TO_NLLB["te"] == "tel_Telu"
    assert "facebook/mms-tts-mal" in config.TARGET_LANGUAGES["ml"]["voices"]["female"]["model"]
    assert config.TARGET_LANGUAGES["en"]["voices"]["male"]["engine"] == "piper"


def test_meeting_example_languages_are_present():
    for code in ("en", "ml", "fr", "ta", "te", "hi"):
        assert code in BY_CODE
