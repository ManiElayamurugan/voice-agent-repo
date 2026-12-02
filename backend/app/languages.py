"""World-language catalog for LinguaBridge.

Each row is a language Whisper can recognise, NLLB-200 can translate, and
MMS-TTS (or Piper) can speak. That intersection is ~90 languages — not every
language on Earth, but every language this local stack can actually run.

English / Hindi keep Piper voices (already on disk). Everything else uses
Meta MMS-TTS, downloaded the first time you listen in that language.
"""
from __future__ import annotations

from dataclasses import dataclass

# (whisper ISO-639-1, English name, native name, NLLB code, MMS ISO-639-3, group)
_ROWS: tuple[tuple[str, str, str, str, str, str], ...] = (
    ("en", "English", "English", "eng_Latn", "eng", "Popular"),
    ("ta", "Tamil", "தமிழ்", "tam_Taml", "tam", "Popular"),
    ("hi", "Hindi", "हिन्दी", "hin_Deva", "hin", "Popular"),
    ("te", "Telugu", "తెలుగు", "tel_Telu", "tel", "Popular"),
    ("ml", "Malayalam", "മലയാളം", "mal_Mlym", "mal", "Popular"),
    ("kn", "Kannada", "ಕನ್ನಡ", "kan_Knda", "kan", "Popular"),
    ("fr", "French", "Français", "fra_Latn", "fra", "Popular"),
    ("es", "Spanish", "Español", "spa_Latn", "spa", "Popular"),
    ("de", "German", "Deutsch", "deu_Latn", "deu", "Popular"),
    ("ar", "Arabic", "العربية", "arb_Arab", "ara", "Popular"),
    ("zh", "Chinese", "中文", "zho_Hans", "cmn", "Popular"),
    ("ja", "Japanese", "日本語", "jpn_Jpan", "jpn", "Popular"),
    ("ko", "Korean", "한국어", "kor_Hang", "kor", "Popular"),
    ("pt", "Portuguese", "Português", "por_Latn", "por", "Popular"),
    ("ru", "Russian", "Русский", "rus_Cyrl", "rus", "Popular"),
    ("bn", "Bengali", "বাংলা", "ben_Beng", "ben", "Indian"),
    ("mr", "Marathi", "मराठी", "mar_Deva", "mar", "Indian"),
    ("gu", "Gujarati", "ગુજરાતી", "guj_Gujr", "guj", "Indian"),
    ("pa", "Punjabi", "ਪੰਜਾਬੀ", "pan_Guru", "pan", "Indian"),
    ("ur", "Urdu", "اردو", "urd_Arab", "urd", "Indian"),
    ("as", "Assamese", "অসমীয়া", "asm_Beng", "asm", "Indian"),
    ("ne", "Nepali", "नेपाली", "npi_Deva", "npi", "Indian"),
    ("si", "Sinhala", "සිංහල", "sin_Sinh", "sin", "Indian"),
    ("sa", "Sanskrit", "संस्कृतम्", "san_Deva", "san", "Indian"),
    ("sd", "Sindhi", "سنڌي", "snd_Arab", "snd", "Indian"),
    ("it", "Italian", "Italiano", "ita_Latn", "ita", "European"),
    ("nl", "Dutch", "Nederlands", "nld_Latn", "nld", "European"),
    ("pl", "Polish", "Polski", "pol_Latn", "pol", "European"),
    ("uk", "Ukrainian", "Українська", "ukr_Cyrl", "ukr", "European"),
    ("sv", "Swedish", "Svenska", "swe_Latn", "swe", "European"),
    ("da", "Danish", "Dansk", "dan_Latn", "dan", "European"),
    ("fi", "Finnish", "Suomi", "fin_Latn", "fin", "European"),
    ("no", "Norwegian", "Norsk", "nob_Latn", "nob", "European"),
    ("el", "Greek", "Ελληνικά", "ell_Grek", "ell", "European"),
    ("cs", "Czech", "Čeština", "ces_Latn", "ces", "European"),
    ("ro", "Romanian", "Română", "ron_Latn", "ron", "European"),
    ("hu", "Hungarian", "Magyar", "hun_Latn", "hun", "European"),
    ("sk", "Slovak", "Slovenčina", "slk_Latn", "slk", "European"),
    ("bg", "Bulgarian", "Български", "bul_Cyrl", "bul", "European"),
    ("hr", "Croatian", "Hrvatski", "hrv_Latn", "hrv", "European"),
    ("sr", "Serbian", "Српски", "srp_Cyrl", "srp", "European"),
    ("sl", "Slovenian", "Slovenščina", "slv_Latn", "slv", "European"),
    ("lt", "Lithuanian", "Lietuvių", "lit_Latn", "lit", "European"),
    ("lv", "Latvian", "Latviešu", "lvs_Latn", "lvs", "European"),
    ("et", "Estonian", "Eesti", "est_Latn", "est", "European"),
    ("ca", "Catalan", "Català", "cat_Latn", "cat", "European"),
    ("eu", "Basque", "Euskara", "eus_Latn", "eus", "European"),
    ("gl", "Galician", "Galego", "glg_Latn", "glg", "European"),
    ("is", "Icelandic", "Íslenska", "isl_Latn", "isl", "European"),
    ("cy", "Welsh", "Cymraeg", "cym_Latn", "cym", "European"),
    ("mt", "Maltese", "Malti", "mlt_Latn", "mlt", "European"),
    ("sq", "Albanian", "Shqip", "als_Latn", "sqi", "European"),
    ("mk", "Macedonian", "Македонски", "mkd_Cyrl", "mkd", "European"),
    ("be", "Belarusian", "Беларуская", "bel_Cyrl", "bel", "European"),
    ("th", "Thai", "ไทย", "tha_Thai", "tha", "Asian"),
    ("vi", "Vietnamese", "Tiếng Việt", "vie_Latn", "vie", "Asian"),
    ("id", "Indonesian", "Bahasa Indonesia", "ind_Latn", "ind", "Asian"),
    ("ms", "Malay", "Bahasa Melayu", "zsm_Latn", "zsm", "Asian"),
    ("tl", "Filipino", "Filipino", "tgl_Latn", "tgl", "Asian"),
    ("my", "Burmese", "မြန်မာ", "mya_Mymr", "mya", "Asian"),
    ("km", "Khmer", "ខ្មែរ", "khm_Khmr", "khm", "Asian"),
    ("lo", "Lao", "ລາວ", "lao_Laoo", "lao", "Asian"),
    ("mn", "Mongolian", "Монгол", "khk_Cyrl", "khk", "Asian"),
    ("kk", "Kazakh", "Қазақ", "kaz_Cyrl", "kaz", "Asian"),
    ("uz", "Uzbek", "Oʻzbek", "uzn_Latn", "uzn", "Asian"),
    ("tr", "Turkish", "Türkçe", "tur_Latn", "tur", "Asian"),
    ("az", "Azerbaijani", "Azərbaycan", "azj_Latn", "azj", "Asian"),
    ("ka", "Georgian", "ქართული", "kat_Geor", "kat", "Asian"),
    ("hy", "Armenian", "Հայերեն", "hye_Armn", "hye", "Asian"),
    ("he", "Hebrew", "עברית", "heb_Hebr", "heb", "Middle East & Africa"),
    ("fa", "Persian", "فارسی", "pes_Arab", "fas", "Middle East & Africa"),
    ("ps", "Pashto", "پښتو", "pbt_Arab", "pus", "Middle East & Africa"),
    ("am", "Amharic", "አማርኛ", "amh_Ethi", "amh", "Middle East & Africa"),
    ("sw", "Swahili", "Kiswahili", "swh_Latn", "swh", "Middle East & Africa"),
    ("ha", "Hausa", "Hausa", "hau_Latn", "hau", "Middle East & Africa"),
    ("yo", "Yoruba", "Yorùbá", "yor_Latn", "yor", "Middle East & Africa"),
    ("so", "Somali", "Soomaali", "som_Latn", "som", "Middle East & Africa"),
    ("af", "Afrikaans", "Afrikaans", "afr_Latn", "afr", "Middle East & Africa"),
    ("ht", "Haitian Creole", "Kreyòl ayisyen", "hat_Latn", "hat", "Other"),
    ("jw", "Javanese", "Basa Jawa", "jav_Latn", "jav", "Other"),
    ("su", "Sundanese", "Basa Sunda", "sun_Latn", "sun", "Other"),
    ("mg", "Malagasy", "Malagasy", "plt_Latn", "plt", "Other"),
    ("mi", "Māori", "Māori", "mri_Latn", "mri", "Other"),
    ("sn", "Shona", "chiShona", "sna_Latn", "sna", "Other"),
    ("tg", "Tajik", "Тоҷикӣ", "tgk_Cyrl", "tgk", "Other"),
    ("tk", "Turkmen", "Türkmen", "tuk_Latn", "tuk", "Other"),
    ("tt", "Tatar", "Татар", "tat_Cyrl", "tat", "Other"),
    ("ba", "Bashkir", "Башҡорт", "bak_Cyrl", "bak", "Other"),
    ("yi", "Yiddish", "ייִדיש", "ydd_Hebr", "ydd", "Other"),
    ("lb", "Luxembourgish", "Lëtzebuergesch", "ltz_Latn", "ltz", "Other"),
    ("oc", "Occitan", "Occitan", "oci_Latn", "oci", "Other"),
    ("ln", "Lingala", "Lingála", "lin_Latn", "lin", "Other"),
    ("la", "Latin", "Latina", "lat_Latn", "lat", "Other"),
    ("bo", "Tibetan", "བོད་སྐད་", "bod_Tibt", "bod", "Other"),
)

# Native male/female Piper voices already shipped with the POC.
_PIPER = {
    "en": {
        "male": {"engine": "piper", "voice": "en_US-hfc_male-medium",
                 "repo_path": "en/en_US/hfc_male/medium"},
        "female": {"engine": "piper", "voice": "en_US-hfc_female-medium",
                   "repo_path": "en/en_US/hfc_female/medium"},
    },
    "hi": {
        "male": {"engine": "piper", "voice": "hi_IN-pratham-medium",
                 "repo_path": "hi/hi_IN/pratham/medium"},
        "female": {"engine": "piper", "voice": "hi_IN-priyamvada-medium",
                   "repo_path": "hi/hi_IN/priyamvada/medium"},
    },
}

PRELOAD_TTS = ("en", "ta", "hi")


@dataclass(frozen=True)
class Language:
    code: str
    name: str
    native: str
    nllb: str
    mms: str
    group: str

    @property
    def label(self) -> str:
        return self.name if self.native == self.name else f"{self.name} ({self.native})"

    @property
    def voices(self) -> dict:
        if self.code in _PIPER:
            return _PIPER[self.code]
        model = f"facebook/mms-tts-{self.mms}"
        return {
            "female": {"engine": "mms", "model": model},
            "male": {"engine": "mms", "model": model, "transform": "male"},
        }

    def as_dict(self) -> dict:
        return {"code": self.code, "name": self.name, "native": self.native,
                "label": self.label, "group": self.group}


CATALOG: tuple[Language, ...] = tuple(Language(*row) for row in _ROWS)
BY_CODE: dict[str, Language] = {lang.code: lang for lang in CATALOG}


def source_languages(whisper_model: str, asr_ta: str, asr_hi: str) -> dict[str, dict]:
    out: dict[str, dict] = {}
    for lang in CATALOG:
        if lang.code == "ta":
            asr = asr_ta
        elif lang.code == "hi":
            asr = asr_hi
        else:
            asr = whisper_model
        out[lang.code] = {"name": lang.name, "asr": asr}
    return out


def target_languages() -> dict[str, dict]:
    return {lang.code: {"name": lang.name, "nllb": lang.nllb, "voices": lang.voices}
            for lang in CATALOG}


def whisper_to_nllb() -> dict[str, str]:
    return {lang.code: lang.nllb for lang in CATALOG}
