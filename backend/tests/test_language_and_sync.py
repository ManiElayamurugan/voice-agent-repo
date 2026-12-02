import numpy as np

from app import config
from app.stt import LanguageTracker
from app.tts import Voice


def test_language_becomes_sticky_after_two_agreeing_checks():
    t = LanguageTracker(recheck_every=4)
    assert t.needs_check("male")
    t.observe("ta"); t.used("male")
    assert t.needs_check("male")          # one observation is not enough
    t.observe("ta"); t.used("male")
    assert not t.needs_check("male")      # now sticky
    assert t.language == "ta"


def test_language_rechecked_periodically_and_on_speaker_change():
    t = LanguageTracker(recheck_every=3)
    for _ in range(2):
        t.observe("hi"); t.used("female")  # since_check = 1
    t.used("female")                       # 2
    assert not t.needs_check("female")
    t.used("female")                       # 3
    assert t.needs_check("female")        # periodic re-check
    t.observe("hi"); t.used("female")
    assert t.needs_check("male")          # voice changed -> maybe another speaker


def test_language_switch_resets_streak():
    t = LanguageTracker()
    for _ in range(2):
        t.observe("en"); t.used(None)
    t.observe("ta")
    assert t.language == "ta" and t.streak == 1 and t.needs_check(None)


class FakeEngine:
    name = "fake"

    def __init__(self):
        self.rates = []

    def synthesize(self, text, rate=1.0):
        self.rates.append(rate)
        sr = 16000
        return np.ones(int(len(text) * 0.08 * sr / rate), dtype=np.float32) * 0.1, sr


def test_speech_is_sped_up_to_fit_the_original_but_capped():
    v = Voice(FakeEngine())
    text = "x" * 50                                   # ~4 s at rate 1
    for _ in range(10):                               # learn seconds per character
        v.render(text)
    _, _, rate = v.render(text, target_s=3.2)
    assert 1.15 < rate < 1.35
    _, _, rate = v.render(text, target_s=1.0)
    assert rate == config.MAX_SPEAKING_RATE           # capped for intelligibility
    _, _, rate = v.render(text, target_s=10.0)
    assert rate == 1.0                                # never slowed down


def test_looping_detector():
    from app.stt import _looping

    assert _looping([1, 2, 3, 4] * 5)
    assert not _looping(list(range(40)))
    assert not _looping([7, 7, 7])


def test_every_phrase_mode_and_low_confidence_switch_ignored():
    t = LanguageTracker(recheck_every=1, min_confidence=0.6)
    assert t.needs_check("male")
    t.observe("en", 0.9); t.used("male")
    assert t.needs_check("male")          # checks every phrase
    t.observe("ta", 0.4)                  # unsure -> keep English
    assert t.language == "en"
    t.observe("ta", 0.95)                 # confident -> switch
    assert t.language == "ta"


def test_lid_context_accumulates_and_resets_on_voice_change():
    t = LanguageTracker()
    sr = config.SAMPLE_RATE
    chunk = np.ones(sr, dtype=np.float32)            # 1 s
    assert t.lid_audio(chunk, "male").size == sr
    t.remember(chunk); t.used("male")
    t.remember(chunk); t.used("male")
    assert t.lid_audio(chunk, "male").size == int(config.LID_CONTEXT_S * sr)   # capped context
    assert t.lid_audio(chunk, "female").size == sr   # new voice -> fresh context


def test_lid_context_never_cuts_the_current_phrase():
    t = LanguageTracker()
    long_phrase = np.ones(int((config.LID_CONTEXT_S + 1) * config.SAMPLE_RATE), dtype=np.float32)
    assert t.lid_audio(long_phrase, None).size == long_phrase.size
