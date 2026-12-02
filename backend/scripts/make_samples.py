"""Create English sample WAVs (16 kHz mono) using the Windows built-in SAPI voice.

They are used by the /demo page (to test the extension without a meeting) and
by scripts/ws_client_test.py (end-to-end test of the backend).
"""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

OUT = Path(__file__).resolve().parent.parent / "samples"
POWERSHELL = str(Path(os.environ.get("SystemRoot", r"C:\Windows"))
                 / "System32" / "WindowsPowerShell" / "v1.0" / "powershell.exe")

# name -> (gender of the Windows voice, text). Male = "David", female = "Zira".
SAMPLES = {
    "01_standup_male.wav": ("male",
        "Good morning everyone. Yesterday I finished the login page. "
        "Today I will work on the payment module. I have no blockers."
    ),
    "04_design_female.wav": ("female",
        "Hello team. I shared the new design in the chat. "
        "Please give your feedback by tomorrow. Thank you for joining today."
    ),
    "02_release_female.wav": ("female",
        "The release is planned for Friday. Please review the pull request before Thursday evening. "
        "If you find any bugs, create a ticket and assign it to me."
    ),
    "03_meeting_male.wav": ("male",
        "Can everyone hear me clearly? Let us start the meeting. "
        "We need to discuss the customer feedback and the new design."
    ),
}


def main() -> None:
    if sys.platform != "win32":
        sys.exit("This helper uses Windows SAPI. On other systems, record any English WAV into backend/samples/.")
    OUT.mkdir(exist_ok=True)
    for old in OUT.glob("0*.wav"):
        old.unlink()
    for name, (gender, text) in SAMPLES.items():
        path = OUT / name
        ps = (
            "Add-Type -AssemblyName System.Speech;"
            "$s = New-Object System.Speech.Synthesis.SpeechSynthesizer;"
            f"$s.SelectVoiceByHints([System.Speech.Synthesis.VoiceGender]::{gender.title()});"
            "$s.Rate = 0;"
            "$fmt = New-Object System.Speech.AudioFormat.SpeechAudioFormatInfo(16000, "
            "[System.Speech.AudioFormat.AudioBitsPerSample]::Sixteen, "
            "[System.Speech.AudioFormat.AudioChannel]::Mono);"
            f"$s.SetOutputToWaveFile('{path}', $fmt);"
            f"$s.Speak(\"{text}\");$s.Dispose()"
        )
        subprocess.run([POWERSHELL, "-NoProfile", "-Command", ps], check=True)
        print("wrote", path)


# Tamil / Hindi test speech, synthesised with the POC's own TTS voices
# (needs the models from download_models.py). Synthetic speech is cleaner than
# real speech, so treat accuracy on these clips as an upper bound.
INDIC = {
    "ta": ["இன்று நான் கட்டண தொகுதியில் வேலை செய்வேன்.", "நாளை மாலைக்குள் உங்கள் கருத்தை அனுப்புங்கள்.",
           "வாடிக்கையாளர் கருத்துக்களை நாம் விவாதிக்க வேண்டும்."],
    "hi": ["आज मैं भुगतान मॉड्यूल पर काम करूंगा।", "कृपया कल शाम तक अपनी प्रतिक्रिया भेजें।",
           "हमें ग्राहक की प्रतिक्रिया पर चर्चा करनी है।"],
}


def make_indic() -> None:
    import wave
    from math import gcd

    import numpy as np
    from scipy.signal import resample_poly

    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from app import config
    from app.tts import build_voice

    for prefix, lang in (("15", "ta"), ("16", "hi")):
        for gender in ("male", "female"):
            voice = build_voice(config.TARGET_LANGUAGES[lang]["voices"][gender])
            parts = []
            for text in INDIC[lang]:
                audio, sr, _ = voice.render(text)
                g = gcd(16000, sr)
                parts += [resample_poly(audio, 16000 // g, sr // g), np.zeros(8000)]
            pcm = (np.clip(np.concatenate(parts), -1, 1) * 0.8 * 32767).astype(np.int16)
            path = OUT / f"{prefix}_{lang}_{gender}.wav"
            with wave.open(str(path), "wb") as w:
                w.setnchannels(1)
                w.setsampwidth(2)
                w.setframerate(16000)
                w.writeframes(pcm.tobytes())
            print("wrote", path)


if __name__ == "__main__":
    main()
    try:
        make_indic()
    except Exception as exc:  # models not downloaded yet
        print(f"Skipped Tamil/Hindi samples ({exc}). Run download_models.py first.")
