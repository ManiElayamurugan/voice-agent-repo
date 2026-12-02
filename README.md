# LinguaBridge – Free POC

**Speak your language. Connect with the world.**

LinguaBridge is a Chrome extension (Manifest V3) that captures the audio of a meeting tab (Google Meet first, then Zoom Web and Teams Web). It translates the speech **locally**, between **English, Tamil and Hindi in any direction**, shows subtitles, and plays the translated speech to *you only*. It detects the speaker's language automatically, answers a male speaker with a male voice and a female speaker with a female voice, and can optionally imitate the speaker's own voice. It uses no paid APIs, and no audio leaves the computer.

```
Meeting tab ──tabCapture──▶ Offscreen doc (Web Audio + AudioWorklet, 16 kHz PCM16)
                                 │  WebSocket ws://127.0.0.1:8765/ws
                                 ▼
                       FastAPI local service
   segmenter ── balanced: whole phrases at pauses │ low: ~1–2 s chunks while speaking
   stage 1:  speaker pitch → male/female
             language ID (Whisper tiny, EN/TA/HI, rolling context)
             speech recognition: Whisper base (EN) / fine-tuned Whisper small (TA, HI)
               └ "short window" encoding: phrase + 4 s padding instead of 30 s (3–7× faster)
             NLLB-200 translation ──▶ subtitles sent immediately
   stage 2:  TTS in the matching voice, sped up to fit the original phrase length
               English: Piper hfc_male / hfc_female      Hindi: Piper pratham / priyamvada
               Tamil:   MMS-TTS (ONNX) ♀, ♂ via WORLD pitch + formant shift
             [optional] OpenVoice v2 → re-voiced as the speaker, streamed in parts
                                 │
                 subtitles + WAV ◀┘──▶ popup, page overlay, local playback
```

## Latency (i7-8700, CPU only, no GPU)

Measured with `scripts/ws_client_test.py`, which streams audio in real time like the extension, from the moment a phrase is complete. Medians:

| Direction | Mode | Subtitle | Translated speech |
|---|---|---|---|
| Tamil → English | balanced | ~0.9 s | ~1.0 s |
| Tamil → English | **low** | ~0.66 s | **~0.7 s** |
| Hindi → English | balanced | ~1.0 s | ~1.1 s |
| Hindi → English | **low** | ~0.66 s | **~0.73 s** |
| English → Tamil | either | ~0.5 s | ~0.9–1.0 s |
| English → Hindi | either | ~0.53 s | ~0.64 s |
| Own-voice mode | balanced | same | +0.2–0.4 s |

**What "phrase complete" means:**
* **Balanced** waits for a 400 ms pause, or cuts at the first short pause after 3.5 s. It gives the best translations.
* **Low** ("translate while speaking") cuts ~1–2 s chunks at tiny pauses, so translation starts while the person is still talking. The listener stays roughly *one chunk + ~0.7 s* behind the speaker. Each chunk is translated with less context, so sentences can come out less natural.

**How the delay was brought down:**

| Change | Effect |
|---|---|
| Whisper "short window" decoding (encode the phrase + 4 s padding, not a fixed 30 s window) | Tamil/Hindi recognition 2.3 s → 0.65 s; English 0.53 s → 0.08 s |
| Language ID with the same short window | 0.31 s → 0.04–0.06 s, and more accurate |
| Subtitles sent before speech is synthesised | Text appears ~0.1–0.6 s earlier |
| STT and TTS stages overlap; MMS-TTS and OpenVoice run on ONNX Runtime | ~2× faster synthesis and conversion |
| Translated speech sped up (up to 1.3×) to fit the original duration | Speech no longer piles up over a long meeting. This was the most likely cause of 4–5 s delays. |
| Own-voice output streamed in parts | Playback starts before the whole phrase is converted |

**Why it can't be "zero":**
* Every phrase still needs recognition (~0.1–0.7 s), translation (~0.2–0.4 s) and synthesis (~0.1–0.6 s) on the CPU.
* Translation also needs context. Tamil and Hindi put the verb at the end, so an English sentence can't be completed before the speaker has said it.

**Going further:**
* A GPU (CUDA) runs the same pipeline in roughly 0.2–0.4 s.
* AI4Bharat IndicConformer (MIT; needs a free Hugging Face login to download) is a faster, more accurate Tamil/Hindi recogniser.

## Accuracy notes

* **Speech recognition:** stock Whisper is weak on Tamil and writes Hindi in Urdu script, so Tamil and Hindi use Whisper-small models fine-tuned on Indian speech (vasista22, IIT Madras, Apache-2.0). Measured character error rate (CER) on the test clips:

  | Model | Hindi CER | Tamil CER | Time |
  |---|---|---|---|
  | Whisper `base` | 102% (wrong script) | 35% | 0.7 s |
  | OpenAI `small` | 19% | 28% | 2.3 s |
  | **Fine-tuned `small`** | **2%** | **22%** | 2.3 s, or 0.65 s with the short window |

  Short-window decoding costs at most about 1 character per phrase. If the output looks like a runaway loop, that phrase is re-decoded with the full window.
* **Language ID:** the model only chooses between English, Tamil and Hindi, so Hindi is never mistaken for Urdu, and Tamil never for Malayalam. It runs on the phrase plus the speaker's previous ~3 s of speech.
  * Switching away from an established language needs ≥75% confidence, or ≥50% right after the voice changes, which usually means a new speaker.
  * In tests, every phrase of an English → Tamil → Hindi conversation was labelled correctly. In low-latency mode, the first ~1 s chunk of a new stream can be mislabelled.
* **Translation:** NLLB-200 (600M), beam 2, sentence by sentence. It keeps the meaning of normal meeting speech. Technical words are sometimes taken literally ("bugs" → insects), and tone and context across sentences are not modelled.
* **The test speech is synthetic** (Windows SAPI for English, the POC's own TTS for Tamil and Hindi). Real meeting audio, with accents, noise, compression and overlapping speakers, will score lower.

## Voices

* **Gender matching:** each phrase's median pitch (WORLD vocoder) picks a male or female voice; below 160 Hz is treated as male. It was correct on all natural male/female test voices. Unusually deep female or high male voices can get the other voice; the popup can force one.
* **Speaker's own voice** (experimental, off by default, asks you to confirm consent):
  1. The gender-matched TTS output is converted to the speaker's timbre with the **OpenVoice v2** tone-colour converter (MIT licence, ONNX).
  2. The speaker's voice embedding comes from the meeting audio itself. The service remembers up to 8 speakers, refines each voice as they keep talking, and recognises returning speakers.
  3. Measured similarity: the same speaker scores ≥ 0.79; different speakers score 0.35–0.69. The threshold is 0.75.
  4. The result *resembles* the speaker; it is not an exact clone, and the accent comes from the TTS voice. It is played locally only and not watermarked.
  5. **Only use it with the consent of the people whose voices are imitated.**

## Project layout

| Path | What it is |
|---|---|
| `backend/app/main.py` | FastAPI app: `/ws` WebSocket (protocol documented at the top), `/health`, `/demo` |
| `backend/app/segmenter.py` | Energy-based phrase and chunk segmentation (balanced / low latency profiles) |
| `backend/app/stt.py` | Per-language Whisper recognisers, short-window decoding, language ID and tracker |
| `backend/app/translate.py` | NLLB-200 distilled 600M via CTranslate2 |
| `backend/app/tts.py` | Piper and MMS-TTS (ONNX) voices with duration fitting |
| `backend/app/voice.py` | Speaker gender from pitch; female → male transform |
| `backend/app/clone.py` | Own-voice mode: OpenVoice v2 converter, speaker tracking, streaming split |
| `backend/app/openvoice/` | Vendored OpenVoice v2 model code (MIT, see its LICENSE) |
| `backend/app/pipeline.py` | Two overlapping stages: (gender + language + STT + MT) and TTS |
| `backend/scripts/` | Model download/conversion, sample generator, end-to-end WebSocket test |
| `extension/src/` | Service worker, offscreen audio engine, AudioWorklet, popup, subtitle overlay |

## Requirements

* Windows 10/11 (macOS/Linux also work, but `setup.ps1` and the English sample generator are Windows-specific)
* Python 3.12, Node.js 18+, Google Chrome 116+
* About 7 GB of free disk space and 8 GB of RAM (the service uses ~3 GB). No GPU is needed.

## Setup (one time)

```powershell
powershell -ExecutionPolicy Bypass -File setup.ps1
```

Or do it manually:

```powershell
cd backend
py -3.12 -m venv .venv
.venv\Scripts\python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
.venv\Scripts\python -m pip install -r requirements.txt
.venv\Scripts\python scripts\download_models.py   # ~4 GB first run: downloads + converts all models
.venv\Scripts\python scripts\make_samples.py      # English (SAPI) + Tamil/Hindi test clips

cd ..\extension
npm install
npm run build                                     # -> extension\dist
```

## Run

1. **Start the local service.** Wait for `LinguaBridge ready` (about 30–40 s).
   ```powershell
   .\start-backend.ps1        # or: cd backend; .venv\Scripts\python run.py
   ```
   Check it at http://127.0.0.1:8765/health.
2. **Load the extension:** open `chrome://extensions`, turn on **Developer mode**, click **Load unpacked**, and select `extension\dist`. After code changes, click its reload button.
3. **Try it without a meeting:** open http://127.0.0.1:8765/demo, which has English, Tamil and Hindi clips. Open the popup, choose a language, click **Start translation**, and play a clip.
4. **Google Meet:** join a meeting and do the same on the Meet tab.

### Controls

* **Listen in:** English, Tamil or Hindi.
* **Speaker language:** auto-detect (the default) or fixed. Speech already in your language is shown but not re-voiced.
* **Latency:** Balanced or Lowest (translate while speaking).
* **Translated voice:** match the speaker, always male, or always female. Plus **Speaker's own voice** (experimental).
* **Start / Pause / Resume / Stop.** Pause returns you to the original audio.
* **Mix:** original audio and translated voice volume, plus a **ducking** option that lowers the original while the translation speaks.
* **Subtitles on the page:** a draggable overlay with an "active" indicator. The toolbar badge shows **ON** while capturing.

## Testing

```powershell
cd backend
.venv\Scripts\python -m pytest            # 20 unit tests
# with the service running:
.venv\Scripts\python scripts\ws_client_test.py samples\15_ta_male.wav --target en
.venv\Scripts\python scripts\ws_client_test.py samples\16_hi_female.wav --target en --latency low
.venv\Scripts\python scripts\ws_client_test.py samples\01_standup_male.wav --target ta --save out
.venv\Scripts\python scripts\ws_client_test.py samples\04_design_female.wav --target hi --own-voice
```

## Configuration (environment variables)

| Variable | Default | Meaning |
|---|---|---|
| `LB_WHISPER_MODEL` | `base` | English recogniser |
| `LB_ASR_TA` / `LB_ASR_HI` | vasista22 small models | Tamil/Hindi recognisers. Any HF Whisper model; `download_models.py` converts it. |
| `LB_ASR_SHORT_WINDOW` / `LB_ASR_PAD_FRAMES` | `1` / `400` | Short-window decoding and its padding (100 frames = 1 s) |
| `LB_LID_MODEL` | `tiny` | Language-ID model |
| `LB_LID_MIN_CONFIDENCE` / `..._NEW_VOICE` | `0.75` / `0.5` | Confidence needed to switch language (same voice / new voice) |
| `LB_LID_CONTEXT_S` | `3` | Seconds of the speaker's recent speech used for language ID |
| `LB_SEG_SILENCE_MS`, `LB_SEG_SOFT_MAX_S`, `LB_SEG_HARD_MAX_S` | `400`, `3.5`, `7` | Balanced-mode phrase boundaries. The low-latency profile is in `config.py`. |
| `LB_MAX_SPEAKING_RATE` | `1.3` | Fastest the translated speech may be sped up to stay in sync |
| `LB_MT_BEAM` | `2` | Translation beam size |
| `LB_GENDER_F0_SPLIT_HZ` | `160` | Pitch boundary between male and female voices |
| `LB_CLONE_TAU` / `LB_CLONE_SAME_SPEAKER` | `0.3` / `0.75` | Own-voice conversion strength / same-speaker threshold |
| `LB_CPU_THREADS` | half the cores | Threads per model |
| `LB_PORT` | `8765` | Service port. If you change it, also change the popup's Advanced setting. |

## Licences

* **Code and most models** are under permissive licences: Whisper (MIT), vasista22 models (Apache-2.0), Piper voices (see their model cards), OpenVoice v2 (MIT).
* **NLLB-200 and MMS-TTS are CC-BY-NC 4.0.** That's fine for an internal, non-commercial POC; a commercial product needs replacements or a licence review.

## Privacy and safety

* Audio is captured only after you click **Start**, kept in memory, and discarded. Nothing is written to disk.
* The service binds to `127.0.0.1` and rejects WebSocket connections from web pages.
* A visible indicator is shown while capturing, and **Stop** ends capture immediately.
* Get permission from meeting participants and your company before use, and explicit consent before using own-voice mode.

## Known limitations

* This is local listening translation only. Other attendees don't hear it unless they run the extension themselves.
* Tab capture receives the mixed meeting audio. Overlapping speakers are not separated.
* CPU-only latency is ~0.7–1.2 s after each phrase or chunk, not zero. See [Latency](#latency-i7-8700-cpu-only-no-gpu).
* Zoom Web and Teams Web still need validation (milestone P5).
