// Offscreen document: captures the tab audio, keeps the user hearing the
// meeting (at a controllable volume), streams 16 kHz PCM to the local service
// and plays the translated speech back in order.
import type { Caption, OffscreenEvent, Phase, Settings } from "./shared.js";

let settings: Settings;
let stream: MediaStream | null = null;
let ctx: AudioContext | null = null;
let worklet: AudioWorkletNode | null = null;
let originalGain: GainNode | null = null;
let translatedGain: GainNode | null = null;
let ws: WebSocket | null = null;
let active = false;
let paused = false;
let serviceConnected = false;
/** Their speech is already in the language you hear — play it at full volume. */
let hearOriginal = false;
let audioUnlocked = false;
let playhead = 0;
let reconnectTimer: number | undefined;
let reconnectDelay = 1000;
const playing = new Set<AudioBufferSourceNode>();

const DUCK_FACTOR = 0.25;
const CATCHUP_SOFT_S = 1.5; // queued translated speech (s) before speeding up 8%
const CATCHUP_HARD_S = 3.5; // ... before speeding up 15%

type EventBody = OffscreenEvent extends infer E ? (E extends OffscreenEvent ? Omit<E, "source"> : never) : never;

function emit(ev: EventBody): void {
  chrome.runtime.sendMessage({ source: "offscreen", ...ev }).catch(() => {});
}
const setPhase = (phase: Phase, message = "") => emit({ type: "phase", phase, message });

// ----------------------------------------------------------- audio graph
async function start(streamId: string, s: Settings): Promise<void> {
  await stop();
  settings = s;
  active = true;
  paused = false;
  try {
    stream = await navigator.mediaDevices.getUserMedia({
      audio: { mandatory: { chromeMediaSource: "tab", chromeMediaSourceId: streamId } } as unknown as MediaTrackConstraints,
      video: false,
    });
  } catch (e) {
    active = false;
    emit({ type: "ended", message: `Could not capture tab audio: ${(e as Error).message}` });
    return;
  }

  ctx = new AudioContext({ latencyHint: "interactive" });
  await unlockAudio(ctx);
  const source = ctx.createMediaStreamSource(stream);

  // Capturing a tab mutes it for the user, so route the original audio back out.
  originalGain = ctx.createGain();
  originalGain.gain.value = settings.originalVolume;
  source.connect(originalGain).connect(ctx.destination);

  translatedGain = ctx.createGain();
  translatedGain.gain.value = settings.translatedVolume;
  translatedGain.connect(ctx.destination);

  await ctx.audioWorklet.addModule(chrome.runtime.getURL("pcm-worklet.js"));
  worklet = new AudioWorkletNode(ctx, "pcm-capture", { numberOfInputs: 1, numberOfOutputs: 0 });
  worklet.port.onmessage = (e: MessageEvent<ArrayBuffer>) => {
    if (!paused && ws?.readyState === WebSocket.OPEN) ws.send(e.data);
  };
  source.connect(worklet);

  stream.getAudioTracks()[0]?.addEventListener("ended", () => {
    emit({ type: "ended", message: "Tab audio capture ended." });
  });

  connect();
}

async function stop(): Promise<void> {
  active = false;
  serviceConnected = false;
  hearOriginal = false;
  audioUnlocked = false;
  clearTimeout(reconnectTimer);
  if (ws) {
    ws.onclose = null;
    try {
      if (ws.readyState === WebSocket.OPEN) ws.send(JSON.stringify({ type: "flush" }));
      ws.close();
    } catch { /* ignore */ }
    ws = null;
  }
  stopTranslatedAudio();
  stream?.getTracks().forEach((t) => t.stop());
  stream = null;
  worklet?.disconnect();
  worklet = null;
  if (ctx) await ctx.close().catch(() => {});
  ctx = null;
  originalGain = translatedGain = null;
}

function stopTranslatedAudio(): void {
  for (const node of playing) {
    try { node.stop(); } catch { /* already stopped */ }
  }
  playing.clear();
  playhead = 0;
}

function originalLevel(): number {
  // Paused, translator offline, or they already speak your language: hear them clearly.
  if (paused || !serviceConnected || hearOriginal) return 1;
  return settings.originalVolume;
}

// Offscreen audio starts suspended, which mutes the meeting for you while the
// other person still hears you. Resume it and keep the context awake.
async function unlockAudio(context: AudioContext): Promise<void> {
  if (context.state === "suspended") await context.resume().catch(() => {});
  if (audioUnlocked) return;
  audioUnlocked = true;
  const keep = context.createGain();
  keep.gain.value = 0;
  const osc = context.createOscillator();
  osc.connect(keep).connect(context.destination);
  osc.start();
  context.onstatechange = () => {
    if (context.state === "suspended") context.resume().catch(() => {});
  };
}

function applyMix(): void {
  if (!ctx || !originalGain || !translatedGain) return;
  const now = ctx.currentTime;
  const ducked = settings.duck && playing.size > 0 && !paused;
  originalGain.gain.setTargetAtTime(originalLevel() * (ducked ? DUCK_FACTOR : 1), now, 0.08);
  translatedGain.gain.setTargetAtTime(settings.translatedVolume, now, 0.05);
}

async function playWav(base64: string): Promise<void> {
  if (!ctx || !translatedGain || !base64 || paused) return;
  await unlockAudio(ctx);
  const bytes = Uint8Array.from(atob(base64), (c) => c.charCodeAt(0));
  const buffer = await ctx.decodeAudioData(bytes.buffer);
  const node = ctx.createBufferSource();
  node.buffer = buffer;
  node.connect(translatedGain);
  // Queue phrases back-to-back so they never overlap.
  const startAt = Math.max(ctx.currentTime + 0.02, playhead);
  // Translations are often longer than the original speech. If queued speech
  // builds up, play slightly faster to catch up instead of drifting behind.
  const backlog = startAt - ctx.currentTime;
  const rate = backlog > CATCHUP_HARD_S ? 1.15 : backlog > CATCHUP_SOFT_S ? 1.08 : 1;
  node.playbackRate.value = rate;
  playhead = startAt + buffer.duration / rate;
  node.onended = () => {
    playing.delete(node);
    applyMix();
  };
  playing.add(node);
  node.start(startAt);
  applyMix();
}

// ------------------------------------------------------------- websocket
function connect(): void {
  if (!active) return;
  setPhase("connecting", "Connecting to local service…");
  const sock = new WebSocket(settings.serverUrl);
  ws = sock;

  sock.onopen = () => {
    reconnectDelay = 1000;
    serviceConnected = true;
    hearOriginal = false;
    applyMix();
    sendConfig();
  };

  sock.onmessage = (e) => {
    const msg = JSON.parse(e.data as string);
    switch (msg.type) {
      case "ready":
        break;
      case "config_ok":
        if (!paused) setPhase("running");
        break;
      case "segment":
        emit({ type: "stats", queue: msg.queue });
        break;
      case "dropped":
        emit({ type: "stats", dropped: 1 });
        break;
      case "caption": {
        // Already your language: hear their voice. Otherwise the translation follows.
        hearOriginal = !!msg.skipped_translation;
        applyMix();
        // Stage 1: subtitles arrive before the translated speech is synthesised.
        const caption: Caption = {
          id: msg.id,
          original: msg.original,
          translated: msg.translated,
          sourceLang: msg.source_lang,
          targetLang: msg.target_lang,
          latencyMs: msg.latency_ms,
          gender: msg.gender,
          f0Hz: msg.f0_hz,
          speaker: msg.speaker,
          timings: msg.timings_ms,
        };
        emit({ type: "caption", caption });
        break;
      }
      case "audio":
        // Stage 2: translated speech in the voice matching the speaker. Own-voice
        // mode streams a phrase in several parts; they queue back-to-back.
        if (!msg.part) emit({ type: "audio", id: msg.id, latencyMs: msg.latency_ms, ttsMs: msg.tts_ms });
        playWav(msg.audio).catch((err) => console.error("Playback failed", err));
        break;
      case "error":
        console.warn("Service error:", msg.message);
        break;
    }
  };

  sock.onclose = () => {
    if (!active || ws !== sock) return;
    serviceConnected = false;
    hearOriginal = true;
    applyMix();
    setPhase("error", `Translator offline at ${settings.serverUrl}. You still hear them. Retrying…`);
    reconnectTimer = setTimeout(connect, reconnectDelay) as unknown as number;
    reconnectDelay = Math.min(reconnectDelay * 2, 10000);
  };
}

function sendConfig(): void {
  if (ws?.readyState === WebSocket.OPEN) {
    ws.send(JSON.stringify({
      type: "config", target: settings.target, source: settings.source, voice: settings.voice,
      own_voice: settings.ownVoice, latency: settings.latency,
    }));
  }
}

// -------------------------------------------------------------- commands
chrome.runtime.onMessage.addListener((msg) => {
  if (msg?.target !== "offscreen") return false;
  switch (msg.type) {
    case "start":
      start(msg.streamId, msg.settings);
      break;
    case "stop":
      stop();
      break;
    case "pause":
      paused = true;
      if (ws?.readyState === WebSocket.OPEN) ws.send(JSON.stringify({ type: "flush" }));
      stopTranslatedAudio();
      applyMix();
      break;
    case "resume":
      paused = false;
      applyMix();
      break;
    case "settings": {
      const langChanged = msg.settings.target !== settings?.target || msg.settings.source !== settings?.source
        || msg.settings.voice !== settings?.voice || msg.settings.ownVoice !== settings?.ownVoice
        || msg.settings.latency !== settings?.latency;
      settings = msg.settings;
      if (langChanged) {
        stopTranslatedAudio();
        sendConfig();
      }
      applyMix();
      break;
    }
  }
  return false;
});
