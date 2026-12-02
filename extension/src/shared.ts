// Types and defaults shared by the popup, service worker and offscreen document.

import { LANGUAGE_LABELS } from "./languages.js";

export type TargetLang = string;
export type SourceLang = "auto" | string;
export type LatencyMode = "balanced" | "low";
export type VoiceMode = "auto" | "male" | "female";
export type Phase = "idle" | "connecting" | "running" | "paused" | "error";

export const LANGUAGES: Record<string, string> = LANGUAGE_LABELS;

export interface Settings {
  serverUrl: string;
  target: TargetLang;
  source: SourceLang;
  /** "low" = translate while the speaker is still talking (short chunks). */
  latency: LatencyMode;
  /** "auto" = male/female voice matching the detected speaker. */
  voice: VoiceMode;
  /** Experimental: re-voice the translation to sound like the speaker (needs consent). */
  ownVoice: boolean;
  /** Volume of the original meeting audio, 0..1. */
  originalVolume: number;
  /** Lower the original audio while translated speech plays. */
  duck: boolean;
  /** Volume of the translated speech, 0..1. */
  translatedVolume: number;
  /** Show the subtitle overlay on the meeting page. */
  overlay: boolean;
  /** Bumped when a saved setting must be corrected once for existing installs. */
  settingsVersion?: number;
}

export const DEFAULT_SETTINGS: Settings = {
  serverUrl: "ws://127.0.0.1:8765/ws",
  target: "ta",
  source: "auto",
  settingsVersion: 2,
  latency: "balanced",
  voice: "auto",
  ownVoice: false,
  originalVolume: 0.35,
  duck: true,
  translatedVolume: 1,
  overlay: true,
};

export interface Caption {
  id: number;
  original: string;
  translated: string;
  sourceLang: string;
  targetLang: string;
  /** Phrase detected -> subtitle ready. */
  latencyMs: number;
  /** Phrase detected -> translated speech ready (set when audio arrives). */
  audioLatencyMs?: number;
  /** Voice gender used, and the speaker's measured pitch. */
  gender: string;
  f0Hz: number;
  /** Speaker number within the session (own-voice mode only). */
  speaker?: number;
  timings: Record<string, number>;
}

export interface SessionState {
  phase: Phase;
  tabId: number | null;
  tabTitle: string;
  message: string;
  captions: Caption[];
  stats: { phrases: number; dropped: number; avgLatencyMs: number; queue: number };
}

export const EMPTY_STATE: SessionState = {
  phase: "idle",
  tabId: null,
  tabTitle: "",
  message: "",
  captions: [],
  stats: { phrases: 0, dropped: 0, avgLatencyMs: 0, queue: 0 },
};

/** Messages the offscreen document reports to the service worker. */
export type OffscreenEvent =
  | { source: "offscreen"; type: "phase"; phase: Phase; message?: string }
  | { source: "offscreen"; type: "caption"; caption: Caption }
  | { source: "offscreen"; type: "audio"; id: number; latencyMs: number; ttsMs: number }
  | { source: "offscreen"; type: "stats"; queue?: number; dropped?: number }
  | { source: "offscreen"; type: "ended"; message: string };

/** Commands the popup sends to the service worker. */
export type PopupCommand =
  | { cmd: "getState" }
  | { cmd: "start"; tabId: number; streamId: string; tabTitle: string }
  | { cmd: "pause" }
  | { cmd: "resume" }
  | { cmd: "stop" }
  | { cmd: "settings"; settings: Settings };

export async function loadSettings(): Promise<Settings> {
  const { settings } = await chrome.storage.local.get("settings");
  const stored = (settings ?? {}) as Partial<Settings>;
  const merged: Settings = { ...DEFAULT_SETTINGS, ...stored };
  // Older installs pinned "they speak English", so other languages were never
  // heard. Hear whatever language the other person actually speaks.
  if (stored.settingsVersion !== 2) {
    merged.source = "auto";
    merged.settingsVersion = 2;
    await saveSettings(merged);
  }
  return merged;
}

export async function saveSettings(settings: Settings): Promise<void> {
  await chrome.storage.local.set({ settings });
}
