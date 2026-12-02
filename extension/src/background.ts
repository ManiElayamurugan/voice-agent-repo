// Service worker: owns session state, the offscreen document and the overlay.
import {
  EMPTY_STATE, LANGUAGES, loadSettings, saveSettings,
  type OffscreenEvent, type PopupCommand, type SessionState, type Settings,
} from "./shared.js";

const MAX_CAPTIONS = 30;
let state: SessionState = structuredClone(EMPTY_STATE);

// The service worker can be suspended at any time; keep state in session storage.
const restored = chrome.storage.session.get("state").then((r) => {
  if (r.state) state = r.state as SessionState;
});

async function setState(patch: Partial<SessionState>): Promise<void> {
  state = { ...state, ...patch };
  await chrome.storage.session.set({ state });
  chrome.runtime.sendMessage({ source: "sw", type: "state", state }).catch(() => {});
  await updateBadge();
}

async function updateBadge(): Promise<void> {
  const text = state.phase === "running" ? "ON" : state.phase === "paused" ? "II"
    : state.phase === "connecting" ? "…" : state.phase === "error" ? "!" : "";
  const color = state.phase === "running" ? "#d93025" : state.phase === "error" ? "#b06000" : "#5f6368";
  await chrome.action.setBadgeText({ text });
  await chrome.action.setBadgeBackgroundColor({ color });
}

// ---------------------------------------------------------------- offscreen
async function ensureOffscreen(): Promise<void> {
  const contexts = await chrome.runtime.getContexts({
    contextTypes: [chrome.runtime.ContextType.OFFSCREEN_DOCUMENT],
  });
  if (contexts.length) return;
  await chrome.offscreen.createDocument({
    url: "offscreen.html",
    reasons: [chrome.offscreen.Reason.USER_MEDIA, chrome.offscreen.Reason.AUDIO_PLAYBACK],
    justification: "Capture meeting tab audio for local translation and play translated speech.",
  });
}

async function closeOffscreen(): Promise<void> {
  const contexts = await chrome.runtime.getContexts({
    contextTypes: [chrome.runtime.ContextType.OFFSCREEN_DOCUMENT],
  });
  if (contexts.length) await chrome.offscreen.closeDocument();
}

function toOffscreen(msg: Record<string, unknown>): Promise<unknown> {
  return chrome.runtime.sendMessage({ target: "offscreen", ...msg }).catch(() => undefined);
}

// ------------------------------------------------------------------ overlay
async function showOverlay(tabId: number, settings: Settings): Promise<void> {
  if (!settings.overlay) return;
  try {
    await chrome.scripting.insertCSS({ target: { tabId }, files: ["content.css"] });
    await chrome.scripting.executeScript({ target: { tabId }, files: ["content.js"] });
    await toOverlay(tabId, { type: "show", language: LANGUAGES[settings.target] });
  } catch (e) {
    console.warn("Overlay injection failed (subtitles still shown in popup):", e);
  }
}

function toOverlay(tabId: number | null, msg: Record<string, unknown>): Promise<unknown> {
  if (tabId == null) return Promise.resolve();
  return chrome.tabs.sendMessage(tabId, { target: "overlay", ...msg }).catch(() => undefined);
}

// ----------------------------------------------------------------- commands
async function start(tabId: number, streamId: string, tabTitle: string): Promise<void> {
  const settings = await loadSettings();
  await setState({
    ...structuredClone(EMPTY_STATE), phase: "connecting", tabId, tabTitle,
    message: "Connecting to local service…",
  });
  await ensureOffscreen();
  await showOverlay(tabId, settings);
  await toOffscreen({ type: "start", streamId, settings });
}

async function stop(message = ""): Promise<void> {
  const tabId = state.tabId;
  await toOffscreen({ type: "stop" });
  await closeOffscreen();
  await toOverlay(tabId, { type: "hide" });
  await setState({ phase: "idle", tabId: null, message, stats: { ...state.stats, queue: 0 } });
}

async function handleCommand(msg: PopupCommand): Promise<unknown> {
  await restored;
  switch (msg.cmd) {
    case "getState":
      return state;
    case "start":
      await start(msg.tabId, msg.streamId, msg.tabTitle);
      return state;
    case "pause":
      await toOffscreen({ type: "pause" });
      await toOverlay(state.tabId, { type: "status", text: "Paused – original audio" });
      await setState({ phase: "paused", message: "Paused. You hear the original audio." });
      return state;
    case "resume":
      await toOffscreen({ type: "resume" });
      await toOverlay(state.tabId, { type: "status", text: "" });
      await setState({ phase: "running", message: "" });
      return state;
    case "stop":
      await stop();
      return state;
    case "settings": {
      await saveSettings(msg.settings);
      if (state.phase !== "idle") {
        await toOffscreen({ type: "settings", settings: msg.settings });
        await toOverlay(state.tabId, { type: "language", language: LANGUAGES[msg.settings.target] });
      }
      return state;
    }
  }
}

async function handleOffscreenEvent(ev: OffscreenEvent): Promise<void> {
  await restored;
  switch (ev.type) {
    case "phase":
      // Don't let a late "running" from the socket override a user pause.
      if (state.phase === "paused" && ev.phase === "running") return;
      await setState({ phase: ev.phase, message: ev.message ?? "" });
      if (ev.phase === "error") {
        await toOverlay(state.tabId, { type: "status", text: "Translator offline — you still hear them" });
      } else if (ev.phase === "running") {
        await toOverlay(state.tabId, { type: "status", text: "" });
      }
      return;
    case "caption": {
      const c = ev.caption;
      await setState({
        captions: [c, ...state.captions].slice(0, MAX_CAPTIONS),
        stats: { ...state.stats, phrases: state.stats.phrases + 1 },
      });
      await toOverlay(state.tabId, { type: "caption", caption: c });
      return;
    }
    case "audio": {
      // Average "phrase detected -> translated speech ready" over voiced phrases.
      const voiced = state.captions.filter((c) => c.audioLatencyMs != null).length + 1;
      const avg = Math.round((state.stats.avgLatencyMs * (voiced - 1) + ev.latencyMs) / voiced);
      await setState({
        captions: state.captions.map((c) => (c.id === ev.id ? { ...c, audioLatencyMs: ev.latencyMs } : c)),
        stats: { ...state.stats, avgLatencyMs: avg },
      });
      return;
    }
    case "stats":
      await setState({
        stats: {
          ...state.stats,
          queue: ev.queue ?? state.stats.queue,
          dropped: state.stats.dropped + (ev.dropped ?? 0),
        },
      });
      return;
    case "ended":
      await stop(ev.message);
      return;
  }
}

chrome.runtime.onMessage.addListener((msg, _sender, sendResponse) => {
  if (msg?.source === "offscreen") {
    handleOffscreenEvent(msg as OffscreenEvent);
    return false;
  }
  if (msg?.cmd) {
    handleCommand(msg as PopupCommand)
      .then(sendResponse)
      .catch((e) => sendResponse({ error: String(e?.message ?? e) }));
    return true; // async response
  }
  return false;
});

chrome.tabs.onRemoved.addListener(async (tabId) => {
  await restored;
  if (tabId === state.tabId) await stop("Meeting tab was closed.");
});

chrome.runtime.onStartup.addListener(() => chrome.storage.session.clear());
chrome.runtime.onInstalled.addListener(() => updateBadge());
