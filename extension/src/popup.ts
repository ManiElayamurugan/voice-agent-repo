import { WORLD_LANGUAGES } from "./languages.js";
import {
  loadSettings, type PopupCommand, type SessionState, type Settings, type TargetLang, type VoiceMode, type LatencyMode,
} from "./shared.js";

const $ = <T extends HTMLElement>(id: string) => document.getElementById(id) as T;

const ui = {
  phase: $("phase"),
  tabLine: $("tabLine"),
  target: $<HTMLSelectElement>("target"),
  targetFilter: $<HTMLInputElement>("targetFilter"),
  source: $<HTMLSelectElement>("source"),
  sourceFilter: $<HTMLInputElement>("sourceFilter"),
  voice: $<HTMLSelectElement>("voice"),
  latency: $<HTMLSelectElement>("latency"),
  ownVoice: $<HTMLInputElement>("ownVoice"),
  consent: $("consent"),
  consentYes: $<HTMLButtonElement>("consentYes"),
  consentNo: $<HTMLButtonElement>("consentNo"),
  start: $<HTMLButtonElement>("start"),
  pause: $<HTMLButtonElement>("pause"),
  resume: $<HTMLButtonElement>("resume"),
  stop: $<HTMLButtonElement>("stop"),
  message: $("message"),
  originalVolume: $<HTMLInputElement>("originalVolume"),
  originalVal: $("originalVal"),
  translatedVolume: $<HTMLInputElement>("translatedVolume"),
  translatedVal: $("translatedVal"),
  duck: $<HTMLInputElement>("duck"),
  overlay: $<HTMLInputElement>("overlay"),
  captions: $("captions"),
  stats: $("stats"),
  serverUrl: $<HTMLInputElement>("serverUrl"),
  check: $<HTMLButtonElement>("check"),
  health: $("health"),
};

const PHASE_LABEL = { idle: "Idle", connecting: "Connecting", running: "● Translating", paused: "Paused", error: "Problem" };

let settings: Settings;
let activeTab: chrome.tabs.Tab | undefined;

const send = <T = SessionState>(cmd: PopupCommand) => chrome.runtime.sendMessage(cmd) as Promise<T>;

function showMessage(text: string, isError = false): void {
  ui.message.hidden = !text;
  ui.message.textContent = text;
  ui.message.classList.toggle("error", isError);
}

function render(state: SessionState): void {
  ui.phase.textContent = PHASE_LABEL[state.phase];
  ui.phase.className = `pill ${state.phase}`;

  const active = state.phase !== "idle";
  const otherTab = active && state.tabId !== activeTab?.id;
  ui.start.hidden = active;
  ui.pause.hidden = !(state.phase === "running" || state.phase === "connecting" || state.phase === "error");
  ui.resume.hidden = state.phase !== "paused";
  ui.stop.hidden = !active;
  ui.tabLine.textContent = active
    ? `${otherTab ? "Translating another tab: " : "Translating: "}${state.tabTitle}`
    : `This tab: ${activeTab?.title ?? ""}`;
  showMessage(state.message, state.phase === "error");

  const s = state.stats;
  ui.stats.textContent = s.phrases
    ? `${s.phrases} phrases · voice ready in ${(s.avgLatencyMs / 1000).toFixed(1)} s avg${s.dropped ? ` · ${s.dropped} skipped` : ""}`
    : "";

  ui.captions.replaceChildren();
  if (!state.captions.length) {
    const li = document.createElement("li");
    li.className = "empty";
    li.textContent = active
      ? "Waiting for the other person. You will hear them in the language you chose."
      : "Subtitles appear here once translation starts.";
    ui.captions.append(li);
  }
  for (const c of state.captions) {
    const li = document.createElement("li");
    const o = Object.assign(document.createElement("div"), { className: "cap-orig", textContent: c.original });
    const t = Object.assign(document.createElement("div"), { className: "cap-tr", textContent: c.translated });
    const parts = Object.entries(c.timings).map(([k, v]) => `${k} ${v}ms`).join(" · ");
    const m = Object.assign(document.createElement("div"), {
      className: "cap-meta",
      textContent: `${c.speaker ? `Speaker ${c.speaker} · ` : ""}${c.gender === "female" ? "♀" : "♂"} ${c.f0Hz ? `${Math.round(c.f0Hz)} Hz · ` : ""}`
        + `${c.sourceLang} → ${c.targetLang} · text ${(c.latencyMs / 1000).toFixed(1)} s`
        + `${c.audioLatencyMs != null ? ` · voice ${(c.audioLatencyMs / 1000).toFixed(1)} s` : ""} (${parts})`,
    });
    li.append(o, t, m);
    ui.captions.append(li);
  }
}

function fillLanguageSelects(): void {
  const groups = new Map<string, typeof WORLD_LANGUAGES>();
  for (const lang of WORLD_LANGUAGES) {
    const list = groups.get(lang.group) ?? [];
    list.push(lang);
    groups.set(lang.group, list);
  }
  ui.target.replaceChildren();
  for (const [group, langs] of groups) {
    const og = document.createElement("optgroup");
    og.label = group;
    for (const lang of langs) {
      og.append(new Option(lang.label, lang.code));
    }
    ui.target.append(og);
  }
  ui.source.replaceChildren(new Option("Auto-detect — whatever they speak", "auto"));
  for (const [group, langs] of groups) {
    const og = document.createElement("optgroup");
    og.label = group;
    for (const lang of langs) {
      og.append(new Option(lang.label, lang.code));
    }
    ui.source.append(og);
  }
}

function filterSelect(select: HTMLSelectElement, query: string, keep = ""): void {
  const q = query.trim().toLowerCase();
  for (const opt of [...select.options]) {
    if (opt.value === keep) {
      opt.hidden = false;
      continue;
    }
    const hay = `${opt.value} ${opt.text}`.toLowerCase();
    opt.hidden = Boolean(q) && !hay.includes(q);
  }
  for (const og of select.querySelectorAll("optgroup")) {
    og.hidden = [...og.querySelectorAll("option")].every((o) => (o as HTMLOptionElement).hidden);
  }
}

function renderSettings(): void {
  ui.target.value = settings.target;
  ui.source.value = settings.source;
  ui.voice.value = settings.voice;
  ui.latency.value = settings.latency;
  ui.ownVoice.checked = settings.ownVoice;
  ui.originalVolume.value = String(settings.originalVolume);
  ui.translatedVolume.value = String(settings.translatedVolume);
  ui.originalVal.textContent = `${Math.round(settings.originalVolume * 100)}%`;
  ui.translatedVal.textContent = `${Math.round(settings.translatedVolume * 100)}%`;
  ui.duck.checked = settings.duck;
  ui.overlay.checked = settings.overlay;
  ui.serverUrl.value = settings.serverUrl;
}

async function updateSettings(patch: Partial<Settings>): Promise<void> {
  settings = { ...settings, ...patch };
  renderSettings();
  await send({ cmd: "settings", settings });
}

async function startTranslation(): Promise<void> {
  if (!activeTab?.id) return;
  if (!/^https?:/.test(activeTab.url ?? "")) {
    showMessage("Open a meeting page (e.g. Google Meet) first – Chrome pages can't be captured.", true);
    return;
  }
  ui.start.disabled = true;
  try {
    const tabId = activeTab.id;
    const streamId = await new Promise<string>((resolve, reject) =>
      chrome.tabCapture.getMediaStreamId({ targetTabId: tabId }, (id) =>
        chrome.runtime.lastError ? reject(new Error(chrome.runtime.lastError.message)) : resolve(id)));
    render(await send({ cmd: "start", tabId: activeTab.id, streamId, tabTitle: activeTab.title ?? "" }));
  } catch (e) {
    showMessage(`Could not start: ${(e as Error).message}`, true);
  } finally {
    ui.start.disabled = false;
  }
}

function healthUrl(): string {
  return settings.serverUrl.replace(/^ws/, "http").replace(/\/ws\/?$/, "/health");
}

async function checkHealth(): Promise<void> {
  ui.health.textContent = "Checking…";
  ui.health.className = "health";
  try {
    const r = await fetch(healthUrl(), { cache: "no-store" });
    const h = await r.json();
    ui.health.textContent = h.status === "ok"
      ? `OK · ${h.language_count ?? "?"} languages`
      : "Loading models…";
    ui.health.className = `health ${h.status === "ok" ? "ok" : ""}`;
  } catch {
    ui.health.textContent = "Not reachable – run: python run.py";
    ui.health.className = "health bad";
  }
}

async function init(): Promise<void> {
  settings = await loadSettings();
  fillLanguageSelects();
  [activeTab] = await chrome.tabs.query({ active: true, currentWindow: true });
  renderSettings();
  render(await send({ cmd: "getState" }));

  ui.start.onclick = startTranslation;
  ui.pause.onclick = async () => render(await send({ cmd: "pause" }));
  ui.resume.onclick = async () => render(await send({ cmd: "resume" }));
  ui.stop.onclick = async () => render(await send({ cmd: "stop" }));
  ui.target.onchange = () => updateSettings({ target: ui.target.value as TargetLang });
  ui.source.onchange = () => updateSettings({ source: ui.source.value as Settings["source"] });
  ui.targetFilter.oninput = () => filterSelect(ui.target, ui.targetFilter.value);
  ui.sourceFilter.oninput = () => filterSelect(ui.source, ui.sourceFilter.value, "auto");
  ui.latency.onchange = () => updateSettings({ latency: ui.latency.value as LatencyMode });
  ui.voice.onchange = () => updateSettings({ voice: ui.voice.value as VoiceMode });
  // Turning own-voice on requires an explicit consent confirmation (inline:
  // window.confirm() is unreliable inside extension popups).
  ui.ownVoice.onchange = () => {
    if (ui.ownVoice.checked) {
      ui.ownVoice.checked = false;
      ui.consent.hidden = false;
    } else {
      updateSettings({ ownVoice: false });
    }
  };
  ui.consentYes.onclick = () => {
    ui.consent.hidden = true;
    updateSettings({ ownVoice: true });
  };
  ui.consentNo.onclick = () => { ui.consent.hidden = true; };
  ui.originalVolume.oninput = () => updateSettings({ originalVolume: Number(ui.originalVolume.value) });
  ui.translatedVolume.oninput = () => updateSettings({ translatedVolume: Number(ui.translatedVolume.value) });
  ui.duck.onchange = () => updateSettings({ duck: ui.duck.checked });
  ui.overlay.onchange = () => updateSettings({ overlay: ui.overlay.checked });
  ui.serverUrl.onchange = () => updateSettings({ serverUrl: ui.serverUrl.value.trim() });
  ui.check.onclick = checkHealth;

  chrome.runtime.onMessage.addListener((msg) => {
    if (msg?.source === "sw" && msg.type === "state") render(msg.state);
  });
}

init();
