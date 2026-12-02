// Subtitle overlay injected into the meeting tab while translation is active.
// Plain script (no imports) because it is injected with chrome.scripting.
(() => {
  const w = window as unknown as { __linguabridgeOverlay?: boolean };
  if (w.__linguabridgeOverlay) return;
  w.__linguabridgeOverlay = true;

  let root: HTMLDivElement | null = null;
  let hideTimer: number | undefined;

  function el<K extends keyof HTMLElementTagNameMap>(tag: K, cls: string, text = ""): HTMLElementTagNameMap[K] {
    const e = document.createElement(tag);
    e.className = cls;
    e.textContent = text;
    return e;
  }

  function show(language: string): void {
    if (!root) {
      root = el("div", "lb-overlay");
      root.setAttribute("role", "status");
      root.setAttribute("aria-live", "polite");
      const bar = el("div", "lb-bar");
      bar.append(el("span", "lb-dot"), el("span", "lb-title", "LinguaBridge"), el("span", "lb-lang"), el("span", "lb-status"));
      const close = el("button", "lb-close", "×");
      close.title = "Hide subtitles (translation keeps running – use the popup to stop)";
      close.onclick = () => root?.classList.add("lb-hidden");
      bar.append(close);
      root.append(bar, el("div", "lb-original"), el("div", "lb-translated", "Waiting for them to speak…"));
      makeDraggable(root, bar);
      document.documentElement.append(root);
    }
    root.classList.remove("lb-hidden");
    setLanguage(language);
  }

  function setLanguage(language: string): void {
    const n = root?.querySelector(".lb-lang");
    if (n) n.textContent = `You hear ${language}`;
  }

  function caption(original: string, translated: string): void {
    if (!root) return;
    root.querySelector(".lb-original")!.textContent = original;
    root.querySelector(".lb-translated")!.textContent = translated;
    root.classList.remove("lb-idle");
    clearTimeout(hideTimer);
    hideTimer = setTimeout(() => root?.classList.add("lb-idle"), 12000) as unknown as number;
  }

  function makeDraggable(box: HTMLElement, handle: HTMLElement): void {
    handle.addEventListener("pointerdown", (e) => {
      if ((e.target as HTMLElement).closest("button")) return;
      const r = box.getBoundingClientRect();
      const dx = e.clientX - r.left;
      const dy = e.clientY - r.top;
      handle.setPointerCapture(e.pointerId);
      const move = (ev: PointerEvent) => {
        box.style.left = `${Math.max(0, ev.clientX - dx)}px`;
        box.style.top = `${Math.max(0, ev.clientY - dy)}px`;
        box.style.bottom = "auto";
        box.style.transform = "none";
      };
      const up = () => {
        handle.removeEventListener("pointermove", move);
        handle.removeEventListener("pointerup", up);
      };
      handle.addEventListener("pointermove", move);
      handle.addEventListener("pointerup", up);
    });
  }

  chrome.runtime.onMessage.addListener((msg) => {
    if (msg?.target !== "overlay") return false;
    switch (msg.type) {
      case "show": show(msg.language); break;
      case "language": setLanguage(msg.language); break;
      case "caption": caption(msg.caption.original, msg.caption.translated); break;
      case "status": {
        const s = root?.querySelector(".lb-status");
        if (s) s.textContent = msg.text;
        root?.classList.toggle("lb-paused", !!msg.text);
        break;
      }
      case "hide": root?.remove(); root = null; break;
    }
    return false;
  });
})();
