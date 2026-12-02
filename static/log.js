// Crash-surviving log. Every console line, error, GPU reset and stage is
// appended to localStorage, so after Safari kills the tab the next visit can
// still show what happened just before. "ログをコピー" copies it as text.
(() => {
  const KEY = "rens_log_v1", MAX = 400;
  const t0 = Date.now();
  let lines = [];
  try { lines = JSON.parse(localStorage.getItem(KEY) || "[]"); } catch { lines = []; }
  const save = () => { try { localStorage.setItem(KEY, JSON.stringify(lines.slice(-MAX))); } catch { /* full */ } };
  const fmt = (a) => {
    if (a instanceof Error) return `${a.name}: ${a.message}`;
    if (typeof a === "object") { try { return JSON.stringify(a).slice(0, 400); } catch { return String(a); } }
    return String(a);
  };
  function log(level, ...args) {
    const s = `${((Date.now() - t0) / 1000).toFixed(1)}s ${level} ${args.map(fmt).join(" ")}`;
    lines.push(s.slice(0, 600));
    if (lines.length > MAX) lines = lines.slice(-MAX);
    save();
  }
  lines.push(`==== session ${new Date().toISOString()} ====`);
  log("env", navigator.userAgent, `screen ${screen.width}x${screen.height}@${devicePixelRatio}`,
    `mem ${navigator.deviceMemory || "?"}GB`, `cores ${navigator.hardwareConcurrency || "?"}`,
    `webgpu ${!!navigator.gpu}`, `inIframe ${window !== window.top}`);
  for (const lvl of ["log", "info", "warn", "error"]) {
    const orig = console[lvl].bind(console);
    console[lvl] = (...a) => { log(lvl, ...a); orig(...a); };
  }
  window.addEventListener("error", (e) => log("ERROR", e.message, `${e.filename || ""}:${e.lineno || ""}`));
  window.addEventListener("unhandledrejection", (e) => log("REJECT", e.reason));
  document.addEventListener("visibilitychange", () => log("vis", document.visibilityState));
  window.addEventListener("pagehide", () => log("pagehide"));
  window.RLog = {
    log: (...a) => log("app", ...a),
    text: () => lines.join("\n"),
    clear: () => { lines = []; save(); },
  };
})();
