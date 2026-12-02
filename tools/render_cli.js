// Headless render harness: loads a photo into the running app, focuses on a
// point, applies a preset / overrides and saves the full-resolution export.
//
//   node tools/render_cli.js <photo> <out.jpg> [--focus u,v] [--preset noctilux|neutral]
//        [--set key=value ...] [--fstop 0.95] [--url http://127.0.0.1:7860]
//
// Needs the server (python app.py) running.
const { chromium } = require("playwright");
const fs = require("fs");
const path = require("path");

function parseArgs(argv) {
  const out = { focus: null, preset: "noctilux", set: {}, fstop: null,
    url: "http://127.0.0.1:7860", lens: null, crop: null };
  const pos = [];
  for (let i = 0; i < argv.length; i++) {
    const a = argv[i];
    if (a === "--focus") out.focus = argv[++i].split(",").map(Number);
    else if (a === "--preset") out.preset = argv[++i];
    else if (a === "--set") { const [k, v] = argv[++i].split("="); out.set[k] = +v; }
    else if (a === "--fstop") out.fstop = +argv[++i];
    else if (a === "--lens") out.lens = +argv[++i];
    else if (a === "--crop") out.crop = argv[++i] === "1";
    else if (a === "--url") out.url = argv[++i];
    else pos.push(a);
  }
  [out.photo, out.output] = pos;
  return out;
}

(async () => {
  const o = parseArgs(process.argv.slice(2));
  const browser = await chromium.launch({ args: ["--use-gl=angle", "--use-angle=swiftshader", "--enable-unsafe-swiftshader"] });
  const page = await browser.newPage({ viewport: { width: 1400, height: 900 }, acceptDownloads: true });
  page.on("console", (m) => { if (m.type() === "error") console.error("[page]", m.text()); });
  await page.goto(o.url);
  if (process.env.DEPTH_NPY) {
    const b64 = fs.readFileSync(process.env.DEPTH_NPY).toString("base64");
    await page.evaluate(([b64, f35]) => {
      const bin = Uint8Array.from(atob(b64), (c) => c.charCodeAt(0));
      window.__pendingDepth = { blob: new Blob([bin]), focal35: f35 };
    }, [b64, +(process.env.FOCAL35 || 50)]);
  }
  await page.setInputFiles("#fileInput", o.photo);
  await page.waitForFunction(() => !document.getElementById("view").classList.contains("hidden")
    && document.getElementById("overlay").hidden, null, { timeout: 15 * 60 * 1000 });

  if (o.preset === "neutral") await page.click("#presetNeutral");
  else await page.click("#presetNocti");
  if (o.lens !== null) await page.click(`#lens button[data-mm="${o.lens}"]`);
  if (o.crop !== null) await page.evaluate((c) => {
    const el = document.getElementById("cropToggle"); el.checked = c;
    el.dispatchEvent(new Event("change"));
  }, o.crop);
  if (o.fstop !== null) await page.evaluate((f) => {
    const b = [...document.querySelectorAll("#stops button")].find((x) => +x.dataset.stop === f);
    if (b) b.click();
    else {
      // nearest slider index
      const el = document.getElementById("fstop");
      el.value = String(f); el.dispatchEvent(new Event("input"));
    }
  }, o.fstop);
  for (const [k, v] of Object.entries(o.set)) {
    await page.evaluate(([k, v]) => {
      const el = document.getElementById(`ch_${k}`);
      el.value = String(v); el.dispatchEvent(new Event("input"));
    }, [k, v]);
  }
  if (o.focus) {
    const box = await page.locator("#view").boundingBox();
    await page.mouse.click(box.x + box.width * o.focus[0], box.y + box.height * o.focus[1]);
  }
  if (process.env.DEBUG_MODE) await page.evaluate((m) => { window.__debugMode = m; }, +process.env.DEBUG_MODE);
  const info = await page.evaluate(() => ({
    focus: document.getElementById("focusOut").textContent,
    fstop: document.getElementById("fstopOut").textContent,
    lens: document.getElementById("lensOut").textContent,
    stats: document.getElementById("hudStats").textContent,
  }));
  console.log(JSON.stringify(info));
  const [dl] = await Promise.all([
    page.waitForEvent("download", { timeout: 15 * 60 * 1000 }),
    page.click(process.env.SAVE_DEPTH ? "#saveDepth" : "#exportBtn"),
  ]);
  await dl.saveAs(path.resolve(o.output));
  await browser.close();
  console.log("saved", o.output);
})().catch((e) => { console.error(e); process.exit(1); });
