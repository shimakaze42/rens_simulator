// On-device analysis: everything the server does, in the browser.
//
//   depth  : Depth Anything V2 Small (relative inverse depth, Apache-2.0)
//   matte  : MODNet portrait matting (Apache-2.0)
//   focus  : EXIF SubjectArea, else the top of the person matte, else centre
//
// Depth Anything predicts disparity up to an unknown scale and offset. The
// offset is taken from the far end of the scene (sky / far wall -> 1/z = 0);
// the scale is set so the subject sits at a typical distance (1.4 m for a
// person, 4 m otherwise). Blur is linear in 1/z - 1/s, so an error in that
// assumption is just a global blur-strength factor, which the "Blur
// strength" slider exposes. See docs/LENS_MODEL.md.
//
// Output has the same shape as the server's /api/analyze result, so the
// renderer does not know which one produced it.

const TJS_VERSION = "4.3.2";
const TJS_URL = window.TJS_URL ||
  `https://cdn.jsdelivr.net/npm/@huggingface/transformers@${TJS_VERSION}/dist/transformers.min.js`;
const DEPTH_MODEL = "onnx-community/depth-anything-v2-small";
const MATTE_MODEL = "Xenova/modnet";
// Working photo size. Phones get less (Safari's per-tab memory is tight).
const IS_PHONE = /iPhone|iPad|Android/.test(navigator.userAgent);
const MAX_SIDE = IS_PHONE ? 2048 : 3072;
const DEPTH_SIDE = 1024;        // depth texture long side (guided-upsampled)
const FF_DIAG = Math.hypot(36, 24);

let tjs = null;
let depthModel = null;
let matteModel = null;

async function lib() {
  if (!tjs) {
    tjs = await import(TJS_URL);
    if (window.ORT_WASM_PATHS) tjs.env.backends.onnx.wasm.wasmPaths = window.ORT_WASM_PATHS;
    tjs.env.allowLocalModels = false;
  }
  return tjs;
}

// WebGPU only when the GPU can run the fp16 model (shader-f16); older
// iPhones (A14 and earlier) fall back to the CPU (WASM, int8 model).
let forceWasm = false;
async function device() {
  if (forceWasm) return "wasm";
  try {
    const ad = navigator.gpu && (await navigator.gpu.requestAdapter());
    if (ad && ad.features && ad.features.has("shader-f16")) return "webgpu";
  } catch { /* fall through */ }
  return "wasm";
}

async function loadModels(progress) {
  const T = await lib();
  const dev = await device();
  const cb = (label) => (p) => {
    if (p.status === "progress" && p.total) progress(label, p.loaded / p.total);
  };
  if (!depthModel) {
    progress("深度モデルを読み込み中（初回のみ約50MB）", 0);
    depthModel = {
      processor: await T.AutoProcessor.from_pretrained(DEPTH_MODEL),
      model: await T.AutoModel.from_pretrained(DEPTH_MODEL, {
        device: dev, dtype: dev === "webgpu" ? "fp16" : "q8", progress_callback: cb("深度モデル"),
      }),
    };
  }
  if (!matteModel) {
    progress("切り抜きモデルを読み込み中（初回のみ約13MB）", 0);
    matteModel = {
      processor: await T.AutoProcessor.from_pretrained(MATTE_MODEL),
      model: await T.AutoModel.from_pretrained(MATTE_MODEL, {
        device: dev, dtype: dev === "webgpu" ? "fp16" : "fp32", progress_callback: cb("切り抜きモデル"),
      }),
    };
  }
  return { T, dev };
}

// ------------------------------------------------------------------ EXIF

// Minimal JPEG EXIF reader: FocalLengthIn35mmFilm (0xA405) and SubjectArea
// (0x9214) from the Exif IFD. Anything unexpected returns {}.
function readExif(buf) {
  const v = new DataView(buf);
  if (v.byteLength < 4 || v.getUint16(0) !== 0xffd8) return {};
  let off = 2;
  while (off + 4 < v.byteLength) {
    const marker = v.getUint16(off);
    const len = v.getUint16(off + 2);
    if (marker === 0xffe1 && v.getUint32(off + 4) === 0x45786966) {
      const t = off + 10;
      const le = v.getUint16(t) === 0x4949;
      const u16 = (p) => v.getUint16(t + p, le);
      const u32 = (p) => v.getUint32(t + p, le);
      const out = {};
      const ifd = (p, visit) => {
        const n = u16(p);
        for (let i = 0; i < n; i++) visit(p + 2 + i * 12);
      };
      let exifPtr = 0;
      ifd(u32(4), (e) => { if (u16(e) === 0x8769) exifPtr = u32(e + 8); });
      if (exifPtr) {
        ifd(exifPtr, (e) => {
          const tag = u16(e), count = u32(e + 4);
          if (tag === 0xa405) out.focal35 = u16(e + 8);
          if (tag === 0x9214 && count >= 2) {
            const p = count > 2 ? u32(e + 8) : e + 8;
            out.subject = [u16(p), u16(p + 2)];
          }
          if (tag === 0xa002) out.pxW = u16(e + 2) === 4 ? u32(e + 8) : u16(e + 8);
          if (tag === 0xa003) out.pxH = u16(e + 2) === 4 ? u32(e + 8) : u16(e + 8);
        });
      }
      return out;
    }
    if ((marker & 0xff00) !== 0xff00) break;
    off += 2 + len;
  }
  return {};
}

// ------------------------------------------------------------- image utils

function canvasOf(w, h) {
  const c = document.createElement("canvas");
  c.width = w; c.height = h;
  return c;
}

function boxBlur(src, w, h, r) {
  // Separable box filter with clamped edges (integral-free running sums).
  const tmp = new Float32Array(w * h), out = new Float32Array(w * h);
  const k = 2 * r + 1;
  for (let y = 0; y < h; y++) {
    let s = 0;
    const row = y * w;
    for (let x = -r; x <= r; x++) s += src[row + Math.min(w - 1, Math.max(0, x))];
    for (let x = 0; x < w; x++) {
      tmp[row + x] = s / k;
      s += src[row + Math.min(w - 1, x + r + 1)] - src[row + Math.max(0, x - r)];
    }
  }
  for (let x = 0; x < w; x++) {
    let s = 0;
    for (let y = -r; y <= r; y++) s += tmp[Math.min(h - 1, Math.max(0, y)) * w + x];
    for (let y = 0; y < h; y++) {
      out[y * w + x] = s / k;
      s += tmp[Math.min(h - 1, y + r + 1) * w + x] - tmp[Math.max(0, y - r) * w + x];
    }
  }
  return out;
}

function resizeFloat(src, sw, sh, dw, dh) {
  const out = new Float32Array(dw * dh);
  for (let y = 0; y < dh; y++) {
    const fy = Math.min(sh - 1, Math.max(0, (y + 0.5) * sh / dh - 0.5));
    const y0 = Math.floor(fy), y1 = Math.min(sh - 1, y0 + 1), ty = fy - y0;
    for (let x = 0; x < dw; x++) {
      const fx = Math.min(sw - 1, Math.max(0, (x + 0.5) * sw / dw - 0.5));
      const x0 = Math.floor(fx), x1 = Math.min(sw - 1, x0 + 1), tx = fx - x0;
      const a = src[y0 * sw + x0] * (1 - tx) + src[y0 * sw + x1] * tx;
      const b = src[y1 * sw + x0] * (1 - tx) + src[y1 * sw + x1] * tx;
      out[y * dw + x] = a * (1 - ty) + b * ty;
    }
  }
  return out;
}

// Guided filter (He et al.) on a luminance guide: snaps the network's soft
// depth edges to the photo's edges.
function guided(p, I, w, h, r, eps) {
  const mI = boxBlur(I, w, h, r), mP = boxBlur(p, w, h, r);
  const II = new Float32Array(w * h), IP = new Float32Array(w * h);
  for (let i = 0; i < w * h; i++) { II[i] = I[i] * I[i]; IP[i] = I[i] * p[i]; }
  const cII = boxBlur(II, w, h, r), cIP = boxBlur(IP, w, h, r);
  const A = new Float32Array(w * h), B = new Float32Array(w * h);
  for (let i = 0; i < w * h; i++) {
    const v = cII[i] - mI[i] * mI[i];
    A[i] = (cIP[i] - mI[i] * mP[i]) / (v + eps);
    B[i] = mP[i] - A[i] * mI[i];
  }
  const mA = boxBlur(A, w, h, r), mB = boxBlur(B, w, h, r);
  const q = new Float32Array(w * h);
  for (let i = 0; i < w * h; i++) q[i] = mA[i] * I[i] + mB[i];
  return q;
}

// Fill unknown pixels (known = 0) from known ones with a weighted pyramid.
function pushPull(val, known, w, h) {
  const levels = [];
  let v = new Float32Array(w * h), k = Float32Array.from(known), cw = w, ch = h;
  for (let i = 0; i < w * h; i++) v[i] = val[i] * known[i];
  levels.push({ v, k, w: cw, h: ch });
  while (cw > 2 && ch > 2) {
    const nw = Math.ceil(cw / 2), nh = Math.ceil(ch / 2);
    const nv = new Float32Array(nw * nh), nk = new Float32Array(nw * nh);
    for (let y = 0; y < ch; y++) for (let x = 0; x < cw; x++) {
      const j = (y >> 1) * nw + (x >> 1);
      nv[j] += v[y * cw + x] / 4; nk[j] += k[y * cw + x] / 4;
    }
    v = nv; k = nk; cw = nw; ch = nh;
    levels.push({ v, k, w: cw, h: ch });
  }
  let top = levels[levels.length - 1];
  let filled = new Float32Array(top.w * top.h);
  for (let i = 0; i < filled.length; i++) filled[i] = top.k[i] > 1e-6 ? top.v[i] / top.k[i] : 0;
  for (let l = levels.length - 2; l >= 0; l--) {
    const L = levels[l];
    const up = resizeFloat(filled, levels[l + 1].w, levels[l + 1].h, L.w, L.h);
    filled = new Float32Array(L.w * L.h);
    for (let i = 0; i < filled.length; i++) {
      const kk = Math.min(1, L.k[i]);
      filled[i] = kk > 1e-3 ? (L.v[i] / Math.max(L.k[i], 1e-6)) * kk + up[i] * (1 - kk) : up[i];
    }
  }
  return filled;
}

function erodeDilate(mask, w, h, r, dilate) {
  // Square structuring element via two 1-D passes of a running min/max.
  const pass = (src, horiz) => {
    const out = new Uint8Array(w * h);
    const n = horiz ? w : h, m = horiz ? h : w;
    for (let a = 0; a < m; a++) {
      for (let b = 0; b < n; b++) {
        let any = dilate ? 0 : 1;
        for (let d = -r; d <= r && (dilate ? !any : any); d++) {
          const bb = Math.min(n - 1, Math.max(0, b + d));
          const v = horiz ? src[a * w + bb] : src[bb * w + a];
          if (dilate) any = any || v; else any = any && v;
        }
        out[horiz ? a * w + b : b * w + a] = any ? 1 : 0;
      }
    }
    return out;
  };
  return pass(pass(mask, true), false);
}

function percentile(arr, q) {
  const s = Float32Array.from(arr).sort();
  return s[Math.min(s.length - 1, Math.max(0, Math.floor(q * (s.length - 1))))];
}

// IEEE half encoding (same as the renderer's).
const f32 = new Float32Array(1), u32 = new Uint32Array(f32.buffer);
function toHalf(x) {
  f32[0] = x;
  const b = u32[0], s = (b >>> 16) & 0x8000;
  let e = ((b >>> 23) & 0xff) - 127 + 15, m = b & 0x7fffff;
  if (e >= 0x1f) return s | 0x7c00;
  if (e <= 0) {
    if (e < -10) return s;
    m |= 0x800000;
    return s | (m >>> (14 - e));
  }
  return s | (e << 10) | (m >>> 13);
}

// ------------------------------------------------------------------ main

export async function analyze(file, progress = () => {}) {
  try {
    return await analyzeOnce(file, progress);
  } catch (err) {
    if (forceWasm) throw err;
    // A GPU path that fails (driver, memory, unsupported op): retry on CPU.
    console.warn("[local] retrying on CPU:", err);
    forceWasm = true;
    depthModel = null;
    matteModel = null;
    progress("GPUで失敗したためCPUで再試行中", 0);
    return analyzeOnce(file, progress);
  }
}

async function analyzeOnce(file, progress) {
  const t0 = performance.now();
  const buf = await file.arrayBuffer();
  const exif = readExif(buf);
  let bmp;
  try {
    bmp = await createImageBitmap(file, { imageOrientation: "from-image" });
  } catch {
    // Older Safari: decode through an <img> (which applies EXIF rotation).
    const url = URL.createObjectURL(file);
    const img = new Image();
    img.src = url;
    await img.decode();
    bmp = img;
    bmp.close = () => URL.revokeObjectURL(url);
  }
  const k = Math.min(1, MAX_SIDE / Math.max(bmp.width, bmp.height));
  const W = Math.round(bmp.width * k), H = Math.round(bmp.height * k);
  const photo = canvasOf(W, H);
  photo.getContext("2d").drawImage(bmp, 0, 0, W, H);
  if (bmp.close) bmp.close();

  const { T, dev } = await loadModels(progress);

  // Work image for the networks and the guide.
  const dk = Math.min(1, DEPTH_SIDE / Math.max(W, H));
  const dw = Math.round(W * dk), dh = Math.round(H * dk);
  const work = canvasOf(dw, dh);
  const wctx = work.getContext("2d", { willReadFrequently: true });
  wctx.drawImage(photo, 0, 0, dw, dh);
  const pix = wctx.getImageData(0, 0, dw, dh).data;
  const raw = new T.RawImage(new Uint8ClampedArray(pix), dw, dh, 4).rgb();

  progress("深度を推定中", 0.3);
  const tD = performance.now();
  const dIn = await depthModel.processor(raw);
  const { predicted_depth } = await depthModel.model(dIn);
  const dd = predicted_depth.dims;   // [1, h, w] or [h, w]
  const ph = dd[dd.length - 2], pw = dd[dd.length - 1];
  const disp = resizeFloat(Float32Array.from(predicted_depth.data), pw, ph, dw, dh);
  const depthSeconds = (performance.now() - tD) / 1000;

  progress("人物を切り抜き中", 0.6);
  const mIn = await matteModel.processor(raw);
  const mOut = await matteModel.model({ input: mIn.pixel_values });
  const mt = mOut.output || Object.values(mOut)[0];
  const md = mt.dims;
  let matte = resizeFloat(Float32Array.from(mt.data), md[md.length - 1], md[md.length - 2], dw, dh);
  for (let i = 0; i < matte.length; i++) matte[i] = Math.min(1, Math.max(0, matte[i]));
  let mMean = 0;
  for (let i = 0; i < matte.length; i++) mMean += matte[i];
  mMean /= matte.length;
  const hasPerson = mMean > 0.02 && mMean < 0.85;

  progress("輪郭を整えています", 0.8);
  // Luminance guide.
  const I = new Float32Array(dw * dh);
  for (let i = 0; i < dw * dh; i++) {
    I[i] = (0.2126 * pix[i * 4] + 0.7152 * pix[i * 4 + 1] + 0.0722 * pix[i * 4 + 2]) / 255;
  }
  // Normalise disparity: far end -> 0, so 1/z = scale * rel.
  const lo = percentile(disp, 0.01), hi = percentile(disp, 0.995);
  let rel = new Float32Array(dw * dh);
  for (let i = 0; i < rel.length; i++) rel[i] = Math.max(0, (disp[i] - lo) / Math.max(hi - lo, 1e-6));
  rel = guided(rel, I, dw, dh, Math.max(2, Math.round(dw / 256)), 2e-4);

  // Subject layer: re-cut the person's outline with the matte (same idea
  // as edges.py on the server).
  let subjUV = null;
  if (hasPerson) {
    const r = Math.max(3, Math.round(0.012 * Math.max(dw, dh)));
    const m8 = new Uint8Array(dw * dh);
    for (let i = 0; i < m8.length; i++) m8[i] = matte[i] > 0.5 ? 1 : 0;
    const inner = erodeDilate(m8, dw, dh, r, false);
    const outer = erodeDilate(m8, dw, dh, r, true);
    const inF = new Float32Array(dw * dh), outF = new Float32Array(dw * dh);
    for (let i = 0; i < inF.length; i++) { inF[i] = inner[i]; outF[i] = outer[i] ? 0 : 1; }
    const subj = pushPull(rel, inF, dw, dh);
    const bg = pushPull(rel, outF, dw, dh);
    for (let i = 0; i < rel.length; i++) {
      if (outer[i] && !inner[i]) {
        let wgt = Math.min(1, Math.max(0, (matte[i] - 0.3) / 0.4));
        wgt = wgt * wgt * (3 - 2 * wgt);
        rel[i] = wgt * subj[i] + (1 - wgt) * bg[i];
      }
    }
    // Focus hint: just below the top of the largest matte blob (the face).
    let top = -1, cx = 0, n = 0;
    for (let y = 0; y < dh && top < 0; y++) for (let x = 0; x < dw; x++) if (inner[y * dw + x]) { top = y; break; }
    if (top >= 0) {
      const band = Math.min(dh - 1, top + Math.round(0.08 * dh));
      for (let x = 0; x < dw; x++) if (inner[band * dw + x]) { cx += x; n++; }
      if (n) subjUV = [cx / n / dw, band / dh];
    }
  }
  if (exif.subject && exif.pxW && exif.pxH) subjUV = [exif.subject[0] / exif.pxW, exif.subject[1] / exif.pxH];
  const source = exif.subject ? "exif" : subjUV ? "person" : "centre";
  if (!subjUV) subjUV = [0.5, 0.5];

  // Metric scale from the assumed subject distance.
  const sx = Math.round(subjUV[0] * (dw - 1)), sy = Math.round(subjUV[1] * (dh - 1));
  const rr = Math.max(2, Math.round(0.01 * dw));
  const patch = [];
  for (let y = Math.max(0, sy - rr); y <= Math.min(dh - 1, sy + rr); y++)
    for (let x = Math.max(0, sx - rr); x <= Math.min(dw - 1, sx + rr); x++) patch.push(rel[y * dw + x]);
  const relS = Math.max(1e-3, percentile(patch, 0.5));
  const assumedZ = hasPerson ? 1.4 : 4.0;
  const scale = (1 / assumedZ) / relS;

  const inv = new Float32Array(dw * dh);
  const half = new Uint16Array(dw * dh);
  const zs = [];
  for (let i = 0; i < inv.length; i++) {
    inv[i] = rel[i] * scale;
    half[i] = toHalf(inv[i]);
    if (i % 7 === 0) zs.push(inv[i] > 1e-4 ? 1 / inv[i] : 2000);
  }
  const focal35 = exif.focal35 || 26;
  const pct = (q) => Math.min(2000, percentile(zs, q));

  // Matte as an image (the renderer samples it in photo uv).
  let matteBmp = null;
  if (hasPerson) {
    const mc = canvasOf(dw, dh);
    const mctx = mc.getContext("2d");
    const id = mctx.createImageData(dw, dh);
    for (let i = 0; i < matte.length; i++) {
      const v = Math.round(matte[i] * 255);
      id.data[i * 4] = v; id.data[i * 4 + 1] = v; id.data[i * 4 + 2] = v; id.data[i * 4 + 3] = 255;
    }
    mctx.putImageData(id, 0, 0);
    matteBmp = await createImageBitmap(mc);
  }
  const photoBmp = await createImageBitmap(photo);
  if (IS_PHONE) {
    // Give the model memory back before the renderer needs the GPU; the
    // weights stay in the browser cache, so the next photo reloads quickly.
    try { await depthModel.model.dispose(); } catch { /* ignore */ }
    try { await matteModel.model.dispose(); } catch { /* ignore */ }
    depthModel = null;
    matteModel = null;
  }
  const seconds = (performance.now() - t0) / 1000;

  const meta = {
    id: "local",
    filename: file.name || "photo.jpg",
    width: W, height: H,
    depth_w: dw, depth_h: dh,
    depth_encoding: "disparity_m",
    f_px: focal35 * Math.hypot(W, H) / FF_DIAG,
    f_px_source: exif.focal35 ? "exif" : "assumed 26 mm",
    focal35,
    depth_pcts: { p0_5: pct(0.005), p5: pct(0.05), p50: pct(0.5), p95: pct(0.95), p99_5: pct(0.995) },
    inference: { width: dw, height: dh, side: DEPTH_SIDE, seconds: depthSeconds, refine_seconds: 0, peak_vram_gb: 0 },
    model: `Depth Anything V2 S · on device (${dev})`,
    total_seconds: seconds,
    focus_suggest: { u: subjUV[0], v: subjUV[1], z: assumedZ, source },
    local: true,
  };
  return { meta, photo: photoBmp, depth: half.buffer, matte: matteBmp };
}

window.LocalPipeline = { analyze };
