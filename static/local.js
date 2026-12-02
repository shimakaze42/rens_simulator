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
let samModel = null;
const SAM_MODEL = "Xenova/slimsam-77-uniform";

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

// Models are loaded one at a time, right before use, and on phones released
// right after: holding the depth, segmentation and matting networks at once
// is more than Safari/Chrome on an iPhone will give one tab.
const cbFor = (progress) => (label) => (p) => {
  if (p.status === "progress" && p.total) progress(label, p.loaded / p.total);
};

async function getDepthModel(T, dev, progress) {
  if (!depthModel) {
    progress("深度モデルを読み込み中（初回のみ約50MB）", 0);
    depthModel = {
      processor: await T.AutoProcessor.from_pretrained(DEPTH_MODEL),
      model: await T.AutoModel.from_pretrained(DEPTH_MODEL, {
        device: dev, dtype: window.DEPTH_DTYPE || (dev === "webgpu" ? "fp16" : "q8"), progress_callback: cbFor(progress)("深度モデル"),
      }),
    };
  }
  return depthModel;
}

async function getSamModel(T, progress) {
  if (!samModel) {
    progress("物体認識モデルを読み込み中（初回のみ約14MB）", 0);
    samModel = {
      processor: await T.AutoProcessor.from_pretrained(SAM_MODEL),
      model: await T.SamModel.from_pretrained(SAM_MODEL, {
        device: "wasm", dtype: "q8", progress_callback: cbFor(progress)("物体認識モデル"),
      }),
    };
  }
  return samModel;
}

async function getMatteModel(T, dev, progress) {
  if (!matteModel) {
    progress("切り抜きモデルを読み込み中（初回のみ約13MB）", 0);
    matteModel = {
      processor: await T.AutoProcessor.from_pretrained(MATTE_MODEL),
      model: await T.AutoModel.from_pretrained(MATTE_MODEL, {
        device: dev, dtype: dev === "webgpu" ? "fp16" : "fp32", progress_callback: cbFor(progress)("切り抜きモデル"),
      }),
    };
  }
  return matteModel;
}

async function release(which) {
  if (!IS_PHONE) return;
  const m = { depth: depthModel, sam: samModel, matte: matteModel }[which];
  if (m) { try { await m.model.dispose(); } catch { /* ignore */ } }
  if (which === "depth") depthModel = null;
  if (which === "sam") samModel = null;
  if (which === "matte") matteModel = null;
  console.info("released", which);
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

// ----------------------------------------------------- objects & ordering
//
// Depth networks smear depth across object outlines (they predict at ~518 px
// and regress to the mean at discontinuities), which is where a synthetic
// bokeh looks wrong: half a flower blurred, a cup's rim taking the table's
// depth. Objects are cut out first and depth is decided per object:
//
// 1. Segment everything: SlimSAM is prompted with a grid of points; the best
//    of its three masks per point is kept if confident, duplicates are
//    removed (IoU), and every pixel is given to the smallest mask holding it.
// 2. Per object, the band along its outline (where the network blends it
//    with the background) is refilled from the object's own interior; the
//    interior keeps its relief. A robust plane fit of the interior gives
//    the object's depth at its outline for the ordering test.
// 3. Ordering: an object mostly enclosed by another region occludes it, so at
//    their common boundary its disparity must not be lower (farther) than the
//    surround's. If it is, the object is moved forward to match.

async function segmentObjects(T, raw, w, h, progress) {
  const { processor, model } = samModel;
  const tE = performance.now();
  const inputs = await processor(raw);
  const emb = await model.get_image_embeddings(inputs);
  console.info("sam encoder", `${((performance.now() - tE) / 1000).toFixed(1)}s`);
  const [rh, rw] = inputs.reshaped_input_sizes[0];          // resized (long side 1024)
  const G = IS_PHONE ? 10 : 14;
  const pts = [];
  for (let j = 0; j < G; j++) for (let i = 0; i < G; i++) pts.push([(i + 0.5) / G, (j + 0.5) / G]);
  const masks = [];
  const covered = new Uint8Array(w * h);   // pixels already inside a confident mask
  const CH = 16;
  const tS = performance.now();
  let asked = 0;
  for (let c = 0; c < pts.length; c += CH) {
    // Points that already fall inside a found object add nothing: skip them.
    const chunk = pts.slice(c, c + CH).filter(([u, v]) =>
      !covered[Math.min(h - 1, Math.floor(v * h)) * w + Math.min(w - 1, Math.floor(u * w))]);
    if (!chunk.length) continue;
    asked += chunk.length;
    const P = chunk.length;
    const pd = new Float32Array(P * 2);
    chunk.forEach(([u, v], k) => { pd[2 * k] = u * rw; pd[2 * k + 1] = v * rh; });
    const out = await model({
      ...emb,
      input_points: new T.Tensor("float32", pd, [1, P, 1, 2]),
      input_labels: new T.Tensor("int64", new BigInt64Array(P).fill(1n), [1, P, 1]),
    });
    const pm = out.pred_masks.data, iou = out.iou_scores.data;
    const S = out.pred_masks.dims[out.pred_masks.dims.length - 1];  // 256
    for (let k = 0; k < P; k++) {
      // Prefer the most confident of the three granularities that is not
      // (almost) the whole frame.
      let best = -1, bs = 0;
      for (let m = 0; m < 3; m++) {
        const s = iou[k * 3 + m];
        if (s > bs) {
          let area = 0;
          const off = (k * 3 + m) * S * S;
          for (let q = 0; q < S * S; q += 7) if (pm[off + q] > 0) area++;
          const frac = area / (S * S / 7) / ((rw / 1024) * (rh / 1024));
          if (frac < 0.6 && frac > 0.002) { best = m; bs = s; }
        }
      }
      if (best < 0 || bs < 0.82) continue;
      // Resample to the depth grid (the 256 mask spans the padded 1024
      // square). Bilinear on the logits, then threshold: smooth outlines
      // instead of a 4x staircase.
      const off = (k * 3 + best) * S * S;
      const mk = new Uint8Array(w * h);
      let area = 0;
      for (let y = 0; y < h; y++) {
        const fy = Math.min(S - 1.001, Math.max(0, (y + 0.5) / h * rh / 1024 * S - 0.5));
        const y0 = Math.floor(fy), ty = fy - y0;
        for (let x = 0; x < w; x++) {
          const fx = Math.min(S - 1.001, Math.max(0, (x + 0.5) / w * rw / 1024 * S - 0.5));
          const x0 = Math.floor(fx), tx = fx - x0;
          const a = pm[off + y0 * S + x0] * (1 - tx) + pm[off + y0 * S + x0 + 1] * tx;
          const b2 = pm[off + (y0 + 1) * S + x0] * (1 - tx) + pm[off + (y0 + 1) * S + x0 + 1] * tx;
          if (a * (1 - ty) + b2 * ty > 0) { mk[y * w + x] = 1; area++; }
        }
      }
      if (bs > 0.88) for (let i = 0; i < mk.length; i++) if (mk[i]) covered[i] = 1;
      masks.push({ mk, area, score: bs });
    }
    progress("物体を認識中", 0.62 + 0.1 * (c + CH) / pts.length);
  }
  console.info("sam", `${asked}/${pts.length} prompts`, `${((performance.now() - tS) / 1000).toFixed(1)}s`);
  // De-duplicate (keep the higher score when IoU > 0.75).
  masks.sort((a, b) => b.score - a.score);
  const kept = [];
  for (const m of masks) {
    let dup = false;
    for (const k of kept) {
      let inter = 0;
      for (let i = 0; i < m.mk.length; i += 3) if (m.mk[i] && k.mk[i]) inter++;
      inter *= 3;
      if (inter / (m.area + k.area - inter) > 0.75) { dup = true; break; }
    }
    if (!dup) kept.push(m);
    if (kept.length >= 48) break;
  }
  // Label map: each pixel goes to the smallest mask containing it.
  kept.sort((a, b) => a.area - b.area);
  const label = new Int16Array(w * h).fill(-1);
  kept.forEach((m, id) => {
    for (let i = 0; i < label.length; i++) if (m.mk[i] && label[i] < 0) label[i] = id;
  });
  return { label, count: kept.length };
}

function orderObjects(rel, label, count, w, h) {
  const r = Math.max(2, Math.round(0.006 * Math.max(w, h)));
  const out = Float32Array.from(rel);
  const stats = [];
  // Bounding boxes first: every per-object step then works on a small window.
  const bb = Array.from({ length: count }, () => [w, h, -1, -1, 0]);
  for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) {
    const id = label[y * w + x];
    if (id < 0) continue;
    const b = bb[id];
    if (x < b[0]) b[0] = x; if (y < b[1]) b[1] = y; if (x > b[2]) b[2] = x; if (y > b[3]) b[3] = y; b[4]++;
  }
  const pad = 2 * r + 2;
  for (let id = 0; id < count; id++) {
    const [bx0, by0, bx1, by1, area] = bb[id];
    // Objects only: tiny specks are noise, and large regions (sky, a wall,
    // the ground) are surfaces the network already handles; fitting a plane
    // there would pull the sky off infinity.
    if (area < 0.0015 * w * h || area > 0.25 * w * h) continue;
    const X0 = Math.max(0, bx0 - pad), Y0 = Math.max(0, by0 - pad);
    const X1 = Math.min(w - 1, bx1 + pad), Y1 = Math.min(h - 1, by1 + pad);
    const sw = X1 - X0 + 1, sh = Y1 - Y0 + 1;
    let m = new Uint8Array(sw * sh);
    for (let y = 0; y < sh; y++) for (let x = 0; x < sw; x++) if (label[(y + Y0) * w + x + X0] === id) m[y * sw + x] = 1;
    // Largest connected piece only: SAM's stray fragments would otherwise
    // become pin-holes of wrong depth.
    m = largestComponent(m, sw, sh);
    let mArea = 0;
    for (let i = 0; i < m.length; i++) mArea += m[i];
    // A thing, not foliage: reasonably solid within its bounding box.
    if (mArea < 0.0015 * w * h || mArea / ((bx1 - bx0 + 1) * (by1 - by0 + 1)) < 0.3) continue;
    const inner = erodeDilate(m, sw, sh, 2 * r, false);
    const ring = erodeDilate(m, sw, sh, r * 2, true);
    // Robust plane fit d = a x + b y + c on the interior (two passes, the
    // second drops the worst 20 % residuals). Coordinates in frame units.
    const xs = [], ys = [], ds = [];
    for (let y = 0; y < sh; y += 2) for (let x = 0; x < sw; x += 2) {
      if (inner[y * sw + x]) { xs.push((x + X0) / w); ys.push((y + Y0) / h); ds.push(rel[(y + Y0) * w + x + X0]); }
    }
    if (ds.length < 30 || percentile(ds, 0.5) < 0.03) continue;   // at infinity
    // One object has one depth (give or take its own relief). A mask whose
    // interior spans a wide depth range (a bed of plants running from the
    // front to the back) is not an object to be flattened at its outline.
    if (percentile(ds, 0.9) - percentile(ds, 0.1) > 0.12) continue;
    let pl = fitPlane(xs, ys, ds);
    const res = ds.map((d, k) => Math.abs(d - (pl[0] * xs[k] + pl[1] * ys[k] + pl[2])));
    const cut = percentile(res, 0.8);
    const sel = (a) => a.filter((_, k) => res[k] <= cut);
    pl = fitPlane(sel(xs), sel(ys), sel(ds));
    // Boundary comparison: object side vs surround side of the outline.
    const inB = [], outB = [];
    let enclosed = 0, ringN = 0;
    for (let y = 0; y < sh; y++) for (let x = 0; x < sw; x++) {
      const i = y * sw + x;
      if (!ring[i] || m[i]) continue;
      const gx = x + X0, gy = y + Y0;
      ringN++;
      if (gx > 0 && gx < w - 1 && gy > 0 && gy < h - 1) enclosed++;
      outB.push(rel[gy * w + gx]);
      inB.push(pl[0] * gx / w + pl[1] * gy / h + pl[2]);
    }
    if (!ringN) continue;
    const encl = enclosed / ringN;
    const dIn = percentile(inB, 0.5), dOut = percentile(outB, 0.5);
    let lift = 0;
    // A clearly farther enclosed region is a hole (sky between branches, a
    // window), not an object: only small reversals, the kind edge smear
    // causes, are corrected. rel is normalised to ~[0, 1].
    if (encl > 0.9 && dIn < dOut && dOut - dIn < 0.12 && dIn > 0.05) lift = (dOut - dIn) * 1.05;
    // The interior keeps the network's own relief (a hand held forward stays
    // forward). Only the band along the outline, where the network blends
    // the object with whatever is behind it, is rebuilt from the interior.
    const sub = new Float32Array(sw * sh), known = new Float32Array(sw * sh);
    for (let y = 0; y < sh; y++) for (let x = 0; x < sw; x++) {
      const k = y * sw + x;
      sub[k] = rel[(y + Y0) * w + x + X0];
      known[k] = inner[k];
    }
    const filled = pushPull(sub, known, sw, sh);
    for (let y = 0; y < sh; y++) for (let x = 0; x < sw; x++) {
      const k = y * sw + x;
      if (!m[k]) continue;
      const i = (y + Y0) * w + x + X0;
      out[i] = Math.max(0, (inner[k] ? rel[i] : filled[k]) + lift);
    }
    stats.push({ id, area, encl: +encl.toFixed(2), lift: +lift.toFixed(3) });
  }
  return { rel: out, stats };
}

function largestComponent(m, w, h) {
  const lab = new Int32Array(w * h).fill(-1);
  const stack = new Int32Array(w * h);
  let best = -1, bestN = 0, cur = 0;
  for (let s = 0; s < m.length; s++) {
    if (!m[s] || lab[s] >= 0) continue;
    let top = 0, n = 0;
    stack[top++] = s; lab[s] = cur;
    while (top) {
      const i = stack[--top]; n++;
      const x = i % w, y = (i / w) | 0;
      if (x > 0 && m[i - 1] && lab[i - 1] < 0) { lab[i - 1] = cur; stack[top++] = i - 1; }
      if (x < w - 1 && m[i + 1] && lab[i + 1] < 0) { lab[i + 1] = cur; stack[top++] = i + 1; }
      if (y > 0 && m[i - w] && lab[i - w] < 0) { lab[i - w] = cur; stack[top++] = i - w; }
      if (y < h - 1 && m[i + w] && lab[i + w] < 0) { lab[i + w] = cur; stack[top++] = i + w; }
    }
    if (n > bestN) { bestN = n; best = cur; }
    cur++;
  }
  const out = new Uint8Array(w * h);
  for (let i = 0; i < out.length; i++) out[i] = lab[i] === best ? 1 : 0;
  return out;
}

function fitPlane(xs, ys, ds) {
  // Least squares for d = a x + b y + c (3x3 normal equations).
  let sxx = 0, sxy = 0, sx = 0, syy = 0, sy = 0, n = xs.length, sxd = 0, syd = 0, sd = 0;
  for (let k = 0; k < n; k++) {
    const x = xs[k], y = ys[k], d = ds[k];
    sxx += x * x; sxy += x * y; sx += x; syy += y * y; sy += y; sxd += x * d; syd += y * d; sd += d;
  }
  const A = [[sxx, sxy, sx], [sxy, syy, sy], [sx, sy, n]], B = [sxd, syd, sd];
  const det = (M) => M[0][0] * (M[1][1] * M[2][2] - M[1][2] * M[2][1]) - M[0][1] * (M[1][0] * M[2][2] - M[1][2] * M[2][0]) + M[0][2] * (M[1][0] * M[2][1] - M[1][1] * M[2][0]);
  const D = det(A);
  if (Math.abs(D) < 1e-12) return [0, 0, sd / Math.max(1, n)];
  const col = (j) => A.map((row, r) => row.map((v, c) => (c === j ? B[r] : v)));
  return [det(col(0)) / D, det(col(1)) / D, det(col(2)) / D];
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
    samModel = null;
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

  const T = await lib();
  const dev = await device();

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
  // Inference size (multiple of 14). 518 is the model's training size;
  // larger keeps more separation between small things (leaves, stems).
  const DSIZE = window.DEPTH_INFER || 518;
  await getDepthModel(T, dev, progress);
  progress("深度を推定中", 0.3);
  depthModel.processor.image_processor.size = { height: DSIZE, width: DSIZE };
  const dIn = await depthModel.processor(raw);
  const { predicted_depth } = await depthModel.model(dIn);
  const depthData = Float32Array.from(predicted_depth.data);
  const pdims = predicted_depth.dims.slice();
  if (predicted_depth.dispose) predicted_depth.dispose();
  await release("depth");
  const ph = pdims[pdims.length - 2], pw = pdims[pdims.length - 1];   // [1, h, w] or [h, w]
  const disp = resizeFloat(depthData, pw, ph, dw, dh);
  const depthSeconds = (performance.now() - tD) / 1000;

  await getMatteModel(T, dev, progress);
  progress("人物を切り抜き中", 0.6);
  const mIn = await matteModel.processor(raw);
  const mOut = await matteModel.model({ input: mIn.pixel_values });
  const mt = mOut.output || Object.values(mOut)[0];
  const md = mt.dims;
  let matte = resizeFloat(Float32Array.from(mt.data), md[md.length - 1], md[md.length - 2], dw, dh);
  if (mt.dispose) mt.dispose();
  await release("matte");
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

  // Object-level depth and ordering (see orderObjects).
  let objInfo = { count: 0 };
  // Object segmentation needs a few hundred MB while it runs: off by
  // default on phones (it ended the tab on an iPhone 12 Pro), on elsewhere.
  // The "物体ごとの前後関係" switch in the panel overrides this.
  const objPref = localStorage.getItem("rens_objects");
  const useObjects = !window.NO_OBJ && (objPref !== null ? objPref === "1" : !IS_PHONE);
  if (!useObjects) console.info("objects off");
  if (useObjects) try {
    await getSamModel(T, progress);
    progress("物体を認識中", 0.62);
    const seg = await segmentObjects(T, raw, dw, dh, progress);
    await release("sam");
    const tO = performance.now();
    const ord = orderObjects(rel, seg.label, seg.count, dw, dh);
    console.info("ordering", `${((performance.now() - tO) / 1000).toFixed(1)}s`);
    if (window.DEBUG_OBJ) window.__obj = { label: seg.label, w: dw, h: dh, stats: ord.stats };
    rel = ord.rel;
    objInfo = { count: seg.count, fixed: ord.stats.filter((s) => s.lift > 0).length };
    console.info("objects", seg.count, "moved forward", objInfo.fixed);
  } catch (err) {
    await release("sam");
    console.warn("object ordering skipped", err);
  }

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
  const focal35 = window.FOCAL35 || exif.focal35 || 26;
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
    try { await samModel.model.dispose(); } catch { /* ignore */ }
    samModel = null;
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
