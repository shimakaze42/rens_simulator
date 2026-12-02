/* Depth of Field Studio — client.
   Depth is estimated once on the server; focus and aperture are a layered
   WebGL bokeh pipeline, so the sliders are instant and the export is full-res.
   The gather runs in linear light: the photo is decoded from sRGB into a
   half-float texture first (see buildLinearTexture), near-clipped highlights
   are expanded back above 1.0 so bokeh discs carry real energy, and the
   result is encoded back to sRGB on the way out. */
(() => {
  "use strict";

  const $ = (id) => document.getElementById(id);

  const FSTOPS = [0.95, 1.0, 1.1, 1.2, 1.4, 1.6, 1.8, 2.0, 2.2, 2.5, 2.8, 3.2, 3.5, 4.0, 4.5, 5.0,
    5.6, 6.3, 7.1, 8.0, 9.0, 10, 11, 13, 14, 16, 18, 20, 22];
  // Phones: fewer taps while dragging sliders, smaller export (memory).
  const IS_PHONE = matchMedia("(max-width: 760px)").matches || /iPhone|Android/.test(navigator.userAgent);
  const PREVIEW_TAPS = IS_PHONE ? 32 : 96;
  const EXPORT_TAPS = 192;
  const EXPORT_TAPS_PHONE = 96;
  const MAX_WORK_PIXELS = 6_000_000;
  const MAX_WORK_SIDE = 8192;
  const COC_LIMIT = 0.03; // 30 µm, the full-frame circle of confusion

  // Noctilux-M 50mm f/0.95 ASPH defaults (see docs/LENS_MODEL.md).
  const NOCTILUX = {
    vig: 1.0, falloff: 0.8, curv: 0.25, astig: 0.25, saBack: 0.12, saFront: -0.25,
    loca: 0.02, glow: 1.2, sharp: 0.35, grain: 1.0, feather: 0.06, exposure: 0.0,
  };
  const NEUTRAL = {
    vig: 0, falloff: 0, curv: 0, astig: 0, saBack: 0, saFront: 0,
    loca: 0, glow: 0, sharp: 0, grain: 1.0, feather: 0, exposure: 0.0,
  };
  // UI for the character sliders: [key, label, min, max, step, format]
  const CHAR_UI = [
    ["feather", "ボケの溶け（縁の柔らかさ）", 0, 0.4, 0.01, (v) => v.toFixed(2)],
    ["saBack", "後ボケの縁（−柔 / ＋輪郭）", -0.6, 0.6, 0.01, (v) => v.toFixed(2)],
    ["saFront", "前ボケの縁（−柔 / ＋輪郭）", -0.6, 0.6, 0.01, (v) => v.toFixed(2)],
    ["vig", "口径食（猫目）", 0, 1.5, 0.01, (v) => v.toFixed(2)],
    ["astig", "同心円の流れ（非点収差）", 0, 0.8, 0.01, (v) => v.toFixed(2)],
    ["curv", "像面湾曲 κ [1/m]", -0.4, 0.4, 0.01, (v) => v.toFixed(2)],
    ["falloff", "周辺減光", 0, 1.5, 0.01, (v) => v.toFixed(2)],
    ["loca", "軸上色収差 ε [1/m]", 0, 0.08, 0.001, (v) => v.toFixed(3)],
    ["glow", "開放のにじみ", 0, 2, 0.01, (v) => v.toFixed(2)],
    ["sharp", "ピント部の解像感", 0, 1.5, 0.01, (v) => v.toFixed(2)],
    ["grain", "ボケ部の粒状感（写真に合わせる）", 0, 2, 0.05, (v) => v.toFixed(2)],
    ["exposure", "露出 [EV]", -2, 3, 0.05, (v) => (v >= 0 ? "+" : "") + v.toFixed(2)],
  ];

  const S = {
    meta: null,
    bitmap: null,
    mode: 0,
    holdOriginal: false,
    fstopIdx: 0,
    focus: 4,
    dLo: 0.3,
    dHi: 40,
    blur: 1,
    highlight: 0.5,
    lensMM: 50,
    crop: false,
    // Lens character. 1.0 on vig/falloff = the measured Noctilux-M 50/0.95.
    ch: Object.assign({}, NOCTILUX),
    format: "jpeg",
    quality: 95,
    depthLow: null,
    lowW: 0,
    lowH: 0,
    gl: null,
    progPre: null,
    progFinal: null,
    progLayer: null,
    progBlur: null,
    locPre: {},
    locFinal: {},
    locLayer: {},
    locBlur: {},
    fbo: null,
    linearOK: false,
    colorFloat: false,
    maxExport: 8192,
    tex: { photo: null, depth: null, linear: null, matte: null },
    targets: null,
    dirty: false,
    busy: false,
  };

  /* --------------------------------------------------------------- shaders */

  const VERT = `#version 300 es
in vec2 a_pos;
out vec2 v_uv;
void main() {
  v_uv = vec2(a_pos.x * 0.5 + 0.5, 0.5 - a_pos.y * 0.5);
  gl_Position = vec4(a_pos, 0.0, 1.0);
}`;

  // Pre-pass: decode the sRGB photo into a linear-light texture, once per
  // photo, and build the source mip pyramid in linear space.
  const PRE_FRAG = `#version 300 es
precision highp float;

in vec2 v_uv;
out vec4 outColor;

uniform sampler2D u_src;
uniform float u_highlight;   // 0..1
uniform float u_float;       // 1 when the target can hold values > 1

vec3 srgbToLinear(vec3 c) {
  vec3 lo = c / 12.92;
  vec3 hi = pow((c + 0.055) / 1.055, vec3(2.4));
  return mix(lo, hi, step(vec3(0.04045), c));
}

void main() {
  // Framebuffer rows are bottom-up while v_uv is top-down for the on-screen
  // pass. Flip here so this texture has the same orientation as the photo.
  vec2 uv = vec2(v_uv.x, 1.0 - v_uv.y);
  vec3 srgb = texture(u_src, uv).rgb;
  vec3 c = srgbToLinear(srgb);
  // Highlight recovery. A street light is tens to hundreds of times brighter
  // than the sensor's clip point; spread over a large disc it must keep that
  // energy, so clipped points get their radiance back BEFORE the mip pyramid
  // averages them away. Only compact highlights qualify: a clipped pixel
  // whose surroundings (lod 4, ~16 px) are much darker. Skies and white walls
  // have no excess over their surroundings and stay untouched.
  float m = max(srgb.r, max(srgb.g, srgb.b));
  float clip = smoothstep(0.88, 0.99, m);
  vec3 around = srgbToLinear(textureLod(u_src, uv, 4.0).rgb);
  float l = dot(c, vec3(0.2126, 0.7152, 0.0722));
  float la = dot(around, vec3(0.2126, 0.7152, 0.0722));
  // Compact = much brighter than its ~16 px surroundings AND small: a point
  // light. A metal watch band or a white collar is bright over a larger area,
  // so lod 2 (~4 px) must already be near clip for it to count.
  float l2 = dot(srgbToLinear(textureLod(u_src, uv, 2.0).rgb), vec3(0.2126, 0.7152, 0.0722));
  float compact = smoothstep(0.15, 0.6, l - la) * (1.0 - smoothstep(0.35, 0.75, l2 - la));
  float gain = 1.0 + u_float * u_highlight * 60.0 * clip * compact;
  // Sun glints on leaves, wet stones, metal edges: bright local peaks that
  // the camera did not clip still carry several times their neighbourhood's
  // light. A modest gain lets each of them open into its own disc, which is
  // what gives out-of-focus foliage its texture instead of a flat wash.
  float glint = smoothstep(0.06, 0.25, l - la) * smoothstep(0.25, 0.6, m) * (1.0 - clip);
  gain += u_float * u_highlight * 6.0 * glint;
  // Push toward the light's own hue: clipped channels hide its colour.
  vec3 hue = c / max(m, 1e-3);
  outColor = vec4(mix(c, hue, clip * compact * 0.3) * gain, 1.0);
}`;

  // Final pass: original / depth preview, or the Noctilux lens model.
  //
  // Everything is a function of two coordinates: the source point's defocus
  // (inverse depth relative to the focus plane) and its image height h
  // (0 = centre, 1 = frame corner). See docs/LENS_MODEL.md for the maths.
  //
  //   defocus      delta(z,h) = 1/z - 1/s + kappa*h^2      [1/m]
  //                (kappa*h^2 = field curvature: best focus moves with h)
  //   blur disc    D = f_px * (f/N) * |delta| * s/(s-f)     [px]
  //   LoCA         R,B use delta + eps                       (G uses delta)
  //   pupil        stop circle (radius a=0.95/N) intersected with two barrel
  //                circles shifted along the radial direction: cat's eye
  //   astigmatism  pupil stretched tangentially by 1+alpha*h^2: concentric flow
  //   SA           intensity across the disc 1 + sigma*(2 rho^2 - 1)
  //   falloff      exp2(-EV(N) * h^2)
  const FINAL_FRAG = `#version 300 es
precision highp float;
precision highp sampler2D;

in vec2 v_uv;
out vec4 outColor;

uniform sampler2D u_photo;
uniform sampler2D u_depth;
uniform float u_fpxNative;
uniform float u_fmm;
uniform float u_fstop;
uniform float u_focus;
uniform float u_scale;
uniform float u_blur;
uniform float u_maxblur;
uniform float u_highlight;
uniform float u_dnear;
uniform float u_dfar;
uniform int u_mode;
uniform int u_linear;
uniform int u_taps;
uniform vec2 u_res;
// crop (simulated field of view) and lens character
uniform vec2 u_cropOff;
uniform float u_cropScale;
uniform float u_srcPerOut;
uniform float u_vig;        // cat's eye (optical vignetting), 1 = measured Noctilux
uniform float u_falloff;    // light falloff, 1 = measured 3.5 EV at f/0.95
uniform float u_curv;       // field curvature kappa at the corner [1/m]
uniform float u_astig;      // tangential stretch alpha at the corner
uniform float u_saBack;     // SA rim (+) / soft (-) for background discs
uniform float u_saFront;    // same for foreground discs
uniform float u_loca;       // longitudinal CA eps [1/m]
uniform float u_glow;       // SA halo around in-focus highlights
uniform float u_sharp;      // in-focus micro-contrast
uniform float u_feather;    // disc edge softness (melt)
uniform float u_exposure;   // EV
uniform float u_glowLod;
uniform float u_sharpLod;
uniform sampler2D u_near;   // dilated foreground reach / u_maxblur
uniform sampler2D u_orig;   // the photo as shot (sRGB, <= 1), for halo/detail
uniform sampler2D u_matte;  // subject layer from the server (1 = subject)
uniform float u_vigArea[17]; // pupil area left by optical vignetting, h = 0..1

const int MAXTAPS = 192;
const float GOLDEN = 2.399963229728653;
const float PI = 3.14159265359;
const float TAU = 6.28318530718;
// Two-barrel optical vignetting, fitted to the measured disc areas of the
// Noctilux-M 50/0.95 ASPH at f/0.95, 1.4 and 2.0 (RMS error 1.9 %).
const float B1 = 1.344;  const float K1 = 1.204;
const float B2 = 1.513;  const float K2 = 1.106;
const float VPOW = 0.60;

vec3 linearToSrgb(vec3 c) {
  c = max(c, vec3(0.0));
  vec3 lo = c * 12.92;
  vec3 hi = 1.055 * pow(c, vec3(1.0 / 2.4)) - 0.055;
  return mix(lo, hi, step(vec3(0.0031308), c));
}

vec3 encode(vec3 c) {
  return u_linear == 1 ? linearToSrgb(c) : c;
}

float ign(vec2 p) {
  return fract(52.9829189 * fract(dot(p, vec2(0.06711056, 0.00583715))));
}

vec3 origLinear(vec2 uv, float lod) {
  vec3 c = textureLod(u_orig, uv, lod).rgb;
  return mix(c / 12.92, pow((c + 0.055) / 1.055, vec3(2.4)), step(vec3(0.04045), c));
}

vec2 srcUV(vec2 uvOut) {
  return u_cropOff + clamp(uvOut, vec2(0.0), vec2(1.0)) * u_cropScale;
}

// Signed defocus in dioptres (1/m): > 0 in front of the focus surface.
float defocus(float d, float h) {
  return d - 1.0 / clamp(u_focus, 0.05, 4000.0) + u_curv * h * h;
}

// Blur-disc diameter in output pixels for a signed defocus.
float discDiameter(float delta) {
  float smm = clamp(u_focus, 0.05, 4000.0) * 1000.0;
  float mag = smm / max(smm - u_fmm, 1.0);
  float c = (u_fpxNative * u_fmm / max(u_fstop, 0.7)) * abs(delta) * 0.001 * mag;
  return min(c * u_blur * u_scale, u_maxblur);
}

// Disc radius per colour channel (R,B focus eps dioptres away from G).
vec3 discRadius(float delta) {
  float rg = 0.5 * discDiameter(delta);
  float rrb = 0.5 * discDiameter(delta + u_loca);
  return vec3(rrb, rg, rrb);
}

float polygonLimit(float angle) {
  // 11 nearly straight blades; at full aperture the stop is the round barrel.
  const float blades = 11.0;
  float sector = TAU / blades;
  float local = mod(angle + sector * 0.5, sector) - sector * 0.5;
  float poly = cos(PI / blades) / max(cos(local), 0.2);
  return mix(1.0, poly, smoothstep(0.95, 1.4, u_fstop));
}

// Intensity of a source's blur pattern at offset v (px) from the source.
// rad = disc radius (px), sg = sign of defocus, h/er/et = field position.
float psf(vec2 v, float rad, float sg, float h, vec2 er, vec2 et) {
  if (rad < 0.55) return dot(v, v) < 0.36 ? 1.0 : 0.0;
  vec2 q = v / rad;                       // stop radius = 1
  float st = 1.0 + u_astig * h * h;       // tangential stretch
  float qr = dot(q, er) * sqrt(st);
  float qt = dot(q, et) / st;
  float rho = length(vec2(qr, qt));
  float e = 1.0 / rad + u_feather;        // anti-alias + optional softness
  float ang = atan(qt, qr);
  float inStop = 1.0 - smoothstep(1.0 - e, 1.0 + e * 0.25, rho / polygonLimit(ang));
  // Optical vignetting: same disc in f/0.95-pupil units, clipped by the
  // front and rear barrels. Behind / in front of focus the image of the
  // pupil is flipped, so the barrels swap sides.
  float a = 0.95 / max(u_fstop, 0.95);
  vec2 p = vec2(qr, qt) * a;
  float hk = pow(max(h, 0.0), VPOW) * u_vig;
  float ea = e * a;
  float in1 = 1.0 - smoothstep(B1 - ea, B1 + ea * 0.25, length(p - vec2(sg * K1 * hk, 0.0)));
  float in2 = 1.0 - smoothstep(B2 - ea, B2 + ea * 0.25, length(p + vec2(sg * K2 * hk, 0.0)));
  // Spherical aberration: energy moves to the rim on one side of focus and
  // to the centre on the other; scales with aperture area squared.
  float sigma = (sg > 0.0 ? u_saFront : u_saBack) * a * a;
  float inten = max(0.0, 1.0 + sigma * (2.0 * rho * rho - 1.0));
  return inStop * in1 * in2 * inten;
}

vec3 depthRamp(float t) {
  // Monochrome: near = light, far = dark.
  return vec3(mix(0.92, 0.08, clamp(t, 0.0, 1.0)));
}

// Clipped highlights are re-expanded so a street light keeps its energy
// when it is spread over a large disc (the camera clipped it, the lens did not).
vec3 expandHighlight(vec3 c) {
  return c;  // highlight recovery happens in the linear pre-pass (PRE_FRAG)
}

// Soft shoulder above 0.9 so expanded highlights roll off instead of clipping.
vec3 shoulder(vec3 x) {
  const float k = 0.9;
  vec3 over = max(x - k, 0.0);
  return min(x, vec3(k)) + (1.0 - k) * (1.0 - exp(-over / (1.0 - k)));
}

void main() {
  vec2 uvS = srcUV(v_uv);
  vec3 base = textureLod(u_photo, uvS, 0.0).rgb;
  if (u_mode == 2) {
    outColor = vec4(encode(base), 1.0);
    return;
  }

  float d = textureLod(u_depth, uvS, 0.0).r;
  if (u_mode == 1) {
    vec2 dsz = vec2(textureSize(u_depth, 0));
    vec2 tuv = uvS * dsz - 0.5;
    ivec2 i0 = ivec2(floor(tuv));
    vec2 f = clamp(tuv - vec2(i0), 0.0, 1.0);
    ivec2 i1 = min(i0 + 1, ivec2(dsz) - 1);
    i0 = max(i0, ivec2(0));
    float z00 = 1.0 / max(texelFetch(u_depth, i0, 0).r, 1e-6);
    float z10 = 1.0 / max(texelFetch(u_depth, ivec2(i1.x, i0.y), 0).r, 1e-6);
    float z01 = 1.0 / max(texelFetch(u_depth, ivec2(i0.x, i1.y), 0).r, 1e-6);
    float z11 = 1.0 / max(texelFetch(u_depth, i1, 0).r, 1e-6);
    float z = mix(mix(z00, z10, f.x), mix(z01, z11, f.x), f.y);
    float lz = log(max(z, 1e-3));
    float t = (lz - log(u_dnear)) / max(log(u_dfar) - log(u_dnear), 1e-4);
    outColor = vec4(depthRamp(clamp(t, 0.0, 1.0)), 1.0);
    return;
  }

  // Field position of this pixel in the simulated frame.
  vec2 fp = (v_uv - 0.5) * u_res;
  float h = length(fp) / (0.5 * length(u_res));
  vec2 er = length(fp) > 1e-3 ? fp / length(fp) : vec2(1.0, 0.0);
  vec2 et = vec2(-er.y, er.x);

  float delta = defocus(d, h);
  vec3 rad = discRadius(delta);
  float rmax = max(rad.r, max(rad.g, rad.b));

  vec3 col = min(base, vec3(1.0));
  vec3 nw = vec3(0.0);   // foreground coverage gathered below
  vec3 frontCol = vec3(0.0);  // premultiplied front layer, composited last
  vec3 frontA = vec3(0.0);
  float spacingOut = 0.0; // tap spacing in px, for the smoothing pass
  // The reach map was rendered into an FBO whose rows already run in output
  // uv order (see NEAR_FRAG), so it is sampled with v_uv as is.
  float nearReach = texture(u_near, v_uv).r * u_maxblur;
  if (u_mode == 3) { outColor = vec4(vec3(nearReach / u_maxblur), 1.0); return; }
  if (max(rmax, nearReach) >= 0.55) {
    // Scatter-as-gather: tap a neighbourhood and ask, for each neighbour,
    // how much of ITS blur pattern lands on this pixel. A sharp neighbour
    // has a tiny pattern, so it never smears into a blurred background.
    // Neighbours NEARER than this pixel are composited on top as coverage
    // (premultiplied): a foreground disc of radius r spreads its energy over
    // pi r^2, so each tap adds psf * tapArea / (pi r^2) of opacity.
    float st = 1.0 + u_astig * h * h;
    float R = max(rmax, nearReach) * st;
    float tapArea = PI * R * R / float(u_taps);
    vec3 nsum = vec3(0.0);
    float spacing = R * sqrt(PI / float(u_taps));
    spacingOut = spacing;
    // Pre-filter each tap over (slightly more than) its own share of the
    // disc, so a point light is always caught by some tap: no aliasing rings.
    float lod = clamp(log2(max(1.0, spacing * u_srcPerOut)) + 0.25, 0.0, 7.0);
    float spin = ign(gl_FragCoord.xy) * TAU;
    float jit = ign(gl_FragCoord.yx + 17.0);
    vec3 sum = vec3(0.0);
    vec3 wsum = vec3(0.0);
    vec3 fill = vec3(0.0);   // what lies behind the front layer (unweighted)
    float fillW = 0.0;
    for (int i = 0; i < MAXTAPS; i++) {
      if (i >= u_taps) break;
      float fi = float(i) + 0.5;
      float r = sqrt((float(i) + fract(jit + float(i) * 0.618034)) / float(u_taps)) * R;
      float ang = fi * GOLDEN + spin;
      vec2 o = vec2(cos(ang), sin(ang)) * r;
      vec2 suv = srcUV(v_uv + o / u_res);
      vec3 sc = expandHighlight(textureLod(u_photo, suv, lod).rgb);
      float sd = textureLod(u_depth, suv, 0.0).r;
      float sdel = defocus(sd, h);
      vec3 srad = discRadius(sdel);
      // Recovered highlight energy only matters once it is spread wide; on a
      // barely defocused point (a glint on a coat, snow) the clipped value is
      // what the eye expects, so blend the recovery in with the disc size.
      // (6-20 px: a watch face or a sheen on skin near focus keeps its look;
      // a street light thrown into a large disc gets its energy back.)
      sc = mix(min(sc, vec3(1.0)), sc, smoothstep(12.0, 36.0, srad.g));
      float sg = sdel >= 0.0 ? 1.0 : -1.0;
      vec3 w = vec3(psf(-o, srad.r, sg, h, er, et),
                    psf(-o, srad.g, sg, h, er, et),
                    psf(-o, srad.b, sg, h, er, et));
      // Two optical layers. FRONT: anything in front of the focus surface
      // that is visibly blurred. Its light spreads over its whole disc and
      // only partly covers what is behind it, on both sides of its outline,
      // so it is composited as coverage (premultiplied, energy-normalised).
      // A pixel inside a front object near its edge is therefore only about
      // half covered and lets the scene behind show through: the edge of a
      // blurred foreground object melts inward as well as outward instead of
      // ending in a cut-out line.
      bool front = sdel > 0.0 && srad.g > 1.5 && (sd > d * 1.03 + 0.01 || sdel >= delta - 1e-4);
      if (!front) { fill += sc; fillW += 1.0; }
      if (front) {
        // The cat's-eye pupil is smaller than the stop, but it passes the
        // same light per unit area: a source's energy is spread over the
        // area that is left, not over the full disc.
        float hi = clamp(h, 0.0, 1.0) * 16.0;
        int h0 = int(floor(hi));
        float vigA = mix(u_vigArea[h0], u_vigArea[min(h0 + 1, 16)], fract(hi));
        vec3 cov = w * tapArea / (PI * max(srad * srad, vec3(0.25)) * max(vigA, 0.05));
        nsum += sc * cov;
        nw += cov;
      } else {
        // Energy conservation: a disc of radius r spreads its light over
        // pi r^2, so per unit area it weighs 1/r^2 (the constant pi cancels
        // in the normalisation).
        vec3 we = w / max(srad * srad, vec3(0.25));
        sum += sc * we;
        wsum += we;
      }
    }
    vec3 own = rmax >= 0.55 ? expandHighlight(base) : min(base, vec3(1.0));
    // Behind the front layer: the back layer's own gather where it has one;
    // for a pixel that is itself front, its background is hidden in the
    // photo, so the nearest visible non-front neighbours stand in for it.
    vec3 hidden = fillW > 0.0 ? fill / fillW : own;
    bool selfFront = delta > 0.0 && rmax > 1.5;
    vec3 behind = wsum.g > 1e-8 ? sum / max(wsum, vec3(1e-9)) : (selfFront ? hidden : own);
    frontA = clamp(nw, 0.0, 1.0);
    frontCol = nsum / max(nw, vec3(1e-4));
    col = behind;
  }

  // ---- Two layers: the in-focus subject and everything else -------------
  // A real lens does nothing to what is in focus except a faint veil. So the
  // subject layer (the matte from the server, hair-level edges) is the photo
  // as shot wherever its own blur would be under a few pixels. A slightly
  // defocused hand or watch inside the subject is NOT run through the bokeh
  // gather (which is where specular glints picked up a plastic sheen).
  float matte = texture(u_matte, uvS).r;
  float sharpZone = 1.0 - smoothstep(0.6, 2.5, rmax);          // truly in focus
  float subjZone = matte * (1.0 - smoothstep(3.0, 8.0, rmax));  // subject, near focus
  float layer = max(sharpZone, subjZone);

  // Calm resolution: luminance-only unsharp mask at ~2 px, soft-limited so
  // speculars, zips and watch bands cannot ring or sparkle.
  vec3 o0 = origLinear(uvS, 0.0);
  float lum0 = dot(o0, vec3(0.2126, 0.7152, 0.0722));
  float lumB = dot(origLinear(uvS, u_sharpLod), vec3(0.2126, 0.7152, 0.0722));
  float dl = lum0 - lumB;
  float lim = 0.04 + 0.15 * lumB;
  dl = lim * dl / (lim + abs(dl));
  vec3 crisp = o0 * (1.0 + u_sharp * dl / max(lum0, 1e-3));
  col = mix(col, crisp, layer);
  if (u_mode == 4) { outColor = vec4(frontA.g, nearReach / u_maxblur * 4.0, rmax / u_maxblur * 4.0, 1.0); return; }
  // The front layer (foreground bokeh) goes over everything behind it,
  // including the crisp in-focus layer, exactly once.
  col = mix(col, frontCol, frontA);

  // Spherical-aberration light: in the defocused field a clamped veil makes
  // backlit areas glow; in focus only a faint, wide skirt from bright light
  // sources (never from a watch face or a white collar).
  float a = 0.95 / max(u_fstop, 0.95);
  vec3 s2 = origLinear(uvS, u_glowLod + 2.0);
  vec3 hFocus = 0.6 * max(s2 - 0.70, 0.0);
  vec3 hVeil = 0.8 * max(min(s2, vec3(1.0)) - 0.40, 0.0);
  col += u_glow * a * a * a * mix(hVeil, hFocus, layer) * vec3(1.0, 0.82, 1.06);

  // Light falloff, measured: 3.5 / 2.5 / 1.8 / 1.2 / 0.6 / 0.4 EV.
  // Piecewise-linear in stops between the measured points.
  float ln = log2(max(u_fstop, 0.95) / 0.95);   // 0, .56, 1.07, 1.56, 2.07, 2.56
  float ev = ln < 0.56 ? mix(3.5, 2.5, ln / 0.56)
           : ln < 1.07 ? mix(2.5, 1.8, (ln - 0.56) / 0.51)
           : ln < 1.56 ? mix(1.8, 1.2, (ln - 1.07) / 0.49)
           : ln < 2.07 ? mix(1.2, 0.6, (ln - 1.56) / 0.51)
           : ln < 2.56 ? mix(0.6, 0.4, (ln - 2.07) / 0.49) : 0.4;
  col *= exp2(-u_falloff * ev * h * h);

  col = max(col, 0.0) * exp2(u_exposure);
  if (u_linear == 1) col = shoulder(col);
  // Alpha carries the gather's tap spacing (0 = in focus) for SMOOTH_FRAG.
  float sharpLayer = max(1.0 - smoothstep(0.6, 2.5, rmax), 0.0);
  outColor = vec4(encode(col), clamp(spacingOut / 24.0, 0.0, 1.0) * (1.0 - sharpLayer));
}`;

  // Smoothing pass. A disc of radius R sampled with N taps leaves a grain of
  // about R*sqrt(pi/N): visible as a mosaic in very large f/0.95 blur. Each
  // blurred pixel is averaged with neighbours within that grain that are
  // themselves at least half as blurred, so the grain melts while in-focus
  // pixels and the edges of sharp objects are never touched.
  const SMOOTH_FRAG = `#version 300 es
precision highp float;
in vec2 v_uv;
out vec4 outColor;
uniform sampler2D u_src;
uniform float u_grain;      // the photo's sensor-noise sigma (sRGB units)
uniform float u_seed;
const float GOLDEN = 2.399963229728653;

// Grain: the gather averaged the photo's own sensor noise away in the
// blurred areas; putting the same amount back is what stops them reading as
// painted next to the (still grainy) in-focus areas.
vec3 regrain(vec3 c, float blurred) {
  vec2 gp = gl_FragCoord.xy + u_seed;
  float n1 = fract(sin(dot(gp, vec2(12.9898, 78.233))) * 43758.5453);
  float n2 = fract(sin(dot(gp, vec2(39.3468, 11.135))) * 24634.6345);
  float g = sqrt(-2.0 * log(max(n1, 1e-4))) * cos(6.2831853 * n2);
  float lum = dot(c, vec3(0.2126, 0.7152, 0.0722));
  return c + vec3(u_grain * g * blurred * (0.5 + sqrt(clamp(lum, 0.0, 1.0))));
}

void main() {
  ivec2 p = ivec2(gl_FragCoord.xy);
  ivec2 sz = textureSize(u_src, 0);
  vec4 c = texelFetch(u_src, p, 0);
  float sp = c.a * 24.0;
  float blurred = smoothstep(0.0, 0.04, c.a);
  if (sp < 0.9) { outColor = vec4(regrain(c.rgb, blurred), 1.0); return; }
  float rad = min(sp * 1.1, 24.0);
  vec3 sum = c.rgb;
  float wsum = 1.0;
  for (int i = 0; i < 16; i++) {
    float fi = float(i) + 0.5;
    float r = sqrt(fi / 16.0) * rad;
    float ang = fi * GOLDEN;
    ivec2 q = clamp(p + ivec2(round(vec2(cos(ang), sin(ang)) * r)), ivec2(0), sz - 1);
    vec4 s = texelFetch(u_src, q, 0);
    float w = step(sp * 0.5, s.a * 24.0);
    sum += s.rgb * w;
    wsum += w;
  }
  outColor = vec4(regrain(sum / wsum, blurred), 1.0);
}`;

  // Near-field reach map. A blurred foreground object spreads over whatever
  // is behind it, so a sharp pixel must still look for foreground discs that
  // reach it. Pass 1 writes, per low-res cell, the largest foreground disc
  // radius in the cell; pass 2 (run twice, x then y) dilates it by distance.
  const NEAR_FRAG = `#version 300 es
precision highp float;
precision highp sampler2D;
in vec2 v_uv;
out vec4 outColor;
uniform sampler2D u_depth;
uniform vec2 u_cropOff;
uniform float u_cropScale;
uniform vec2 u_res;        // output (canvas) resolution
uniform vec2 u_cell;       // cell size in output pixels
uniform float u_fpxNative;
uniform float u_fmm;
uniform float u_fstop;
uniform float u_focus;
uniform float u_scale;
uniform float u_blur;
uniform float u_maxblur;
uniform float u_curv;
uniform float u_loca;
float discDiameter(float delta) {
  float smm = clamp(u_focus, 0.05, 4000.0) * 1000.0;
  float mag = smm / max(smm - u_fmm, 1.0);
  float c = (u_fpxNative * u_fmm / max(u_fstop, 0.7)) * abs(delta) * 0.001 * mag;
  return min(c * u_blur * u_scale, u_maxblur);
}
void main() {
  vec2 uvO = vec2(v_uv.x, 1.0 - v_uv.y);
  float best = 0.0;
  for (int j = 0; j < 4; j++) for (int i = 0; i < 4; i++) {
    vec2 o = (vec2(float(i), float(j)) - 1.5) / 4.0 * u_cell / u_res;
    vec2 uv = clamp(uvO + o, 0.0, 1.0);
    vec2 fp = (uv - 0.5) * u_res;
    float h = length(fp) / (0.5 * length(u_res));
    float d = textureLod(u_depth, u_cropOff + uv * u_cropScale, 0.0).r;
    float delta = d - 1.0 / clamp(u_focus, 0.05, 4000.0) + u_curv * h * h;
    if (delta > 0.0) best = max(best, 0.5 * discDiameter(delta + u_loca));
  }
  outColor = vec4(best / max(u_maxblur, 1.0), 0.0, 0.0, 1.0);
}`;

  const DILATE_FRAG = `#version 300 es
precision highp float;
in vec2 v_uv;
out vec4 outColor;
uniform sampler2D u_src;
uniform vec2 u_dir;        // one texel step in uv
uniform float u_cellPx;    // texel size in output pixels
uniform float u_maxblur;
void main() {
  vec2 uv = vec2(v_uv.x, 1.0 - v_uv.y);
  float best = texture(u_src, uv).r;
  for (int k = 1; k <= 48; k++) {
    float dist = (float(k) - 1.0) * u_cellPx;          // conservative
    if (dist > u_maxblur) break;
    float a = texture(u_src, uv + u_dir * float(k)).r;
    float b = texture(u_src, uv - u_dir * float(k)).r;
    if (a * u_maxblur >= dist) best = max(best, a);
    if (b * u_maxblur >= dist) best = max(best, b);
  }
  outColor = vec4(best, 0.0, 0.0, 1.0);
}`;

  // Split the photo into premultiplied near/far layers. RGB is filtered as
  // coverage-weighted colour and A is coverage. The second output is
  // radius*coverage, which becomes the layer's CoC pyramid.
  const LAYER_FRAG = `#version 300 es
precision highp float;
precision highp sampler2D;

in vec2 v_uv;
out vec4 outColor;

uniform sampler2D u_photo;
uniform sampler2D u_depth;
uniform float u_fpxNative;
uniform float u_fmm;
uniform float u_fstop;
uniform float u_focus;
uniform float u_scale;
uniform float u_blur;
uniform float u_highlight;
uniform float u_maxblur;
uniform float u_infoScale;
uniform int u_layer;
uniform int u_info;
uniform int u_linear;

// d = inverse depth (1/m). u_focus in m, u_fmm = simulated focal (mm),
// u_fpxNative = the photo's own focal length in pixels. Returns CoC diameter
// in target pixels. Linear in u_fmm (no quadratic), exact thin-lens mag term.
float cocDiameter(float d) {
  float s = clamp(u_focus, 0.05, 4000.0);
  float smm = s * 1000.0;
  float mag = smm / max(smm - u_fmm, 1.0);
  float c = (u_fpxNative * u_fmm / max(u_fstop, 0.7))
          * abs(d - 1.0 / s) * 0.001 * mag;
  return c * u_blur * u_scale;
}

// Highlight bloom, gated by LOCAL contrast: a compact specular gains energy,
// while a flat bright region (overcast sky, snow, a white wall) has no excess
// over its own blurred neighbourhood and is left alone. A global boost here
// clipped skies to white; a Karis compress/expand pair is exact on flat
// regions but caps the slider at ~1.04-1.33x, so the slider did nothing.
vec3 hdrExpand(vec3 c, vec2 uv, float spread) {
  float l = dot(c, vec3(0.2126, 0.7152, 0.0722));
  float bg = dot(textureLod(u_photo, uv, 5.0).rgb, vec3(0.2126, 0.7152, 0.0722));
  float excess = max(0.0, l - bg);
  float t = smoothstep(0.02, 0.30, excess);
  float gain = 1.0 + float(u_linear) * u_highlight * 12.0 * t * spread;
  return c * gain;
}

void main() {
  vec2 uv = vec2(v_uv.x, 1.0 - v_uv.y);
  float d = textureLod(u_depth, uv, 0.0).r;
  float dFocus = 1.0 / clamp(u_focus, 0.05, 4000.0);
  float band = max(dFocus * 0.02, 1e-4);
  float nearPart = smoothstep(dFocus - band, dFocus + band, d);
  float belongs = u_layer == 0 ? nearPart : 1.0 - nearPart;
  float radius = 0.5 * min(cocDiameter(d), u_maxblur);

  if (u_info == 1) {
    outColor = vec4(radius * belongs / u_infoScale, 0.0, 0.0, 1.0);
    return;
  }

  vec3 c = textureLod(u_photo, uv, 0.0).rgb;
  c = hdrExpand(c, uv, smoothstep(0.5, 6.0, radius));
  outColor = vec4(c * belongs, belongs);
}`;

  // Blur one layer using its own CoC field. The mip probe pulls a filled
  // radius and colour from coarser levels where the layer is occluded. The
  // aperture is a fixed nine-blade polygon across the frame; the per-pixel
  // phase changes sample placement, not the polygon's orientation.
  const LAYER_BLUR_FRAG = `#version 300 es
precision highp float;
precision highp sampler2D;

in vec2 v_uv;
out vec4 outColor;

uniform sampler2D u_layerTex;
uniform sampler2D u_infoTex;
uniform sampler2D u_depth;
uniform vec2 u_res;
uniform float u_fpxNative;
uniform float u_fmm;
uniform float u_fstop;
uniform float u_focus;
uniform float u_scale;
uniform float u_blur;
uniform float u_maxblur;
uniform float u_maxLod;
uniform float u_infoScale;
uniform int u_layer;
uniform int u_taps;

const int MAXTAPS = 192;
const float GOLDEN = 2.399963229728653;
const float PI = 3.14159265359;
const float TAU = 6.28318530718;

// d = inverse depth (1/m). u_focus in m, u_fmm = simulated focal (mm),
// u_fpxNative = the photo's own focal length in pixels. Returns CoC diameter
// in target pixels. Linear in u_fmm (no quadratic), exact thin-lens mag term.
float cocDiameter(float d) {
  float s = clamp(u_focus, 0.05, 4000.0);
  float smm = s * 1000.0;
  float mag = smm / max(smm - u_fmm, 1.0);
  float c = (u_fpxNative * u_fmm / max(u_fstop, 0.7))
          * abs(d - 1.0 / s) * 0.001 * mag;
  return c * u_blur * u_scale;
}

float ign(vec2 p) {
  return fract(52.9829189 * fract(dot(p, vec2(0.06711056, 0.00583715))));
}

float polygonLimit(float angle, float radius) {
  const float blades = 9.0;
  float sector = TAU / blades;
  float local = mod(angle + 0.17 + sector * 0.5, sector) - sector * 0.5;
  return radius * cos(PI / blades) / max(cos(local), 0.20);
}

void main() {
  vec2 uv = vec2(v_uv.x, 1.0 - v_uv.y);
  float d = textureLod(u_depth, uv, 0.0).r;
  float dFocus = 1.0 / clamp(u_focus, 0.05, 4000.0);
  float band = max(dFocus * 0.02, 1e-4);
  float nearPart = smoothstep(dFocus - band, dFocus + band, d);
  float belongs = u_layer == 0 ? nearPart : 1.0 - nearPart;
  float radius = belongs > 0.5 ? 0.5 * min(cocDiameter(d), u_maxblur) : 0.0;

  // Far layer: first covered mip fills occluded background (keep the break).
  // Near layer: take the MAX radius across covered mips so a blurry foreground
  // object is not cut off by a nearer, sharper pixel on top of it.
  for (int probe = 0; probe < 12; probe++) {
    float lod = min(float(probe), u_maxLod);
    float coverage = textureLod(u_layerTex, uv, lod).a;
    if (coverage > 0.02) {
      float packedRadius = textureLod(u_infoTex, uv, lod).r * u_infoScale;
      float cand = packedRadius / max(coverage, 1e-4);
      radius = max(radius, cand);
      if (u_layer == 1) break;   // far: first hit is the fill we want
    }
    if (lod >= u_maxLod) break;
  }

  if (radius < 0.55) {
    vec4 direct = textureLod(u_layerTex, uv, 0.0);
    if (u_layer == 1) {
      float coverage = smoothstep(0.0, 0.08, direct.a);
      vec3 colour = direct.rgb / max(direct.a, 1e-4);
      outColor = vec4(colour * coverage, coverage);
    } else {
      outColor = direct;
    }
    return;
  }

  // Mechanical vignetting: the usable aperture shrinks toward the frame edge.
  vec2 field = (uv - 0.5) * 2.0;
  field.x *= u_res.x / max(u_res.y, 1.0);
  float wide = 1.0 - smoothstep(1.6, 8.0, u_fstop);

  float spin = ign(gl_FragCoord.xy + vec2(float(u_layer) * 19.0, 0.0)) * TAU;
  // Pre-filter to the actual tap spacing so blades stay crisp but noise-free:
  // Vogel spacing ~ radius * sqrt(pi / taps); one mip texel is 2^lod.
  float lod = clamp(log2(max(1.0, radius * sqrt(PI / float(u_taps)))) - 0.5, 0.0, u_maxLod);
  vec4 sum = vec4(0.0);
  vec4 sumRaw = vec4(0.0);
  float wsum = 0.0;
  for (int i = 0; i < MAXTAPS; i++) {
    if (i >= u_taps) break;
    float fi = float(i) + 0.5;
    float angle = fi * GOLDEN + spin;
    float limit = polygonLimit(angle, radius);
    float r = sqrt(fi / float(u_taps)) * limit;
    vec2 off = vec2(cos(angle), sin(angle)) * r / u_res;
    // Mechanical vignetting: off-axis, the aperture is the intersection of two
    // offset circles along the radial field vector -> almond ("cat's eye").
    // off is in UV units; divide the PIXEL offset by the radius to get the
    // tap's position in the unit aperture disc.
    float rpx = length(off * u_res);
    vec2 ap = vec2(cos(angle), sin(angle)) * (rpx / max(radius, 1e-3));
    float vig = 0.55 * wide * smoothstep(0.2, 1.2, length(field));
    vec2 radial = normalize(field + vec2(1e-4));
    float sgn = u_layer == 0 ? 1.0 : -1.0;       // near/far clip opposite rims
    float d1 = length(ap - sgn * vig * radial);
    float d2 = length(ap + sgn * vig * radial);
    float catW = smoothstep(1.0, 0.92, max(d1, d2));
    vec2 sampleUV = clamp(uv + off, vec2(0.0), vec2(1.0));
    vec4 s = textureLod(u_layerTex, sampleUV, lod);
    // The sample's own CoC radius (packed radius / coverage). A tap only
    // contributes if its blur disc actually reaches this pixel — this is what
    // stops a sharp mid-ground object smearing into the far background.
    float sCov = max(s.a, 1e-4);
    float sRad = textureLod(u_infoTex, sampleUV, lod).r * u_infoScale / sCov;
    float reach = smoothstep(r - 1.0, r + 1.0, sRad);
    float w = reach * catW;
    sum += s * w;
    sumRaw += s;
    wsum += w;
  }
  // If every tap was rejected (empty region of this layer), fall back to the
  // unweighted average instead of dividing by ~zero.
  sum = wsum > 1e-3 ? sum / wsum : sumRaw / float(u_taps);

  if (u_layer == 1) {
    float coverage = smoothstep(0.0, 0.08, sum.a);
    vec3 colour = sum.rgb / max(sum.a, 1e-4);
    outColor = vec4(colour * coverage, coverage);
  } else {
    outColor = sum;
  }
}`;

  /* -------------------------------------------------------------- webgl init */

  function compile(gl, type, src) {
    const sh = gl.createShader(type);
    gl.shaderSource(sh, src);
    gl.compileShader(sh);
    if (!gl.getShaderParameter(sh, gl.COMPILE_STATUS)) {
      throw new Error(gl.getShaderInfoLog(sh) || "shader compile failed");
    }
    return sh;
  }

  function makeProgram(gl, fragment, label) {
    const prog = gl.createProgram();
    gl.attachShader(prog, compile(gl, gl.VERTEX_SHADER, VERT));
    gl.attachShader(prog, compile(gl, gl.FRAGMENT_SHADER, fragment));
    gl.linkProgram(prog);
    if (!gl.getProgramParameter(prog, gl.LINK_STATUS)) {
      throw new Error(gl.getProgramInfoLog(prog) || (label + " link failed"));
    }
    return prog;
  }

  function uniformLocations(gl, prog, names) {
    const out = {};
    for (const name of names) out[name] = gl.getUniformLocation(prog, name);
    return out;
  }

  function glError(gl, label, fail = true) {
    const code = gl.getError();
    if (code === gl.NO_ERROR) return;
    const msg = label + ": WebGL error 0x" + code.toString(16);
    if (fail) throw new Error(msg);
    console.error(msg);
  }

  // GPU reset (webglcontextlost): keep the page alive, then rebuild every GL
  // object and re-upload the photo, depth and matte once the context returns.
  function watchContext() {
    const canvas = $("view");
    canvas.addEventListener("webglcontextlost", (e) => {
      e.preventDefault();
      console.warn("webglcontextlost");
      overlay(true, "GPU を復帰しています", "少し待ってください", 50);
    });
    canvas.addEventListener("webglcontextrestored", () => {
      console.warn("webglcontextrestored");
      try {
        S.targets = null;
        S.postSize = [0, 0];
        initGL();
        if (S.src) {
          uploadMatte(S.src.matte);
          uploadTextures(S.src.bmp, S.src.depth, S.src.meta);
        }
        overlay(false);
        requestRender();
      } catch (err) { showError(err); }
    });
  }

  function initGL() {
    const canvas = $("view");
    const gl = canvas.getContext("webgl2", {
      antialias: false,
      alpha: false,
      depth: false,
      stencil: false,
      preserveDrawingBuffer: true,
      powerPreference: "high-performance",
    });
    if (!gl) throw new Error("WebGL2 is not available in this browser.");
    S.gl = gl;

    S.progFinal = makeProgram(gl, FINAL_FRAG, `final`);
    S.progLayer = makeProgram(gl, LAYER_FRAG, `layer`);
    S.progBlur = makeProgram(gl, LAYER_BLUR_FRAG, `layer blur`);
    S.progPre = makeProgram(gl, PRE_FRAG, `pre-pass`);
    S.progNear = makeProgram(gl, NEAR_FRAG, `near reach`);
    S.progSmooth = makeProgram(gl, SMOOTH_FRAG, `smooth`);
    S.locSmooth = uniformLocations(gl, S.progSmooth, [`u_src`, `u_grain`, `u_seed`]);
    S.postTex = gl.createTexture();
    S.postSize = [0, 0];
    S.progDilate = makeProgram(gl, DILATE_FRAG, `near dilate`);
    S.locNear = uniformLocations(gl, S.progNear, [
      `u_depth`, `u_cropOff`, `u_cropScale`, `u_res`, `u_cell`, `u_fpxNative`, `u_fmm`,
      `u_fstop`, `u_focus`, `u_scale`, `u_blur`, `u_maxblur`, `u_curv`, `u_loca`,
    ]);
    S.locDilate = uniformLocations(gl, S.progDilate, [`u_src`, `u_dir`, `u_cellPx`, `u_maxblur`]);
    S.nearTex = [gl.createTexture(), gl.createTexture()];
    S.nearSize = [0, 0];
    S.locFinal = uniformLocations(gl, S.progFinal, [
      `u_photo`, `u_depth`, `u_fpxNative`, `u_fmm`,
      `u_fstop`, `u_focus`, `u_scale`, `u_blur`, `u_maxblur`, `u_highlight`,
      `u_dnear`, `u_dfar`, `u_mode`, `u_linear`, `u_taps`, `u_res`,
      `u_cropOff`, `u_cropScale`, `u_srcPerOut`, `u_vig`, `u_falloff`, `u_curv`,
      `u_astig`, `u_saBack`, `u_saFront`, `u_loca`, `u_glow`, `u_sharp`,
      `u_feather`, `u_exposure`, `u_glowLod`, `u_sharpLod`, `u_near`, `u_orig`, `u_matte`, `u_vigArea`,
    ]);
    S.locLayer = uniformLocations(gl, S.progLayer, [
      `u_photo`, `u_depth`, `u_fpxNative`, `u_fmm`, `u_fstop`, `u_focus`,
      `u_scale`, `u_blur`, `u_highlight`, `u_maxblur`, `u_infoScale`,
      `u_layer`, `u_info`, `u_linear`,
    ]);
    S.locBlur = uniformLocations(gl, S.progBlur, [
      `u_layerTex`, `u_infoTex`, `u_depth`, `u_res`, `u_fpxNative`, `u_fmm`,
      `u_fstop`, `u_focus`, `u_scale`, `u_blur`, `u_maxblur`,
      `u_maxLod`, `u_infoScale`, `u_layer`, `u_taps`,
    ]);
    S.locPre.u_src = gl.getUniformLocation(S.progPre, "u_src");
    S.locPre.u_highlight = gl.getUniformLocation(S.progPre, "u_highlight");
    S.locPre.u_float = gl.getUniformLocation(S.progPre, "u_float");
    S.fbo = gl.createFramebuffer();

    const buf = gl.createBuffer();
    gl.bindBuffer(gl.ARRAY_BUFFER, buf);
    gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([-1, -1, 3, -1, -1, 3]), gl.STATIC_DRAW);
    for (const key of ["photo", "depth", "linear", "matte"]) {
      const t = gl.createTexture();
      gl.bindTexture(gl.TEXTURE_2D, t);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
      S.tex[key] = t;
    }

    const dims = gl.getParameter(gl.MAX_VIEWPORT_DIMS);
    S.maxExport = Math.max(1, Math.min(
      gl.getParameter(gl.MAX_TEXTURE_SIZE),
      gl.getParameter(gl.MAX_RENDERBUFFER_SIZE),
      dims[0],
      dims[1],
    ));
    S.colorFloat = !!(gl.getExtension("EXT_color_buffer_float") ||
                      gl.getExtension("EXT_color_buffer_half_float"));
    gl.pixelStorei(gl.UNPACK_ALIGNMENT, 1);
    gl.pixelStorei(gl.UNPACK_FLIP_Y_WEBGL, false);
    glError(gl, "WebGL initialisation");
  }

  // Attribute locations are per-program state, and the pre-pass program is a
  // different program — re-point the shared quad buffer at whichever program
  // is about to draw.
  function useQuad(prog) {
    const gl = S.gl;
    if (prog._aPos === undefined) prog._aPos = gl.getAttribLocation(prog, "a_pos");
    gl.enableVertexAttribArray(prog._aPos);
    gl.vertexAttribPointer(prog._aPos, 2, gl.FLOAT, false, 0, 0);
  }

  // Render the sRGB photo texture into the linear-light target, once per
  // photo. Half float where the driver can render to it; an 8-bit linear
  // target as fallback (the pipeline stays linear, it just bands sooner in
  // the shadows). If even that fails, S.linearOK stays false and render()
  // falls back to the raw photo texture with the legacy gamma behaviour.
  function buildLinearTexture(w, h) {
    const gl = S.gl;
    const canFloat = S.colorFloat;
    gl.bindTexture(gl.TEXTURE_2D, S.tex.linear);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR_MIPMAP_LINEAR);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
    if (canFloat) {
      gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA16F, w, h, 0, gl.RGBA, gl.HALF_FLOAT, null);
    } else {
      gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA8, w, h, 0, gl.RGBA, gl.UNSIGNED_BYTE, null);
    }
    gl.bindFramebuffer(gl.FRAMEBUFFER, S.fbo);
    gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, S.tex.linear, 0);
    const ok = gl.checkFramebufferStatus(gl.FRAMEBUFFER) === gl.FRAMEBUFFER_COMPLETE;
    if (ok) {
      gl.viewport(0, 0, w, h);
      gl.useProgram(S.progPre);
      gl.activeTexture(gl.TEXTURE0);
      gl.bindTexture(gl.TEXTURE_2D, S.tex.photo);
      gl.uniform1i(S.locPre.u_src, 0);
      gl.uniform1f(S.locPre.u_highlight, S.highlight);
      gl.uniform1f(S.locPre.u_float, canFloat ? 1 : 0);
      useQuad(S.progPre);
      gl.drawArrays(gl.TRIANGLES, 0, 3);
    }
    gl.bindFramebuffer(gl.FRAMEBUFFER, null);
    if (ok) {
      gl.bindTexture(gl.TEXTURE_2D, S.tex.linear);
      gl.generateMipmap(gl.TEXTURE_2D);
      glError(gl, "linear photo mip pyramid");
    }
    S.linearOK = ok;
    return ok;
  }

  const halfFloatScratch = new Float32Array(1);
  const halfBitsScratch = new Uint32Array(halfFloatScratch.buffer);

  function floatToHalf(value) {
    halfFloatScratch[0] = value;
    const bits = halfBitsScratch[0];
    const sign = (bits >>> 16) & 0x8000;
    const exponent = (bits >>> 23) & 0xff;
    let mantissa = bits & 0x7fffff;

    if (exponent === 0xff) return sign | 0x7c00 | (mantissa ? 0x0200 : 0);
    let halfExp = exponent - 127 + 15;
    if (halfExp >= 0x1f) return sign | 0x7c00;
    if (halfExp <= 0) {
      if (halfExp < -10) return sign;
      mantissa |= 0x800000;
      const shift = 14 - halfExp;
      let halfMant = mantissa >>> shift;
      const remainder = mantissa & ((1 << shift) - 1);
      const halfway = 1 << (shift - 1);
      if (remainder > halfway || (remainder === halfway && (halfMant & 1))) halfMant++;
      return sign | halfMant;
    }

    let halfMant = mantissa >>> 13;
    const remainder = mantissa & 0x1fff;
    if (remainder > 0x1000 || (remainder === 0x1000 && (halfMant & 1))) {
      halfMant++;
      if (halfMant === 0x400) {
        halfMant = 0;
        halfExp++;
        if (halfExp >= 0x1f) return sign | 0x7c00;
      }
    }
    return sign | (halfExp << 10) | halfMant;
  }

  function resizeDepthHalf(depthRaw, sourceW, sourceH, targetW, targetH) {
    const expected = sourceW * sourceH * 2;
    if (depthRaw.byteLength < expected) {
      throw new Error("depth buffer is shorter than its metadata dimensions");
    }
    const source = new Uint16Array(depthRaw);
    if (sourceW === targetW && sourceH === targetH) return source;

    const out = new Uint16Array(targetW * targetH);
    for (let y = 0; y < targetH; y++) {
      const sy = Math.max(0, Math.min(sourceH - 1, (y + 0.5) * sourceH / targetH - 0.5));
      const y0 = Math.floor(sy), y1 = Math.min(sourceH - 1, y0 + 1);
      const fy = sy - y0;
      for (let x = 0; x < targetW; x++) {
        const sx = Math.max(0, Math.min(sourceW - 1, (x + 0.5) * sourceW / targetW - 0.5));
        const x0 = Math.floor(sx), x1 = Math.min(sourceW - 1, x0 + 1);
        const fx = sx - x0;
        const d00 = halfToFloat(source[y0 * sourceW + x0]);
        const d10 = halfToFloat(source[y0 * sourceW + x1]);
        const d01 = halfToFloat(source[y1 * sourceW + x0]);
        const d11 = halfToFloat(source[y1 * sourceW + x1]);
        const top = d00 + (d10 - d00) * fx;
        const bottom = d01 + (d11 - d01) * fx;
        out[y * targetW + x] = floatToHalf(top + (bottom - top) * fy);
      }
    }
    return out;
  }

  // Sensor-noise estimate (sRGB units): median absolute Laplacian of the
  // luminance over a full-resolution centre crop, scaled to a Gaussian sigma
  // (Immerkaer's method). Texture inflates it a little; it is capped.
  function measureGrain(bmp) {
    try {
      const W = Math.min(512, bmp.width), H = Math.min(512, bmp.height);
      const c = document.createElement("canvas");
      c.width = W; c.height = H;
      const x = c.getContext("2d", { willReadFrequently: true });
      x.drawImage(bmp, (bmp.width - W) / 2, (bmp.height - H) / 2, W, H, 0, 0, W, H);
      const d = x.getImageData(0, 0, W, H).data;
      const L = new Float32Array(W * H);
      for (let i = 0; i < W * H; i++) L[i] = (0.2126 * d[4 * i] + 0.7152 * d[4 * i + 1] + 0.0722 * d[4 * i + 2]) / 255;
      const v = [];
      for (let y = 1; y < H - 1; y += 2) for (let xx = 1; xx < W - 1; xx += 2) {
        const i = y * W + xx;
        v.push(Math.abs(L[i - W - 1] - 2 * L[i - W] + L[i - W + 1] - 2 * L[i - 1] + 4 * L[i] - 2 * L[i + 1] + L[i + W - 1] - 2 * L[i + W] + L[i + W + 1]));
      }
      v.sort((a, b) => a - b);
      const sigma = v[v.length >> 1] * 1.4826 / 6;
      return Math.min(0.03, Math.max(0.002, sigma));
    } catch { return 0.006; }
  }

  // Subject layer; a 1x1 black texture when the server found no subject.
  function uploadMatte(bmp) {
    const gl = S.gl;
    gl.bindTexture(gl.TEXTURE_2D, S.tex.matte);
    gl.pixelStorei(gl.UNPACK_FLIP_Y_WEBGL, false);
    if (bmp) {
      gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA8, gl.RGBA, gl.UNSIGNED_BYTE, bmp);
    } else {
      gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA8, 1, 1, 0, gl.RGBA, gl.UNSIGNED_BYTE,
        new Uint8Array([0, 0, 0, 255]));
    }
  }

  function uploadTextures(bitmap, depthRaw, meta) {
    const gl = S.gl;
    const maxTex = gl.getParameter(gl.MAX_TEXTURE_SIZE);
    const k = Math.min(1, maxTex / Math.max(meta.width, meta.height));
    const targetW = Math.max(1, Math.round(meta.width * k));
    const targetH = Math.max(1, Math.round(meta.height * k));

    let bmp = bitmap;
    if (bitmap.width !== targetW || bitmap.height !== targetH) {
      const c = document.createElement("canvas");
      c.width = targetW;
      c.height = targetH;
      c.getContext("2d").drawImage(bitmap, 0, 0, targetW, targetH);
      bmp = c;
    }
    gl.pixelStorei(gl.UNPACK_FLIP_Y_WEBGL, false);
    gl.pixelStorei(gl.UNPACK_ALIGNMENT, 1);
    gl.bindTexture(gl.TEXTURE_2D, S.tex.photo);
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA8, gl.RGBA, gl.UNSIGNED_BYTE, bmp);
    gl.generateMipmap(gl.TEXTURE_2D);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR_MIPMAP_LINEAR);
    glError(gl, "photo upload");

    gl.bindTexture(gl.TEXTURE_2D, S.tex.depth);
    if (meta.depth_w) {
      // On-device depth comes at its own (smaller) size; the shader samples
      // it by uv with bilinear filtering.
      gl.texImage2D(gl.TEXTURE_2D, 0, gl.R16F, meta.depth_w, meta.depth_h, 0, gl.RED,
        gl.HALF_FLOAT, new Uint16Array(depthRaw));
    } else {
      const half = resizeDepthHalf(depthRaw, meta.width, meta.height, targetW, targetH);
      gl.texImage2D(gl.TEXTURE_2D, 0, gl.R16F, targetW, targetH, 0, gl.RED, gl.HALF_FLOAT, half);
    }
    glError(gl, "depth upload");

    S.texSize = [targetW, targetH];
    buildLinearTexture(targetW, targetH);
  }

  /* --------------------------------------------------------------- rendering */

  function releaseTargets() {
    if (!S.targets) return;
    const gl = S.gl;
    for (const key of ["nearColour", "farColour", "nearInfo", "farInfo", "nearBlur", "farBlur"]) {
      if (S.targets[key]) gl.deleteTexture(S.targets[key]);
    }
    S.targets = null;
  }

  function makeTargetTexture(internal, w, h, levels, mipmapped) {
    const gl = S.gl;
    const t = gl.createTexture();
    gl.bindTexture(gl.TEXTURE_2D, t);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER,
      mipmapped ? gl.LINEAR_MIPMAP_LINEAR : gl.LINEAR);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
    gl.texStorage2D(gl.TEXTURE_2D, levels, internal, w, h);
    return t;
  }

  function attachTarget(texture) {
    const gl = S.gl;
    gl.bindFramebuffer(gl.FRAMEBUFFER, S.fbo);
    gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, texture, 0);
    if (gl.checkFramebufferStatus(gl.FRAMEBUFFER) !== gl.FRAMEBUFFER_COMPLETE) {
      throw new Error("WebGL framebuffer is incomplete for the bokeh layer");
    }
  }

  function ensureTargets(outputW, outputH, forExport = false) {
    // Preview stays light; an export may use the full output resolution so
    // barely-OOF areas do not drop to a 6 MP blur buffer and show a step.
    const maxPixels = forExport ? MAX_WORK_PIXELS * 4 : MAX_WORK_PIXELS;
    const areaScale = Math.sqrt(maxPixels / (outputW * outputH));
    const sideScale = MAX_WORK_SIDE / Math.max(outputW, outputH);
    const scale = Math.min(1, areaScale, sideScale);
    const w = Math.max(1, Math.round(outputW * scale));
    const h = Math.max(1, Math.round(outputH * scale));
    if (S.targets && S.targets.w === w && S.targets.h === h) return S.targets;

    releaseTargets();
    const gl = S.gl;
    const levels = 1 + Math.floor(Math.log2(Math.max(w, h)));
    const colourFormat = S.colorFloat ? gl.RGBA16F : gl.RGBA8;
    const infoFormat = S.colorFloat ? gl.R16F : gl.R8;
    const targets = {
      w, h, levels,
      maxLod: levels - 1,
      infoScale: S.colorFloat ? 1 : Math.max(1, Math.min(w, h) * 0.20),
      nearColour: makeTargetTexture(colourFormat, w, h, levels, true),
      farColour: makeTargetTexture(colourFormat, w, h, levels, true),
      nearInfo: makeTargetTexture(infoFormat, w, h, levels, true),
      farInfo: makeTargetTexture(infoFormat, w, h, levels, true),
      nearBlur: makeTargetTexture(colourFormat, w, h, 1, false),
      farBlur: makeTargetTexture(colourFormat, w, h, 1, false),
    };
    S.targets = targets;
    for (const key of ["nearColour", "farColour", "nearInfo", "farInfo", "nearBlur", "farBlur"]) {
      attachTarget(targets[key]);
    }
    gl.bindFramebuffer(gl.FRAMEBUFFER, null);
    glError(gl, "bokeh target allocation");
    return targets;
  }

  function setLayerUniforms(loc, w, h, linear) {
    const gl = S.gl, m = S.meta;
    const fmm = effFocal();
    gl.uniform1f(loc.u_fpxNative, m.f_px);   // native projection, fixed
    gl.uniform1f(loc.u_fmm, fmm);            // simulated (or native) focal, mm
    gl.uniform1f(loc.u_fstop, FSTOPS[S.fstopIdx]);
    gl.uniform1f(loc.u_focus, S.focus);
    gl.uniform1f(loc.u_scale, w / m.width);
    gl.uniform1f(loc.u_blur, S.blur);
    gl.uniform1f(loc.u_maxblur, Math.min(w, h) * 0.10);
    gl.uniform1i(loc.u_linear, linear ? 1 : 0);
  }

  function prepareLayers(linear) {
    const gl = S.gl, t = S.targets;
    const source = linear ? S.tex.linear : S.tex.photo;
    gl.useProgram(S.progLayer);
    useQuad(S.progLayer);
    gl.activeTexture(gl.TEXTURE0);
    gl.bindTexture(gl.TEXTURE_2D, source);
    gl.uniform1i(S.locLayer.u_photo, 0);
    gl.activeTexture(gl.TEXTURE1);
    gl.bindTexture(gl.TEXTURE_2D, S.tex.depth);
    gl.uniform1i(S.locLayer.u_depth, 1);
    setLayerUniforms(S.locLayer, t.w, t.h, linear);
    gl.uniform1f(S.locLayer.u_highlight, S.highlight);
    gl.uniform1f(S.locLayer.u_infoScale, t.infoScale);

    for (let layer = 0; layer < 2; layer++) {
      const colour = layer === 0 ? t.nearColour : t.farColour;
      const info = layer === 0 ? t.nearInfo : t.farInfo;
      gl.uniform1i(S.locLayer.u_layer, layer);
      gl.viewport(0, 0, t.w, t.h);

      attachTarget(colour);
      gl.uniform1i(S.locLayer.u_info, 0);
      gl.drawArrays(gl.TRIANGLES, 0, 3);

      attachTarget(info);
      gl.uniform1i(S.locLayer.u_info, 1);
      gl.drawArrays(gl.TRIANGLES, 0, 3);
    }

    gl.bindFramebuffer(gl.FRAMEBUFFER, null);
    for (const texture of [t.nearColour, t.farColour, t.nearInfo, t.farInfo]) {
      gl.bindTexture(gl.TEXTURE_2D, texture);
      gl.generateMipmap(gl.TEXTURE_2D);
    }
    glError(gl, "layer pyramid");
  }

  function blurLayers(taps, linear) {
    const gl = S.gl, t = S.targets;
    gl.useProgram(S.progBlur);
    useQuad(S.progBlur);
    gl.uniform2f(S.locBlur.u_res, t.w, t.h);
    gl.uniform1f(S.locBlur.u_maxLod, t.maxLod);
    gl.uniform1f(S.locBlur.u_infoScale, t.infoScale);
    gl.uniform1i(S.locBlur.u_taps, Math.max(8, Math.min(192, taps || PREVIEW_TAPS)));
    setLayerUniforms(S.locBlur, t.w, t.h, linear);

    gl.activeTexture(gl.TEXTURE2);
    gl.bindTexture(gl.TEXTURE_2D, S.tex.depth);
    gl.uniform1i(S.locBlur.u_depth, 2);
    gl.viewport(0, 0, t.w, t.h);

    for (let layer = 0; layer < 2; layer++) {
      gl.activeTexture(gl.TEXTURE0);
      gl.bindTexture(gl.TEXTURE_2D, layer === 0 ? t.nearColour : t.farColour);
      gl.uniform1i(S.locBlur.u_layerTex, 0);
      gl.activeTexture(gl.TEXTURE1);
      gl.bindTexture(gl.TEXTURE_2D, layer === 0 ? t.nearInfo : t.farInfo);
      gl.uniform1i(S.locBlur.u_infoTex, 1);
      gl.uniform1i(S.locBlur.u_layer, layer);
      attachTarget(layer === 0 ? t.nearBlur : t.farBlur);
      gl.drawArrays(gl.TRIANGLES, 0, 3);
    }
    gl.bindFramebuffer(gl.FRAMEBUFFER, null);
    if (S.busy) glError(gl, "layered bokeh", false);
  }

  const NEAR_CELL = 8; // output pixels per reach-map texel

  function nearPasses(canvas, cs, maxblur) {
    const gl = S.gl, m = S.meta;
    const w = Math.max(1, Math.ceil(canvas.width / NEAR_CELL));
    const h = Math.max(1, Math.ceil(canvas.height / NEAR_CELL));
    if (S.nearSize[0] !== w || S.nearSize[1] !== h) {
      for (const t of S.nearTex) {
        gl.bindTexture(gl.TEXTURE_2D, t);
        gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA8, w, h, 0, gl.RGBA, gl.UNSIGNED_BYTE, null);
        gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.NEAREST);
        gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
        gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
        gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
      }
      S.nearSize = [w, h];
    }
    gl.viewport(0, 0, w, h);
    // pass 1: per-cell foreground radius
    attachTarget(S.nearTex[0]);
    gl.useProgram(S.progNear);
    useQuad(S.progNear);
    const L = S.locNear;
    gl.activeTexture(gl.TEXTURE0);
    gl.bindTexture(gl.TEXTURE_2D, S.tex.depth);
    gl.uniform1i(L.u_depth, 0);
    gl.uniform2f(L.u_cropOff, 0.5 - 0.5 * cs, 0.5 - 0.5 * cs);
    gl.uniform1f(L.u_cropScale, cs);
    gl.uniform2f(L.u_res, canvas.width, canvas.height);
    gl.uniform2f(L.u_cell, NEAR_CELL, NEAR_CELL);
    gl.uniform1f(L.u_fpxNative, m.f_px);
    gl.uniform1f(L.u_fmm, effFocal());
    gl.uniform1f(L.u_fstop, FSTOPS[S.fstopIdx]);
    gl.uniform1f(L.u_focus, S.focus);
    gl.uniform1f(L.u_scale, canvas.width / (m.width * cs));
    gl.uniform1f(L.u_blur, S.blur);
    gl.uniform1f(L.u_maxblur, maxblur);
    gl.uniform1f(L.u_curv, S.ch.curv);
    gl.uniform1f(L.u_loca, S.ch.loca);
    gl.drawArrays(gl.TRIANGLES, 0, 3);
    // pass 2/3: dilate x then y
    gl.useProgram(S.progDilate);
    useQuad(S.progDilate);
    const D = S.locDilate;
    gl.uniform1i(D.u_src, 0);
    gl.uniform1f(D.u_cellPx, NEAR_CELL);
    gl.uniform1f(D.u_maxblur, maxblur);
    attachTarget(S.nearTex[1]);
    gl.bindTexture(gl.TEXTURE_2D, S.nearTex[0]);
    gl.uniform2f(D.u_dir, 1 / w, 0);
    gl.drawArrays(gl.TRIANGLES, 0, 3);
    attachTarget(S.nearTex[0]);
    gl.bindTexture(gl.TEXTURE_2D, S.nearTex[1]);
    gl.uniform2f(D.u_dir, 0, 1 / h);
    gl.drawArrays(gl.TRIANGLES, 0, 3);
    gl.bindFramebuffer(gl.FRAMEBUFFER, null);
  }

  // Fraction of the stop that survives the two barrels at image height h
  // (same geometry as psf() in the shader), on a 17-entry table. Cached per
  // aperture / vignetting strength.
  let vigCache = { key: "", table: null };
  function vigAreaTable() {
    const N = FSTOPS[S.fstopIdx], vig = S.ch.vig;
    const key = `${N}|${vig}`;
    if (vigCache.key === key) return vigCache.table;
    const B1 = 1.344, K1 = 1.204, B2 = 1.513, K2 = 1.106, VPOW = 0.6;
    const a = 0.95 / Math.max(N, 0.95);
    const t = new Float32Array(17);
    const G = 48;
    for (let k = 0; k <= 16; k++) {
      const hk = Math.pow(k / 16, VPOW) * vig;
      let inside = 0, total = 0;
      for (let j = 0; j < G; j++) for (let i = 0; i < G; i++) {
        const qx = (i + 0.5) / G * 2 - 1, qy = (j + 0.5) / G * 2 - 1;
        if (qx * qx + qy * qy > 1) continue;
        total++;
        const px = qx * a, py = qy * a;
        if (Math.hypot(px - K1 * hk, py) <= B1 && Math.hypot(px + K2 * hk, py) <= B2) inside++;
      }
      t[k] = inside / total;
    }
    vigCache = { key, table: t };
    return t;
  }

  function ensurePost(w, h) {
    const gl = S.gl;
    if (S.postSize[0] === w && S.postSize[1] === h) return;
    gl.bindTexture(gl.TEXTURE_2D, S.postTex);
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA8, w, h, 0, gl.RGBA, gl.UNSIGNED_BYTE, null);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.NEAREST);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.NEAREST);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
    S.postSize = [w, h];
  }

  function smoothPass() {
    const gl = S.gl, canvas = $("view");
    gl.bindFramebuffer(gl.FRAMEBUFFER, null);
    gl.viewport(0, 0, canvas.width, canvas.height);
    gl.useProgram(S.progSmooth);
    useQuad(S.progSmooth);
    gl.activeTexture(gl.TEXTURE0);
    gl.bindTexture(gl.TEXTURE_2D, S.postTex);
    gl.uniform1i(S.locSmooth.u_src, 0);
    gl.uniform1f(S.locSmooth.u_grain, (S.grain || 0) * (S.ch.grain ?? 1));
    gl.uniform1f(S.locSmooth.u_seed, 0.0);
    gl.drawArrays(gl.TRIANGLES, 0, 3);
  }

  function renderFinal(mode, useLinear, taps, strip = null) {
    const gl = S.gl, canvas = $("view"), m = S.meta;
    const maxblurPx = Math.min(canvas.width, canvas.height) * 0.16;
    if ((mode === 0 || mode === 3 || mode === 4) && (!strip || strip.first)) nearPasses(canvas, cropScale(), maxblurPx);
    const toPost = mode === 0;  // debug modes 3/4 draw straight to the canvas
    if (toPost) { ensurePost(canvas.width, canvas.height); attachTarget(S.postTex); }
    else gl.bindFramebuffer(gl.FRAMEBUFFER, null);
    gl.viewport(0, 0, canvas.width, canvas.height);
    gl.useProgram(S.progFinal);
    useQuad(S.progFinal);

    gl.activeTexture(gl.TEXTURE0);
    gl.bindTexture(gl.TEXTURE_2D, useLinear ? S.tex.linear : S.tex.photo);
    gl.uniform1i(S.locFinal.u_photo, 0);
    gl.activeTexture(gl.TEXTURE1);
    gl.bindTexture(gl.TEXTURE_2D, S.tex.depth);
    gl.uniform1i(S.locFinal.u_depth, 1);
    gl.activeTexture(gl.TEXTURE2);
    gl.bindTexture(gl.TEXTURE_2D, S.nearTex[0]);
    gl.uniform1i(S.locFinal.u_near, 2);
    gl.activeTexture(gl.TEXTURE3);
    gl.bindTexture(gl.TEXTURE_2D, S.tex.photo);
    gl.uniform1i(S.locFinal.u_orig, 3);
    gl.activeTexture(gl.TEXTURE4);
    gl.bindTexture(gl.TEXTURE_2D, S.tex.matte);
    gl.uniform1i(S.locFinal.u_matte, 4);
    gl.uniform1fv(S.locFinal.u_vigArea, vigAreaTable());

    const fmm = effFocal();
    gl.uniform1f(S.locFinal.u_fpxNative, m.f_px);
    gl.uniform1f(S.locFinal.u_fmm, fmm);
    gl.uniform1f(S.locFinal.u_fstop, FSTOPS[S.fstopIdx]);
    gl.uniform1f(S.locFinal.u_focus, S.focus);
    const cs = cropScale();
    const srcPerOut = (m.width * cs) / canvas.width;
    gl.uniform1f(S.locFinal.u_scale, canvas.width / (m.width * cs));
    gl.uniform1f(S.locFinal.u_blur, S.blur);
    // f/0.95 at 1 m puts the background disc at ~11 % of the short side.
    gl.uniform1f(S.locFinal.u_maxblur, maxblurPx);
    gl.uniform2f(S.locFinal.u_cropOff, 0.5 - 0.5 * cs, 0.5 - 0.5 * cs);
    gl.uniform1f(S.locFinal.u_cropScale, cs);
    gl.uniform1f(S.locFinal.u_srcPerOut, srcPerOut);
    const c = S.ch;
    gl.uniform1f(S.locFinal.u_vig, c.vig);
    gl.uniform1f(S.locFinal.u_falloff, c.falloff);
    gl.uniform1f(S.locFinal.u_curv, c.curv);
    gl.uniform1f(S.locFinal.u_astig, c.astig);
    gl.uniform1f(S.locFinal.u_saBack, c.saBack);
    gl.uniform1f(S.locFinal.u_saFront, c.saFront);
    gl.uniform1f(S.locFinal.u_loca, c.loca);
    gl.uniform1f(S.locFinal.u_glow, c.glow);
    gl.uniform1f(S.locFinal.u_sharp, c.sharp);
    gl.uniform1f(S.locFinal.u_feather, c.feather);
    gl.uniform1f(S.locFinal.u_exposure, c.exposure);
    // Halo ~0.4 % of the frame width; sharpening at ~2 output pixels.
    gl.uniform1f(S.locFinal.u_glowLod, Math.max(0, Math.log2(Math.max(1, 0.004 * m.width * cs))));
    gl.uniform1f(S.locFinal.u_sharpLod, Math.max(0.5, Math.log2(Math.max(1, srcPerOut)) + 1.0));
    gl.uniform1f(S.locFinal.u_highlight, S.highlight);
    gl.uniform1f(S.locFinal.u_dnear, S.dLo);
    gl.uniform1f(S.locFinal.u_dfar, S.dHi);
    gl.uniform1i(S.locFinal.u_mode, mode);
    gl.uniform1i(S.locFinal.u_linear, useLinear ? 1 : 0);
    gl.uniform1i(S.locFinal.u_taps, Math.max(8, Math.min(192, taps || PREVIEW_TAPS)));
    gl.uniform2f(S.locFinal.u_res, canvas.width, canvas.height);
    if (strip) {
      gl.enable(gl.SCISSOR_TEST);
      gl.scissor(0, strip.y, canvas.width, strip.h);
    }
    gl.drawArrays(gl.TRIANGLES, 0, 3);
    if (strip) gl.disable(gl.SCISSOR_TEST);
    if (toPost && !strip) smoothPass();
    if (S.busy) glError(gl, "final render", false);
  }

  // Export in horizontal strips with a pause between them: one full-frame
  // draw of the lens gather can exceed the phone GPU's watchdog, which resets
  // the GPU (blank photo) and then kills the tab.
  async function renderStrips(taps) {
    console.info("export", $("view").width, $("view").height, "taps", taps);
    const gl = S.gl, canvas = $("view");
    const effMode = S.mode;
    const useLinear = S.linearOK && effMode !== 2;
    const rows = Math.max(32, Math.floor((IS_PHONE ? 600000 : 4000000) / canvas.width));
    for (let y = 0; y < canvas.height; y += rows) {
      renderFinal(effMode, useLinear, taps, { y, h: Math.min(rows, canvas.height - y), first: y === 0 });
      gl.finish();
      $("overlayBar").style.width = `${35 + 60 * (y + rows) / canvas.height}%`;
      await sleep(IS_PHONE ? 30 : 0);
      if (gl.isContextLost()) throw new Error("GPU がリセットされました");
    }
    if (effMode === 0) smoothPass();
  }

  function render(taps, forExport = false) {
    const gl = S.gl, canvas = $("view");
    if (!S.meta || !S.progFinal) return;
    if (!canvas.width || !canvas.height || gl.isContextLost()) return;

    const effMode = S.holdOriginal ? 2 : S.mode;
    const useLinear = S.linearOK && effMode !== 2;
    renderFinal(effMode, useLinear, taps);
  }

  // Light while the user is moving a control, full quality once they stop.
  const REFINE_TAPS = IS_PHONE ? 96 : 192;
  let refineTimer = 0;
  function requestRender() {
    clearTimeout(refineTimer);
    if (S.dirty) return;
    S.dirty = true;
    requestAnimationFrame(() => {
      S.dirty = false;
      render(PREVIEW_TAPS);
      refineTimer = setTimeout(() => { if (!S.busy) render(REFINE_TAPS); }, 350);
    });
  }

  function layout() {
    if (!S.meta) return;
    const stage = $("stage").getBoundingClientRect();
    const pad = 26;
    const availW = Math.max(80, stage.width - pad * 2);
    const availH = Math.max(80, stage.height - pad * 2);
    const ar = S.meta.width / S.meta.height;
    let w = availW, h = w / ar;
    if (h > availH) { h = availH; w = h * ar; }
    const canvas = $("view");
    canvas.style.width = `${Math.round(w)}px`;
    canvas.style.height = `${Math.round(h)}px`;
    // Capped at 2x: every pixel runs the full lens gather (phones use fewer
    // taps while previewing, see PREVIEW_TAPS).
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    canvas.width = Math.max(1, Math.round(w * dpr));
    canvas.height = Math.max(1, Math.round(h * dpr));

    // Keep the HUD glued to the photo, not to the empty stage around it.
    const sr = $("stage").getBoundingClientRect();
    const cr = canvas.getBoundingClientRect();
    const st = $("stage").style;
    st.setProperty("--hud-left", `${Math.round(cr.left - sr.left)}px`);
    st.setProperty("--hud-right", `${Math.round(sr.right - cr.right)}px`);
    st.setProperty("--hud-top", `${Math.round(cr.top - sr.top)}px`);
    st.setProperty("--hud-bottom", `${Math.round(sr.bottom - cr.bottom)}px`);

    requestRender();
  }

  /* ------------------------------------------------------------------- ui glue */

  function fmtDist(m) {
    if (!isFinite(m)) return "∞";
    if (m < 1) return `${(m * 100).toFixed(0)} cm`;
    if (m < 10) return `${m.toFixed(2)} m`;
    if (m < 100) return `${m.toFixed(1)} m`;
    return `${Math.round(m)} m`;
  }

  const logPos = (d) =>
    (Math.log(Math.max(d, S.dLo)) - Math.log(S.dLo)) / (Math.log(S.dHi) - Math.log(S.dLo));

  // The model's own focal length is the honest default; a longer "simulated lens"
  // is how you get a portrait look out of a wide-angle frame.
  const effFocal = () =>
    S.meta ? (S.lensMM > 0 ? S.lensMM : clamp(S.meta.focal35, 12, 200)) : 50;

  // Simulating a 50 mm on a wider phone frame means cropping to the 50 mm
  // field of view (an iPhone 12 Pro 2x / 52 mm frame needs no crop).
  const cropScale = () => {
    if (!S.meta || !S.crop || !(S.lensMM > 0)) return 1;
    return clamp(S.meta.focal35 / S.lensMM, 0.2, 1);
  };

  const fromSlider = (v) => S.dLo * Math.pow(S.dHi / S.dLo, v / 1000);
  const toSlider = (d) => Math.round(1000 * Math.log(Math.max(d, S.dLo) / S.dLo) / Math.log(S.dHi / S.dLo));

  function dofLimits() {
    const f = effFocal();
    const N = FSTOPS[S.fstopIdx];
    const s = S.focus * 1000;
    const H = (f * f) / (N * COC_LIMIT) + f;
    const near = (s * (H - f)) / (H + s - 2 * f);
    const far = H > s ? (s * (H - f)) / (H - s) : Infinity;
    return { near: near / 1000, far: far / 1000, hyper: H / 1000 };
  }

  function updateFocusUI() {
    $("focusOut").textContent = fmtDist(S.focus);
    const p = Math.max(0, Math.min(1, logPos(S.focus)));
    $("dofMarker").style.left = `${p * 100}%`;

    const { near, far, hyper } = dofLimits();
    const a = Math.max(0, Math.min(1, logPos(near)));
    const b = Math.max(0, Math.min(1, isFinite(far) ? logPos(far) : 1));
    const band = $("dofBand");
    band.style.left = `${a * 100}%`;
    band.style.width = `${Math.max(0.6, (b - a) * 100)}%`;

    $("dofNear").textContent = fmtDist(near);
    $("dofFar").textContent = isFinite(far) ? fmtDist(far) : "∞";
    $("dofMid").textContent = `hyperfocal ${fmtDist(hyper)}`;
    $("dofInfo").textContent = far >= S.dHi
      ? "Depth of field covers the whole frame — nothing left to blur."
      : `In focus ${fmtDist(near)} → ${fmtDist(far)} · f/${FSTOPS[S.fstopIdx].toFixed(1)} at ${effFocal().toFixed(0)} mm eq.`;
    if ($("lensOut")) $("lensOut").textContent = `${effFocal().toFixed(0)} mm`;
  }

  function updateLensUI() {
    $("fstopOut").textContent = `f/${FSTOPS[S.fstopIdx].toFixed(1)}`;
    document.querySelectorAll("#stops button").forEach((b) => {
      b.classList.toggle("active", Math.abs(parseFloat(b.dataset.stop) - FSTOPS[S.fstopIdx]) < 0.01);
    });
    $("blurOut").textContent = `${S.blur.toFixed(2)}×`;
    $("highlightOut").textContent = S.highlight.toFixed(2);
  }

  function setMode(mode) {
    S.mode = mode;
    document.querySelectorAll("#viewTabs .chip").forEach((c) => {
      c.classList.toggle("active", +c.dataset.mode === (S.holdOriginal ? 2 : mode));
    });
    requestRender();
  }

  /* ------------------------------------------------------------------ loading */

  function overlay(show, title, sub, bar) {
    const el = $("overlay");
    el.hidden = !show;
    if (title) $("overlayTitle").textContent = title;
    if (sub) $("overlaySub").textContent = sub;
    if (bar !== undefined) $("overlayBar").style.width = `${bar}%`;
  }

  function sleep(ms) { return new Promise((r) => setTimeout(r, ms)); }

  // Errors stay on screen (with the stage that failed) until tapped, so they
  // can be read and screenshotted on a phone.
  function showError(err) {
    const stage = $("overlaySub").textContent;
    overlay(true, "処理できませんでした（タップで閉じる）",
      `${String((err && err.message) || err)}\n— 段階: ${stage}\n— ${navigator.userAgent}`, 100);
    $("overlaySub").style.whiteSpace = "pre-wrap";
    $("overlaySub").style.wordBreak = "break-all";
    const close = () => { overlay(false); $("overlay").removeEventListener("click", close); };
    setTimeout(() => $("overlay").addEventListener("click", close), 300);
  }
  window.addEventListener("error", (e) => { if (S.busy || !S.meta) showError(e.error || e.message); });
  window.addEventListener("unhandledrejection", (e) => { if (S.busy) showError(e.reason); });

  async function openFile(file) {
    if (S.busy) return;
    S.busy = true;
    overlay(true, "Estimating depth", "Depth Pro 2 · H+ · metric depth at the photo's scale", 12);

    let bar = 12;
    const tick = setInterval(() => {
      bar = Math.min(92, bar + (92 - bar) * 0.12);
      $("overlayBar").style.width = `${bar}%`;
    }, 220);

    try {
      let meta, bmp, depthBuf, matteBmp;
      if (!(await hasServer())) {
        // Static hosting (e.g. a free Hugging Face Static Space): analyse
        // the photo on this device.
        $("overlayTitle").textContent = "解析中";
        let mod = window.LocalPipeline;
        for (let i = 0; !mod && i < 100; i++) { await sleep(100); mod = window.LocalPipeline; }
        if (!mod) { await import("./local.js"); mod = window.LocalPipeline; }
        console.info("analyze start", file.name, file.type, file.size);
        const r = await mod.analyze(file, (label, p) => {
          if ($("overlaySub").textContent !== label) console.info("stage", label);
          $("overlaySub").textContent = label;
          if (p !== undefined) { bar = Math.max(bar, 12 + 80 * p); $("overlayBar").style.width = `${bar}%`; }
        });
        meta = r.meta; bmp = r.photo; depthBuf = r.depth; matteBmp = r.matte;
        console.info("analyze done", meta.width, meta.height, meta.model, `${meta.total_seconds.toFixed(1)}s`);
      } else {
      // Warm the model first: the first run may still be downloading 3.5 GB.
      await warmup();
      $("overlaySub").textContent = "Running H+ on the GPU";

      const fd = new FormData();
      fd.append("file", file, file.name || "photo.jpg");
      // Optional externally supplied metric depth (.npy, metres) — phone
      // depth or test scenes. Set by tooling via window.__pendingDepth.
      if (window.__pendingDepth) {
        fd.append("depth", window.__pendingDepth.blob, "depth.npy");
        if (window.__pendingDepth.focal35) fd.append("focal35", String(window.__pendingDepth.focal35));
        window.__pendingDepth = null;
      }
      const res = await fetch("/api/analyze", { method: "POST", body: fd });
      meta = await res.json();
      if (!res.ok || meta.error) throw new Error(meta.error || `HTTP ${res.status}`);

      $("overlayTitle").textContent = "Loading depth";
      $("overlaySub").textContent = `${meta.width} × ${meta.height} px`;
      [bmp, depthBuf, matteBmp] = await Promise.all([
        fetch(meta.image_url).then((r) => r.blob()).then((b) => createImageBitmap(b)),
        fetch(meta.depth_url).then((r) => r.arrayBuffer()),
        meta.matte_url
          ? fetch(meta.matte_url).then((r) => r.blob()).then((b) => createImageBitmap(b))
          : Promise.resolve(null),
      ]);
      }
      S.meta = meta;
      uploadMatte(matteBmp);
      if (S.bitmap && S.bitmap.close) S.bitmap.close();
      uploadTextures(bmp, depthBuf, meta);
      // Keep the sources: if the GPU is reset (phones do this under memory
      // pressure) everything is re-uploaded from here.
      if (S.src) { for (const b of [S.src.bmp, S.src.matte]) if (b && b.close) b.close(); }
      S.src = { bmp, depth: depthBuf, matte: matteBmp, meta };
      S.grain = measureGrain(bmp);
      console.info("grain sigma", S.grain.toFixed(4));
      S.bitmap = null;
      prepareDepthLow(new Uint16Array(depthBuf), meta);

      S.dLo = Math.max(0.15, meta.depth_pcts.p5 * 0.55);
      S.dHi = Math.min(400, Math.max(meta.depth_pcts.p99_5 * 1.6, S.dLo * 8));
      S.focus = clamp(autoFocusValue(), S.dLo * 1.05, S.dHi * 0.95);
      $("focus").value = toSlider(S.focus);
      $("fstop").value = S.fstopIdx;

      const p = meta.depth_pcts;
      $("kvRange").textContent = `${fmtDist(p.p0_5)} – ${fmtDist(p.p99_5)}`;
      $("kvMedian").textContent = fmtDist(p.p50);
      $("kvInfer").textContent = `${meta.inference.width} × ${meta.inference.height}`;
      $("kvTime").textContent = `${meta.inference.seconds.toFixed(2)} s`;
      $("depthFocal").textContent = `Native ${meta.focal35.toFixed(0)} mm`;
      $("hudFile").textContent = `${meta.filename} · ${meta.width} × ${meta.height}`;
      $("hudStats").textContent =
        `H+ ${meta.inference.width}px · ${meta.inference.seconds.toFixed(2)}s · ` +
        `peak ${meta.inference.peak_vram_gb.toFixed(1)} GB · focus ${meta.f_px_source}`;

      $("empty").classList.add("hidden");
      $("view").classList.remove("hidden");
      $("panel").classList.remove("empty-state");
      $("exportBtn").disabled = false;
      $("saveDepth").disabled = false;

      updateFocusUI();
      updateLensUI();
      layout();
      overlay(false);
    } catch (err) {
      console.error(err);
      showError(err);
    } finally {
      clearInterval(tick);
      S.busy = false;
    }
  }

  function clamp(v, a, b) { return Math.min(b, Math.max(a, v)); }

  function prepareDepthLow(u16, meta) {
    const DW = meta.depth_w || meta.width, DH = meta.depth_h || meta.height;
    const lowW = Math.min(640, DW);
    const lowH = Math.max(1, Math.round((DH / DW) * lowW));
    const out = new Float32Array(lowW * lowH);
    for (let y = 0; y < lowH; y++) {
      const sy = Math.min(DH - 1, Math.floor((y + 0.5) * DH / lowH));
      for (let x = 0; x < lowW; x++) {
        const sx = Math.min(DW - 1, Math.floor((x + 0.5) * DW / lowW));
        const dv = halfToFloat(u16[sy * DW + sx]);
        out[y * lowW + x] = dv > 1e-6 ? 1.0 / dv : 1e6;  // sky -> huge, filtered out
      }
    }
    S.depthLow = out;
    S.lowW = lowW;
    S.lowH = lowH;
  }

  function halfToFloat(h) {
    const s = (h & 0x8000) >> 15;
    const e = (h & 0x7c00) >> 10;
    const f = h & 0x03ff;
    if (e === 0) return (s ? -1 : 1) * Math.pow(2, -14) * (f / 1024);
    if (e === 0x1f) return f ? NaN : (s ? -Infinity : Infinity);
    return (s ? -1 : 1) * Math.pow(2, e - 15) * (1 + f / 1024);
  }

  function depthAt(u, v) {
    if (!S.depthLow) return null;
    const x = clamp(Math.floor(u * S.lowW), 0, S.lowW - 1);
    const y = clamp(Math.floor(v * S.lowH), 0, S.lowH - 1);
    return S.depthLow[y * S.lowW + x];
  }

  // Where to focus by default: where the phone focused (EXIF SubjectArea),
  // else the largest face (both found by the server), else the frame centre.
  function autoFocusValue() {
    const s = S.meta && S.meta.focus_suggest;
    if (s && isFinite(s.z) && s.z > 0) return s.z;
    const d = dofValuesRegion(0.3, 0.7, 0.3, 0.7);
    if (!d.length) return 3;
    d.sort((a, b) => a - b);
    return d[Math.floor(d.length * 0.45)];
  }

  function dofValuesRegion(u0, u1, v0, v1) {
    const out = [];
    if (!S.depthLow) return out;
    const x0 = Math.floor(u0 * S.lowW), x1 = Math.ceil(u1 * S.lowW);
    const y0 = Math.floor(v0 * S.lowH), y1 = Math.ceil(v1 * S.lowH);
    for (let y = y0; y < y1; y += 2) {
      for (let x = x0; x < x1; x += 2) {
        const z = S.depthLow[y * S.lowW + x];
        if (isFinite(z) && z > 0.05 && z < 500) out.push(z);
      }
    }
    return out;
  }

  /* ------------------------------------------------------------------- export */

  function download(blob, name) {
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = name;
    document.body.appendChild(a);
    a.click();
    a.remove();
    setTimeout(() => URL.revokeObjectURL(url), 8000);
  }

  function baseName() {
    const n = (S.meta && S.meta.filename) || "photo";
    return n.replace(/\.[^.]+$/, "").replace(/[^\w\-. ]+/g, "_") || "photo";
  }

  async function exportRender({ mode, mime, ext, taps, tag = "dof" }) {
    const canvas = $("view");
    const meta = S.meta;
    const cs = cropScale();
    const maxSide = IS_PHONE ? Math.min(S.maxExport, 4096) : S.maxExport;
    const k = Math.min(1, maxSide / Math.max(meta.width * cs, meta.height * cs));
    const w = Math.round(meta.width * cs * k);
    const h = Math.round(meta.height * cs * k);

    overlay(true, "書き出し中", `${w} × ${h} px`, 35);
    await sleep(60);

    const prevW = canvas.width, prevH = canvas.height;
    const prevMode = S.mode;
    canvas.width = w;
    canvas.height = h;
    S.mode = mode;
    await renderStrips(IS_PHONE ? Math.min(taps, EXPORT_TAPS_PHONE) : taps);

    const blob = await new Promise((res) => canvas.toBlob(res, mime, S.quality / 100));

    S.mode = prevMode;
    canvas.width = prevW;
    canvas.height = prevH;
    layout();
    overlay(false);

    if (!blob) throw new Error("The browser could not encode the image.");
    const name = `${baseName()}_${tag}.${ext}`;
    // On a phone, the share sheet is how a picture gets into Photos.
    const file = new File([blob], name, { type: blob.type });
    if (IS_PHONE && navigator.canShare && navigator.canShare({ files: [file] })) {
      try { await navigator.share({ files: [file] }); return; } catch (e) { if (e.name === "AbortError") return; }
    }
    download(blob, name);
  }

  async function exportPhoto() {
    if (!S.meta || S.busy) return;
    S.busy = true;
    $("exportBtn").disabled = true;
    try {
      await exportRender({
        mode: window.__debugMode || 0,
        mime: S.format === "png" ? "image/png" : "image/jpeg",
        ext: `${S.format === "png" ? "png" : "jpg"}`,
        taps: EXPORT_TAPS,
      });
    } catch (e) {
      console.error(e);
      overlay(true, "Export failed", String(e.message || e), 100);
      setTimeout(() => overlay(false), 4000);
    } finally {
      S.busy = false;
      $("exportBtn").disabled = false;
    }
  }

  async function exportDepth() {
    if (!S.meta || S.busy) return;
    S.busy = true;
    try {
      await exportRender({ mode: 1, mime: "image/png", ext: "png", taps: 1, tag: "depth" });
    } catch (e) {
      console.error(e);
    } finally {
      S.busy = false;
    }
  }

  /* ------------------------------------------------------------------- events */

  function wire() {
    $("openBtn").onclick = () => $("fileInput").click();
    $("pickBtn").onclick = () => $("fileInput").click();
    $("fileInput").onchange = (e) => {
      const f = e.target.files && e.target.files[0];
      if (f) openFile(f);
      e.target.value = "";
    };

    if ($("sampleBtn")) $("sampleBtn").onclick = async () => {
      const r = await fetch("/sample.jpg");
      const b = await r.blob();
      openFile(new File([b], "sample.jpg", { type: b.type || "image/jpeg" }));
    };

    const stage = $("stage");
    ["dragenter", "dragover"].forEach((ev) =>
      stage.addEventListener(ev, (e) => { e.preventDefault(); stage.classList.add("dragging"); }));
    ["dragleave", "drop"].forEach((ev) =>
      stage.addEventListener(ev, (e) => { e.preventDefault(); stage.classList.remove("dragging"); }));
    stage.addEventListener("drop", (e) => {
      const f = e.dataTransfer.files && e.dataTransfer.files[0];
      if (f) openFile(f);
    });

    window.addEventListener("paste", (e) => {
      const items = e.clipboardData && e.clipboardData.files;
      if (items && items[0]) openFile(items[0]);
    });

    $("focus").addEventListener("input", (e) => {
      S.focus = fromSlider(+e.target.value);
      updateFocusUI();
      requestRender();
    });

    $("fstop").addEventListener("input", (e) => {
      S.fstopIdx = +e.target.value;
      updateLensUI();
      updateFocusUI();
      requestRender();
    });

    document.querySelectorAll("#stops button").forEach((b) => {
      b.onclick = () => {
        const v = parseFloat(b.dataset.stop);
        let best = 0;
        FSTOPS.forEach((f, i) => { if (Math.abs(f - v) < Math.abs(FSTOPS[best] - v)) best = i; });
        S.fstopIdx = best;
        $("fstop").value = best;
        updateLensUI();
        updateFocusUI();
        requestRender();
      };
    });

    document.querySelectorAll("#lens button").forEach((b) => {
      b.onclick = () => {
        S.lensMM = parseFloat(b.dataset.mm) || 0;
        document.querySelectorAll("#lens button").forEach((x) => x.classList.toggle("active", x === b));
        updateFocusUI();
        requestRender();
      };
    });

    $("presetNocti").onclick = () => applyPreset("noctilux");
    $("presetNeutral").onclick = () => applyPreset("neutral");
    {
      const phone = /iPhone|iPad|Android/.test(navigator.userAgent);
      const pref = localStorage.getItem("rens_objects");
      $("objToggle").checked = pref !== null ? pref === "1" : !phone;
      $("objToggle").addEventListener("change", (e) => {
        localStorage.setItem("rens_objects", e.target.checked ? "1" : "0");
      });
    }
    $("cropToggle").addEventListener("change", (e) => {
      S.crop = e.target.checked;
      updateFocusUI();
      requestRender();
    });

    $("blur").addEventListener("input", (e) => {
      S.blur = +e.target.value / 100;
      updateLensUI();
      requestRender();
    });

    $("highlight").addEventListener("input", (e) => {
      S.highlight = +e.target.value / 100;
      if (S.meta) rebuildLinear();
      updateLensUI();
      requestRender();
    });

    $("autoFocus").onclick = () => {
      if (!S.meta) return;
      S.focus = clamp(autoFocusValue(), S.dLo, S.dHi);
      $("focus").value = toSlider(S.focus);
      updateFocusUI();
      requestRender();
    };

    $("centerFocus").onclick = () => {
      if (!S.meta) return;
      S.focus = clamp(depthAt(0.5, 0.5) || S.focus, S.dLo, S.dHi);
      $("focus").value = toSlider(S.focus);
      updateFocusUI();
      requestRender();
    };

    document.querySelectorAll("#viewTabs .chip").forEach((c) => {
      c.onclick = () => setMode(+c.dataset.mode);
    });

    document.querySelectorAll("#formatSeg button").forEach((b) => {
      b.onclick = () => {
        S.format = b.dataset.format;
        document.querySelectorAll("#formatSeg button").forEach((x) => x.classList.toggle("active", x === b));
        $("quality").disabled = S.format === "png"; // Q is meaningless for PNG
      };
    });

    $("quality").addEventListener("input", (e) => {
      S.quality = +e.target.value;
      $("qualityOut").textContent = String(S.quality);
    });

    $("exportBtn").onclick = exportPhoto;
    $("copyLog").onclick = async () => {
      const gl = S.gl;
      const dbg = gl && gl.getExtension("WEBGL_debug_renderer_info");
      if (window.RLog) RLog.log("gpu", dbg ? gl.getParameter(dbg.UNMASKED_RENDERER_WEBGL) : "?",
        "canvas", $("view").width, $("view").height, "meta", S.meta && { w: S.meta.width, h: S.meta.height, model: S.meta.model });
      const text = window.RLog ? RLog.text() : "(no log)";
      try { await navigator.clipboard.writeText(text); $("copyLog").textContent = "コピーしました"; }
      catch {
        // Clipboard blocked (e.g. inside an iframe): show it for manual copy.
        const ta = document.createElement("textarea");
        ta.value = text; ta.style.cssText = "position:fixed;inset:10%;z-index:99;font-size:11px";
        document.body.appendChild(ta); ta.select();
        ta.addEventListener("blur", () => ta.remove());
      }
      setTimeout(() => { $("copyLog").textContent = "ログをコピー"; }, 2000);
    };
    $("clearLog").onclick = () => { if (window.RLog) RLog.clear(); };
    $("saveDepth").onclick = exportDepth;

    $("view").addEventListener("click", (e) => {
      if (!S.meta || S.mode === 2) return; // focus picking works in Result and Depth Map
      const rect = $("view").getBoundingClientRect();
      const cs = cropScale();
      const u = 0.5 + ((e.clientX - rect.left) / rect.width - 0.5) * cs;
      const v = 0.5 + ((e.clientY - rect.top) / rect.height - 0.5) * cs;
      const z = depthAt(u, v);
      if (!z || !isFinite(z)) return;
      S.focus = clamp(z, S.dLo, S.dHi);
      $("focus").value = toSlider(S.focus);
      updateFocusUI();
      requestRender();

      const ring = $("focusRing");
      const pt = stagePoint(e.clientX, e.clientY);
      ring.style.left = `${pt.x}px`;
      ring.style.top = `${pt.y}px`;
      ring.hidden = true;
      void ring.offsetWidth;
      ring.hidden = false;
      clearTimeout(ring._t);
      ring._t = setTimeout(() => { ring.hidden = true; }, 600);
    });

    window.addEventListener("keydown", (e) => {
      const tag = (e.target.tagName || "").toLowerCase();
      if (tag === "input" || tag === "textarea") return;
      if (e.code === "Space" && !e.repeat) {
        e.preventDefault();
        S.holdOriginal = true;
        requestRender();
      } else if (e.key === "d" || e.key === "D") {
        setMode(S.mode === 1 ? 0 : 1);
      } else if (e.key === "e" || e.key === "E") {
        exportPhoto();
      }
    });
    window.addEventListener("keyup", (e) => {
      if (e.code === "Space") { S.holdOriginal = false; requestRender(); }
    });
    // Alt-tabbing while Space is held never delivers keyup: release on blur.
    window.addEventListener("blur", () => {
      if (S.holdOriginal) { S.holdOriginal = false; requestRender(); }
    });

    window.addEventListener("resize", layout);

    const ro = new ResizeObserver(() => layout());
    ro.observe($("stage"));
  }

  function stagePoint(clientX, clientY) {
    const rect = $("stage").getBoundingClientRect();
    return { x: clientX - rect.left, y: clientY - rect.top };
  }

  /* ------------------------------------------------------------ lens character */

  function buildCharUI() {
    const host = $("charSliders");
    host.innerHTML = "";
    for (const [key, label, min, max, step, fmt] of CHAR_UI) {
      const head = document.createElement("div");
      head.className = "group-head tight";
      head.innerHTML = `<h3>${label}</h3><output class="readout" id="ch_${key}_out"></output>`;
      const input = document.createElement("input");
      input.type = "range";
      input.id = `ch_${key}`;
      input.min = min; input.max = max; input.step = step;
      input.addEventListener("input", () => {
        S.ch[key] = +input.value;
        $(`ch_${key}_out`).textContent = fmt(S.ch[key]);
        requestRender();
      });
      host.append(head, input);
    }
    syncCharUI();
  }

  function syncCharUI() {
    for (const [key, , , , , fmt] of CHAR_UI) {
      $(`ch_${key}`).value = S.ch[key];
      $(`ch_${key}_out`).textContent = fmt(S.ch[key]);
    }
    $("cropToggle").checked = S.crop;
    document.querySelectorAll("#lens button").forEach((x) =>
      x.classList.toggle("active", (parseFloat(x.dataset.mm) || 0) === S.lensMM));
  }

  function rebuildLinear() {
    const gl = S.gl;
    gl.bindTexture(gl.TEXTURE_2D, S.tex.photo);
    buildLinearTexture(S.texSize[0], S.texSize[1]);
  }

  function applyPreset(name) {
    if (name === "noctilux") {
      S.ch = Object.assign({}, NOCTILUX);
      S.lensMM = 50;
      S.crop = false;
      S.fstopIdx = 0; // f/0.95
      S.highlight = 0.5;
      if (S.meta) rebuildLinear();
    } else {
      S.ch = Object.assign({}, NEUTRAL);
    }
    $("fstop").value = S.fstopIdx;
    $("highlight").value = Math.round(S.highlight * 100);
    syncCharUI();
    updateLensUI();
    updateFocusUI();
    requestRender();
  }

  /* ----------------------------------------------------------------- warmup/status */

  let warmupPromise = null;
  function warmup() {
    if (warmupPromise) return warmupPromise;
    warmupPromise = (async () => {
      try {
        await fetch("/api/warmup", { method: "POST" });
        for (;;) {
          const s = await fetch("/api/status").then((r) => r.json());
          const badge = $("gpuBadge");
          if (s.status === "ready") {
            badge.textContent = `${s.device === "cuda" ? "GPU" : "CPU"} · ready`;
            badge.className = "badge ok";
            return true;
          }
          if (s.status === "error") {
            badge.textContent = "model error";
            badge.className = "badge warn";
            throw new Error(s.message || "model failed to load");
          }
          badge.textContent = s.status === "loading" ? "loading H+ …" : "warming up …";
          badge.className = "badge ghost";
          if (!$("overlay").hidden) {
            $("overlaySub").textContent =
              s.status === "loading" ? "First run downloads 3.5 GB of H+ weights …" : s.message || "starting";
          }
          await sleep(1200);
        }
      } catch (e) {
        console.error(e);
        warmupPromise = null; // allow a retry on the next openFile
        throw e;
      }
    })();
    return warmupPromise;
  }

  // Is there an analysis server behind this page? (No on static hosting.)
  let serverPromise = null;
  function hasServer() {
    if (window.FORCE_LOCAL) return Promise.resolve(false);
    if (!serverPromise) {
      serverPromise = fetch("/api/status", { cache: "no-store" })
        .then((r) => r.ok && (r.headers.get("content-type") || "").includes("json"))
        .catch(() => false);
    }
    return serverPromise;
  }

  async function statusProbe() {
    if (!(await hasServer())) {
      $("modelBadge").textContent = "端末内で処理";
      $("gpuBadge").textContent = navigator.gpu ? "WebGPU" : "WASM";
      $("gpuBadge").className = "badge ok";
      return;
    }
    try {
      const s = await fetch("/api/status").then((r) => r.json());
      if (s.model && $("modelBadge")) $("modelBadge").textContent = s.model;
      const badge = $("gpuBadge");
      if (s.status === "ready") {
        badge.textContent = `${s.device === "cuda" ? "GPU" : "CPU"} · ready`;
        badge.className = "badge ok";
      } else if (s.status === "error") {
        badge.textContent = "model error";
        badge.className = "badge warn";
      } else {
        badge.textContent = "model idle";
        badge.className = "badge ghost";
      }
    } catch {
      $("gpuBadge").textContent = "server offline";
      $("gpuBadge").className = "badge warn";
    }
  }

  /* --------------------------------------------------------------------- boot */

  initGL();
  watchContext();
  // Installed-app support (offline cache). Only on static hosting.
  if ("serviceWorker" in navigator && location.protocol === "https:") {
    hasServer().then((srv) => {
      if (!srv) navigator.serviceWorker.register("sw.js").catch((e) => console.warn("sw", e));
    });
  }
  window.__S = S; // debug handle for tools/ (headless checks)
  buildCharUI();
  wire();
  $("panel").classList.add("empty-state");
  $("view").classList.add("hidden");
  $("fstop").value = S.fstopIdx;
  S.fstopIdx = +$("fstop").value;
  updateLensUI();
  statusProbe();
})();
