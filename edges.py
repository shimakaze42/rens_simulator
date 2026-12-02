"""Edge-aware depth refinement and focus suggestion.

Depth networks put depth discontinuities a few pixels off the true
silhouette. Wherever the near layer spills outward, a strip of background
stays sharp around the subject (a bright rim); wherever it falls short, the
subject's edge is blurred into the background. The fix splits the two jobs:

* depth decides WHAT the subject is: the region at the focus point's depth
  that is connected to it (the focus point comes from EXIF or a face),
* an image matting model (ViTMatte) decides WHERE its outline is, down to hair.

A trimap is built around the subject's outline only (eroded mask = subject,
outside the dilated mask = background, the ring between = unknown).
ViTMatte resolves the ring into an alpha matte. Inside the ring the inverse
depth is rebuilt from two fields extended by push-pull: the subject's interior
depth and the clearly-outside background depth, mixed by alpha.
"""

from __future__ import annotations

import os
import threading

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

MATTE_MODEL = os.environ.get("MATTE_MODEL", "hustvl/vitmatte-small-composition-1k")
MATTE_SIDE = int(os.environ.get("MATTE_SIDE", "1536"))
_LOCK = threading.Lock()
_MATTE: dict = {}


def _maxpool(x: torch.Tensor, r: int) -> torch.Tensor:
    return F.max_pool2d(x, 2 * r + 1, stride=1, padding=r)


def _matte_model():
    with _LOCK:
        if not _MATTE:
            from transformers import VitMatteForImageMatting, VitMatteImageProcessor

            _MATTE["proc"] = VitMatteImageProcessor.from_pretrained(MATTE_MODEL)
            _MATTE["model"] = VitMatteForImageMatting.from_pretrained(MATTE_MODEL).eval()
        return _MATTE["proc"], _MATTE["model"]


def _pushpull_fill(val: torch.Tensor, known: torch.Tensor, levels: int = 12) -> torch.Tensor:
    """Fill unknown pixels from known ones by a weighted image pyramid."""
    v = val * known
    w = known.clone()
    stack = []
    for _ in range(levels):
        stack.append((v, w))
        if min(v.shape[-2:]) < 4:
            break
        v = F.avg_pool2d(v, 2, ceil_mode=True)
        w = F.avg_pool2d(w, 2, ceil_mode=True)
    filled = v / w.clamp_min(1e-6)
    for v_l, w_l in reversed(stack):
        up = F.interpolate(filled, size=v_l.shape[-2:], mode="bilinear", align_corners=False)
        own = v_l / w_l.clamp_min(1e-6)
        filled = torch.where(w_l > 1e-3, own * w_l.clamp(max=1) + up * (1 - w_l.clamp(max=1)), up)
    return filled


def subject_mask(inv: np.ndarray, uv: tuple[float, float], rel: float = 0.25) -> np.ndarray | None:
    """Pixels at (roughly) the subject's depth, connected to the focus point."""
    import cv2

    h, w = inv.shape
    x, y = int(uv[0] * (w - 1)), int(uv[1] * (h - 1))
    r = max(2, int(0.01 * max(h, w)))
    d0 = float(np.median(inv[max(0, y - r):y + r + 1, max(0, x - r):x + r + 1]))
    if d0 <= 0:
        return None
    m = ((inv > d0 / (1 + rel)) & (inv < d0 * (1 + rel))).astype(np.uint8)
    k = max(3, int(0.006 * max(h, w))) | 1
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((k, k), np.uint8))
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((k, k), np.uint8))
    n, lab = cv2.connectedComponents(m)
    l0 = lab[y, x]
    if l0 == 0:
        return None
    return lab == l0


def refine_depth(inv: np.ndarray, image: np.ndarray, uv: tuple[float, float] | None
                 ) -> tuple[np.ndarray, dict]:
    """Re-cut the subject's silhouette with an image matte (see module doc).

    Only the outline of the subject (the layer that will be in focus) is
    touched: that is where a few pixels of misplaced depth show as a sharp
    rim of background or a blurred edge of the subject.
    """
    import cv2

    info: dict = {"matte": None}
    if uv is None:
        info["skipped"] = "no subject point"
        return inv, info
    mask = subject_mask(inv, uv)
    if mask is None or mask.mean() < 0.002:
        info["skipped"] = "no subject region"
        return inv, info
    h, w = inv.shape
    b = max(5, int(round(0.012 * max(h, w))))
    ker = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * b + 1, 2 * b + 1))
    m8 = mask.astype(np.uint8)
    inner = cv2.erode(m8, ker).astype(bool)
    outer = cv2.dilate(m8, ker).astype(bool)
    tri = np.where(inner, 255, np.where(outer, 128, 0)).astype(np.uint8)
    info.update(band_px=b, subject_fraction=float(mask.mean()))

    proc, model = _matte_model()
    scale = min(1.0, MATTE_SIDE / max(h, w))
    sw, sh = max(32, int(round(w * scale))), max(32, int(round(h * scale)))
    img_s = Image.fromarray(image).resize((sw, sh), Image.LANCZOS)
    tri_s = Image.fromarray(tri).resize((sw, sh), Image.NEAREST)
    with torch.inference_mode():
        inputs = proc(images=img_s, trimaps=tri_s, return_tensors="pt")
        alpha = model(**inputs).alphas[0, 0, :sh, :sw]
    alpha = F.interpolate(alpha[None, None], size=(h, w), mode="bilinear",
                          align_corners=False)[0, 0].numpy()
    alpha = np.clip(alpha, 0.0, 1.0)
    alpha = np.where(inner, 1.0, np.where(outer, alpha, 0.0))

    t = torch.from_numpy(np.ascontiguousarray(inv, dtype=np.float32))[None, None]
    # Subject depth: trust only the eroded interior, extend it outward.
    subj = _pushpull_fill(t, torch.from_numpy(inner)[None, None].float())
    # Background depth: trust only what is clearly outside, extend it inward.
    bg = _pushpull_fill(t, torch.from_numpy(~outer)[None, None].float())
    wgt = np.clip((alpha - 0.3) / 0.4, 0.0, 1.0)
    wgt = wgt * wgt * (3 - 2 * wgt)
    rebuilt = wgt * subj[0, 0].numpy() + (1 - wgt) * bg[0, 0].numpy()
    out = np.where(outer & ~inner, rebuilt, inv).astype(np.float32)
    info["alpha_mean_in_band"] = float(alpha[outer & ~inner].mean())
    # The subject layer (1 inside, hair-level alpha on the outline). The
    # renderer shows the untouched photo there wherever it is in focus.
    info["matte"] = alpha.astype(np.float32)
    return out, info


# ------------------------------------------------------------------ focus hint

def exif_subject_area(path) -> tuple[float, float] | None:
    """iPhone records where it focused (EXIF SubjectArea): centre x, y in px."""
    try:
        im = Image.open(path)
        exif = im.getexif()
        sub = exif.get_ifd(0x8769)
        area = sub.get(0x9214) or exif.get(0x9214)
        if area and len(area) >= 2:
            w, h = im.size
            return float(area[0]) / w, float(area[1]) / h
    except Exception:  # noqa: BLE001 - optional metadata
        return None
    return None


def largest_face(image: np.ndarray) -> tuple[float, float] | None:
    """Centre (u, v) of the largest frontal face, or None."""
    try:
        import cv2
    except ImportError:
        return None
    h, w = image.shape[:2]
    scale = min(1.0, 1200 / max(h, w))
    small = cv2.resize(image, (int(w * scale), int(h * scale)))
    gray = cv2.cvtColor(small, cv2.COLOR_RGB2GRAY)
    det = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
    faces = det.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=6,
                                 minSize=(int(0.04 * gray.shape[0]),) * 2)
    if len(faces) == 0:
        return None
    x, y, fw, fh = max(faces, key=lambda f: f[2] * f[3])
    # Focus on the eyes, roughly 40 % down the face box.
    return (x + fw / 2) / small.shape[1], (y + 0.4 * fh) / small.shape[0]


def focus_suggestion(path, image: np.ndarray, depth_m: np.ndarray) -> dict | None:
    try:
        return _focus_suggestion(path, image, depth_m)
    except Exception as exc:  # noqa: BLE001 - a hint, never fatal
        print(f"[focus] no suggestion: {exc}")
        return None


def _focus_suggestion(path, image: np.ndarray, depth_m: np.ndarray) -> dict | None:
    for source, uv in (("exif", exif_subject_area(path)), ("face", largest_face(image))):
        if uv is None:
            continue
        u, v = uv
        h, w = depth_m.shape
        r = max(2, int(0.01 * max(h, w)))
        y, x = int(v * h), int(u * w)
        patch = depth_m[max(0, y - r):y + r + 1, max(0, x - r):x + r + 1]
        if patch.size:
            return {"u": float(u), "v": float(v), "z": float(np.median(patch)), "source": source}
    return None


def focus_point(path, image: np.ndarray) -> tuple[float, float] | None:
    """(u, v) of the subject: EXIF SubjectArea, else the largest face."""
    try:
        return exif_subject_area(path) or largest_face(image)
    except Exception:  # noqa: BLE001
        return None
