"""Synthetic night test scene: point lights spread over the frame at known
depths, a sharp subject plane, and a dim street. Writes scene.png + depth.npy."""
import sys
import numpy as np
from PIL import Image, ImageDraw, ImageFilter

out = sys.argv[1] if len(sys.argv) > 1 else "."
W, H = 1800, 1200
rng = np.random.default_rng(3)
img = Image.new("RGB", (W, H), (8, 10, 16))
d = ImageDraw.Draw(img)
depth = np.full((H, W), 25.0, np.float32)           # far street
# ground gradient (near at bottom)
for y in range(int(H * 0.62), H):
    t = (y - H * 0.62) / (H * 0.38)
    depth[y, :] = 25.0 / (1 + 12 * t)
    d.line([(0, y), (W, y)], fill=(int(14 + 20 * t), int(13 + 16 * t), int(16 + 14 * t)))
# lights: far string lights everywhere, a few mid ones
for _ in range(220):
    x, y = rng.uniform(0, W), rng.uniform(0, H * 0.62)
    c = [(255, 214, 150), (190, 220, 255), (255, 240, 210)][rng.integers(3)]
    r = rng.uniform(1.5, 3.5)
    d.ellipse([x - r, y - r, x + r, y + r], fill=c)
# subject: a sign board at 1.2 m in the centre, with text-like detail
x0, y0, x1, y1 = int(W * 0.38), int(H * 0.22), int(W * 0.62), int(H * 0.86)
d.rectangle([x0, y0, x1, y1], fill=(28, 30, 36))
for k in range(14):
    yy = y0 + 30 + k * 44
    d.rectangle([x0 + 24, yy, x0 + 24 + rng.integers(120, 340), yy + 16], fill=(200, 200, 205))
    d.rectangle([x1 - 90, yy, x1 - 30, yy + 30], fill=tuple(int(v) for v in rng.integers(60, 230, 3)))
depth[y0:y1, x0:x1] = 1.2
# near foreground leaves at 0.5 m on the left
for _ in range(14):
    cx, cy = rng.uniform(0, W * 0.18), rng.uniform(H * 0.1, H * 0.9)
    r = rng.uniform(25, 60)
    d.ellipse([cx - r, cy - r * 0.5, cx + r, cy + r * 0.5], fill=(30, 60, 28))
    yy, xx = np.ogrid[:H, :W]
    depth[((xx - cx) / r) ** 2 + ((yy - cy) / (r * 0.5)) ** 2 <= 1] = 0.5
img.save(f"{out}/night_scene.png")
np.save(f"{out}/night_depth.npy", depth)
print("ok", img.size)
