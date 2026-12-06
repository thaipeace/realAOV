"""Estimate the foreground bounding box of a fullbody concept image (background = border colour)."""
import json
import sys
from pathlib import Path

import cv2
import numpy as np

char = sys.argv[1] if len(sys.argv) > 1 else "murad"
d = Path("c:/projects/aovfilmfactory/characters") / char
img = cv2.imread(str(d / "fullbody.jpg"))
h, w = img.shape[:2]
lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB).astype(np.float32)
border = np.concatenate([lab[:8].reshape(-1, 3), lab[-8:].reshape(-1, 3),
                         lab[:, :8].reshape(-1, 3), lab[:, -8:].reshape(-1, 3)])
bg = np.median(border, axis=0)
dist = np.linalg.norm(lab - bg, axis=2)
mask = (dist > 55).astype(np.uint8) * 255
mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((15, 15), np.uint8))
n, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
# keep components that are large relative to the biggest one (swords etc. may be separate)
big = stats[1:, cv2.CC_STAT_AREA].max()
keep = np.zeros_like(mask)
for i in range(1, n):
    if stats[i, cv2.CC_STAT_AREA] > 0.03 * big:
        keep[labels == i] = 255
ys, xs = np.where(keep > 0)
x0, x1, y0, y1 = xs.min() / w, xs.max() / w, ys.min() / h, ys.max() / h
out = {"x0": float(x0), "y0": float(y0), "x1": float(x1), "y1": float(y1)}
(d / "fg_bbox.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
vis = img.copy()
cv2.rectangle(vis, (int(x0 * w), int(y0 * h)), (int(x1 * w), int(y1 * h)), (0, 255, 0), 3)
cv2.imwrite(str(d / "fg_bbox_debug.jpg"), vis)
print(char, out, "image", w, h)
