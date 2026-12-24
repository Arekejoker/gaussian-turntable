import os
from pathlib import Path

import cv2 as cv
import numpy as np

root = Path(
    os.environ.get("GAUSSIAN_WORK", Path(__file__).resolve().parents[1] / "work")
).resolve()
cv.setNumThreads(3)
for path in sorted((root / "frames").glob("*.png")):
    im = cv.imread(str(path))
    raw = cv.imread(str(root / "masks-u2net" / path.name), 0)
    b, g, r = cv.split(im)
    v = cv.cvtColor(im, cv.COLOR_BGR2GRAY)
    red = cv.subtract(r, b)
    sel = (
        ((v > 184) | (v < 117) | (red > 12))
        & (np.arange(v.shape[1])[None, :] > 44)
        & (np.arange(v.shape[1])[None, :] < 852)
    )
    base = np.where(sel, 255, 0).astype("uint8")
    base[1696:] = 0
    base[:60] = 0
    # Keep the trained segmentation for the soft white hat and hair.
    base[:363] = cv.max(raw[:363], base[:363])
    base = cv.morphologyEx(
        base, cv.MORPH_CLOSE, cv.getStructuringElement(cv.MORPH_ELLIPSE, (5, 5))
    )
    n, labels, stats, _ = cv.connectedComponentsWithStats((base > 120).astype("uint8"))
    keep = stats[:, 4] > 85
    keep[0] = False
    base[~keep[labels]] = 0
    _, holes, hs, _ = cv.connectedComponentsWithStats((base < 128).astype("uint8"))
    fill = hs[:, 4] < 640
    fill[0] = False
    base[fill[holes]] = 255
    base = cv.GaussianBlur(base, (5, 5), 0.92)
    base[1696:] = 0
    base[:60] = 0
    assert cv.imwrite(str(root / "masks" / path.name), base)
    if keep.sum() > 1 or (base > 127).sum() < 225000:
        print(path.stem, stats[keep, 4])
