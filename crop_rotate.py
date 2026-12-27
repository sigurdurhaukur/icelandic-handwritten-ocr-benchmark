"""Step 1 of 2: crop each letter photo to the paper and straighten it.

    python crop_rotate.py     # data/images  -> data/cropped
    python orient.py          # data/cropped -> data/processed (turn upright + deskew)
"""

import json
import sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np

SRC = Path("data/images")
OUT = Path("data/cropped")
WORK = 800  # long side used for analysis


def paper_mask(small):
    """Pixels that differ from a smooth model of the backdrop, fitted on the image border."""
    lab = cv2.cvtColor(small, cv2.COLOR_BGR2LAB).astype(np.float32)
    h, w = lab.shape[:2]
    yy, xx = np.mgrid[0:h, 0:w]
    x, y = xx / w - 0.5, yy / h - 0.5
    basis = np.stack([np.ones_like(x), x, y, x * x, y * y, x * y], -1).astype(np.float32)
    b = max(4, int(0.03 * min(h, w)))
    border = np.zeros((h, w), bool)
    border[:b] = border[-b:] = border[:, :b] = border[:, -b:] = True
    A, t = basis[border], lab[border]
    keep = np.ones(len(A), bool)
    for _ in range(6):  # robust fit: drop border pixels that are probably paper
        coef = np.linalg.lstsq(A[keep], t[keep], rcond=None)[0]
        res = np.linalg.norm((A @ coef - t) * (0.6, 1.5, 1.5), axis=1)
        keep = res <= max(6.0, np.percentile(res, 60))
    dist = np.linalg.norm((lab - basis @ coef) * (0.6, 1.5, 1.5), axis=2)
    dist = np.clip(dist * 4, 0, 255).astype(np.uint8)
    otsu, _ = cv2.threshold(dist, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    thresh = np.clip(otsu * 0.6, 4 * np.percentile(res[keep], 98), 100)
    mask = (dist > thresh).astype(np.uint8) * 255
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    return cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((21, 21), np.uint8))


def find_paper(small):
    """Return (rotated rect, ok). ok is False when no believable page was found."""
    mask = paper_mask(small)
    cnts = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]
    if not cnts:
        return None, False
    biggest = max(cv2.contourArea(c) for c in cnts)
    pts = np.vstack([cv2.convexHull(c) for c in cnts if cv2.contourArea(c) > 0.15 * biggest])
    rect = cv2.minAreaRect(cv2.convexHull(pts))
    area = rect[1][0] * rect[1][1] / (small.shape[0] * small.shape[1])
    return rect, 0.12 < area < 1.3


def is_flatbed(lab_border):
    """Scans with a white surround are already cropped."""
    return np.median(lab_border[:, 0]) > 225 and np.median(np.abs(lab_border[:, 1:] - 128)) < 12


def ink_map(gray):
    ink = cv2.adaptiveThreshold(gray, 1, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY_INV, 25, 12)
    n, lab, stats, _ = cv2.connectedComponentsWithStats(ink)
    big = max(gray.shape) * 0.12  # drop paper edges, folds and ruled lines
    ok = (stats[:, 4] > 6) & (stats[:, 2] < big) & (stats[:, 3] < big)
    ok[0] = False
    return ok[lab].astype(np.uint8)


def ink_lost(small, rect):
    """Share of the ink that would fall outside the crop."""
    ink = ink_map(cv2.cvtColor(small, cv2.COLOR_BGR2GRAY))
    m = int(0.02 * min(ink.shape))
    ink[:m] = ink[-m:] = 0
    ink[:, :m] = ink[:, -m:] = 0
    (c, (w, h), a) = rect
    keep = np.zeros_like(ink)
    cv2.fillPoly(keep, [cv2.boxPoints((c, (w * 1.03, h * 1.03), a)).astype(np.int32)], 1)
    return float((ink * (1 - keep)).sum() / max(ink.sum(), 1))


def warp(img, center, size, angle):
    """Cut a size=(w,h) window around center, rotated counter-clockwise by angle."""
    w, h = int(round(size[0])), int(round(size[1]))
    M = cv2.getRotationMatrix2D(center, angle, 1)
    M[:, 2] += w / 2 - center[0], h / 2 - center[1]
    return cv2.warpAffine(img, M, (w, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)


def process(path):
    img = cv2.imread(str(path))
    H, W = img.shape[:2]
    s = WORK / max(H, W)
    small = cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    lab = cv2.cvtColor(small, cv2.COLOR_BGR2LAB).astype(np.float32)
    border = np.concatenate([lab[:12].reshape(-1, 3), lab[-12:].reshape(-1, 3),
                             lab[:, :12].reshape(-1, 3), lab[:, -12:].reshape(-1, 3)])

    status, lost, angle = "cropped", 0.0, 0.0
    if is_flatbed(border):
        status = "flatbed scan"
    else:
        rect, ok = find_paper(small)
        if not ok:
            status = "no page found"
        else:
            lost = ink_lost(small, rect)
            if lost > 0.03:
                status = "rejected: would cut text"

    out = img
    if status == "cropped":
        (cx, cy), (rw, rh), angle = rect
        if angle > 45:
            angle, rw, rh = angle - 90, rh, rw
        elif angle < -45:
            angle, rw, rh = angle + 90, rh, rw
        pad = 0.012 * max(rw, rh)
        out = warp(img, (cx / s, cy / s), ((rw + 2 * pad) / s, (rh + 2 * pad) / s), angle)

    rel = path.relative_to(SRC)
    (OUT / rel).parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(OUT / rel), out, [cv2.IMWRITE_JPEG_QUALITY, 95])
    return str(rel), dict(
        status=status, crop_angle=round(float(angle), 2), ink_outside=round(lost, 3),
        area_kept=round(float(out.shape[0] * out.shape[1] / (H * W)), 3),
    )


if __name__ == "__main__":
    files = sorted(Path(p) for p in (sys.argv[1:] or SRC.glob("*/*.jpg")))
    cv2.setNumThreads(1)
    with ProcessPoolExecutor() as pool:
        meta = dict(pool.map(process, files, chunksize=4))
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "meta.json").write_text(json.dumps(meta, indent=1))
    print(len(meta), "pages", Counter(m["status"] for m in meta.values()))
    print("median area kept when cropped:",
          np.median([m["area_kept"] for m in meta.values() if m["status"] == "cropped"]))
