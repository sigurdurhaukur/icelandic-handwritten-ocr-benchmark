"""Step 2 of 2: turn cropped pages upright with a small CNN, then deskew.

The model looks at patches of handwriting and predicts how far they are rotated.
Training labels are free: take pages whose text lines are clearly horizontal and
rotate them by 0/90/180/270 degrees. Two models are trained on disjoint halves of
the letters, so no page is judged by a model that saw it during training.
Pages listed in orientation_labels.json (hand labelled) are never trained on.
"""

import json
import random
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import torch
import torchvision

from crop_rotate import ink_map, warp

SRC, OUT = Path("data/cropped"), Path("data/processed")
LABELS = Path("orientation_labels.json")  # page -> degrees counter-clockwise needed
DEVICE = "mps" if torch.backends.mps.is_available() else "cpu"
PAGE, CROP, STORE, N = 1600, 320, 256, 16


def line_score(ink, angle):
    """How sharply ink separates into rows when rotated by angle."""
    h, w = ink.shape
    side = int(np.hypot(h, w)) + 2
    M = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1)
    M[:, 2] += (side - w) / 2, (side - h) / 2
    rows = cv2.warpAffine(ink, M, (side, side)).sum(1)
    return float(np.sum(np.diff(rows) ** 2))


def patches(rel):
    """The N most inked patches of a page, plus how horizontal its lines look."""
    g = cv2.imread(str(SRC / rel), cv2.IMREAD_GRAYSCALE)
    f = PAGE / max(g.shape)
    g = cv2.resize(g, None, fx=f, fy=f, interpolation=cv2.INTER_AREA)
    ink = ink_map(g).astype(np.float32)
    boxes = []
    for y in range(0, max(g.shape[0] - CROP, 0) + 1, CROP // 2):
        for x in range(0, max(g.shape[1] - CROP, 0) + 1, CROP // 2):
            boxes.append((ink[y:y + CROP, x:x + CROP].mean(), y, x))
    boxes = [b for b in sorted(boxes, reverse=True)[:N] if b[0] > 0.02]
    out = [cv2.resize(g[y:y + CROP, x:x + CROP], (STORE, STORE), interpolation=cv2.INTER_AREA)
           for _, y, x in boxes]
    small = cv2.resize(ink, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA)
    ratio = line_score(small, 0) / (line_score(small, 90) + 1e-9)
    return rel, np.stack(out) if out else np.zeros((0, STORE, STORE), np.uint8), ratio


def batch(imgs, train):
    """uint8 (B,STORE,STORE) -> normalised model input, with labels when training."""
    x = torch.from_numpy(imgs).to(DEVICE).float()[:, None] / 255
    y = None
    if train:
        b = len(x)
        ang = (torch.rand(b, device=DEVICE) - 0.5) * np.radians(16)
        zoom = 0.85 + torch.rand(b, device=DEVICE) * 0.2
        t = torch.zeros(b, 2, 3, device=DEVICE)
        t[:, 0, 0] = t[:, 1, 1] = ang.cos() * zoom
        t[:, 0, 1], t[:, 1, 0] = -ang.sin() * zoom, ang.sin() * zoom
        t[:, :, 2] = (torch.rand(b, 2, device=DEVICE) - 0.5) * 0.15
        grid = torch.nn.functional.affine_grid(t, (b, 1, 224, 224), align_corners=False)
        x = torch.nn.functional.grid_sample(x, grid, padding_mode="reflection", align_corners=False)
        k = torch.randint(0, 4, (b,), device=DEVICE)
        for r in range(1, 4):
            x[k == r] = torch.rot90(x[k == r], r, (2, 3))
        y = (-k) % 4  # quarter turns (counter-clockwise) that undo the rotation
    else:
        x = torch.nn.functional.interpolate(x, size=224, mode="bilinear", align_corners=False)
    x = (x - x.mean((1, 2, 3), keepdim=True)) / (x.std((1, 2, 3), keepdim=True) + 1e-5)
    return x.expand(-1, 3, -1, -1), y


def train_model(data, epochs=3, bs=64):
    model = torchvision.models.resnet18(weights="IMAGENET1K_V1")
    model.fc = torch.nn.Linear(model.fc.in_features, 4)
    model.to(DEVICE).train()
    steps = epochs * (len(data) // bs)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=0.05)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, 3e-4, total_steps=steps)
    for ep in range(epochs):
        order = np.random.permutation(len(data))
        total = right = 0
        for i in range(len(data) // bs):
            x, y = batch(data[order[i * bs:(i + 1) * bs]], train=True)
            out = model(x)
            loss = torch.nn.functional.cross_entropy(out, y, label_smoothing=0.05)
            opt.zero_grad(); loss.backward(); opt.step(); sched.step()
            right += (out.argmax(1) == y).sum().item(); total += len(y)
        print(f"  epoch {ep + 1}: patch accuracy {right / total:.3f}", flush=True)
    return model.eval()


@torch.no_grad()
def predict(model, p):
    return model(batch(p, train=False)[0]).softmax(1).mean(0).cpu().numpy()


def finish(job):
    """Rotate by quarter turns, remove the remaining skew, save."""
    rel, turns = job
    img = np.rot90(cv2.imread(str(SRC / rel)), turns).copy()
    f = 800 / max(img.shape[:2])
    g = cv2.cvtColor(cv2.resize(img, None, fx=f, fy=f, interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
    ink = ink_map(g).astype(np.float32)
    coarse = max(np.arange(-8, 8.1, 1.0), key=lambda a: line_score(ink, a))
    skew = float(max(np.arange(coarse - 0.8, coarse + 0.81, 0.2), key=lambda a: line_score(ink, a)))
    # only rotate when it clearly sharpens the lines and is not at the search limit
    if not 0.4 <= abs(skew) <= 7.5 or line_score(ink, skew) < 1.15 * line_score(ink, 0):
        skew = 0.0
    if skew:
        h, w = img.shape[:2]
        c, s = abs(np.cos(np.radians(skew))), abs(np.sin(np.radians(skew)))
        img = warp(img, (w / 2, h / 2), (w * c + h * s, h * c + w * s), skew)
    (OUT / rel).parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(OUT / rel), img, [cv2.IMWRITE_JPEG_QUALITY, 95])
    return rel, round(skew, 2)


def main():
    random.seed(0); np.random.seed(0); torch.manual_seed(0)
    meta = json.loads((SRC / "meta.json").read_text())
    labels = json.loads(LABELS.read_text())
    held_out = {p.split("/")[0] for p in labels}
    with ProcessPoolExecutor() as pool:
        pages = {rel: (p, r) for rel, p, r in pool.map(patches, sorted(meta), chunksize=8)}

    fold = lambda rel: int(rel.split("/")[0]) % 2
    models = []
    for f in (0, 1):
        data = np.concatenate([p for rel, (p, r) in pages.items()
                               if fold(rel) == f and r > 2 and len(p) and rel.split("/")[0] not in held_out])
        print(f"model {f}: {len(data)} training patches", flush=True)
        models.append(train_model(data))

    turns = {}
    for rel, (p, _) in pages.items():
        if len(p) == 0:  # blank page: nothing to judge
            turns[rel], prob = 0, 0.0
        else:
            use = models if rel.split("/")[0] in held_out else [models[1 - fold(rel)]]
            probs = np.mean([predict(m, p) for m in use], axis=0)
            prob = float(probs.max())
            turns[rel] = int(probs.argmax()) if prob >= 0.5 else 0
        meta[rel].update(rotation=turns[rel] * 90, confidence=round(prob, 3))

    with ProcessPoolExecutor() as pool:
        for rel, skew in pool.map(finish, turns.items(), chunksize=4):
            meta[rel]["skew"] = skew
    (OUT / "meta.json").write_text(json.dumps(meta, indent=1))

    wrong = {p: (meta[p]["rotation"], t) for p, t in labels.items() if meta[p]["rotation"] != t}
    print(f"hand labelled pages: {len(labels) - len(wrong)}/{len(labels)} correct "
          f"(leaving photos as they are: {sum(t == 0 for t in labels.values())}/{len(labels)})")
    print("wrong (predicted, true):", wrong)
    print("rotations:", {a: sum(m["rotation"] == a for m in meta.values()) for a in (0, 90, 180, 270)},
          "| low confidence:", sum(m["confidence"] < 0.8 for m in meta.values()),
          "| deskewed:", sum(m["skew"] != 0 for m in meta.values()))


if __name__ == "__main__":
    main()
