"""Classical segmentation inside character boxes, compared across preprocessing conditions (H3).

For each hand-drawn mask the frame is converted with a condition (raw/clahe/histmatch/gray),
a box is obtained in two ways, and three methods produce a mask inside it:
  boxes   gt   = the dataset's ground-truth box (isolates segmentation error)
          det  = best detection from the leave-one-game-out model of that frame's game,
                 trained and run under the same condition (a miss scores IoU 0)
  methods box     whole box as mask (floor), otsu, grabcut (rect init, rectangle padded by 15%, result cut to the box)
Masks are cleaned with opening, closing and largest-component filtering.
Writes results/segmentation.csv (per mask) and results/segmentation_summary.csv
(mean IoU/Dice with 95% bootstrap CI, and paired difference to raw).
"""
import sys
from pathlib import Path
import cv2, numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).parent))
from config import SUB, DATA, RUNS, RESULTS, CONDITIONS, SEED

DET_SEED = 42
KERNEL = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))


def cond_dir(cond, game):
    return SUB / (f"histmatch_ex_{game}" if cond == "histmatch" else cond)


def clean(m):
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, KERNEL)
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, KERNEL)
    n, lab, stats, _ = cv2.connectedComponentsWithStats(m)
    if n <= 1:
        return m
    return ((lab == 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))) * 255).astype(np.uint8)


def seg_box(shape, box):
    m = np.zeros(shape[:2], np.uint8); x0, y0, x1, y1 = box; m[y0:y1, x0:x1] = 255
    return m


def seg_otsu(img, box):
    x0, y0, x1, y1 = box
    g = cv2.cvtColor(img[y0:y1, x0:x1], cv2.COLOR_BGR2GRAY)
    _, t = cv2.threshold(cv2.GaussianBlur(g, (5, 5), 0), 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    h, w = t.shape
    c = (slice(h // 4, 3 * h // 4), slice(w // 4, 3 * w // 4))
    if (t[c] > 0).mean() < 0.5:                                # keep the polarity that covers the box centre
        t = 255 - t
    m = np.zeros(img.shape[:2], np.uint8); m[y0:y1, x0:x1] = t
    return m


GC_PAD = 0.15   # GrabCut starts from the box grown by 15%: with a tight rectangle there is no background to learn from


def seg_grabcut(img, box):
    x0, y0, x1, y1 = box
    H, W = img.shape[:2]
    if x1 - x0 < 4 or y1 - y0 < 4:
        return seg_box(img.shape, box)
    px, py = int((x1 - x0) * GC_PAD) + 2, int((y1 - y0) * GC_PAD) + 2
    rx0, ry0, rx1, ry1 = max(x0 - px, 0), max(y0 - py, 0), min(x1 + px, W), min(y1 + py, H)
    m = np.zeros((H, W), np.uint8)
    try:
        cv2.grabCut(img, m, (rx0, ry0, rx1 - rx0, ry1 - ry0), np.zeros((1, 65)), np.zeros((1, 65)), 5, cv2.GC_INIT_WITH_RECT)
    except cv2.error:
        return seg_box(img.shape, box)
    fg = np.where((m == cv2.GC_FGD) | (m == cv2.GC_PR_FGD), 255, 0).astype(np.uint8)
    return fg & seg_box(img.shape, box)                    # result is limited to the original box


METHODS = {"box": lambda im, b: seg_box(im.shape, b), "otsu": seg_otsu, "grabcut": seg_grabcut}


def iou_dice(p, g):
    p, g = p > 0, g > 0
    i = (p & g).sum(); u = (p | g).sum()
    return (i / u if u else 0.0), (2 * i / (p.sum() + g.sum()) if (p.sum() + g.sum()) else 0.0)


def xywhn_to_xyxy(b, W, H):
    xc, yc, w, h = b
    return [max(int((xc - w / 2) * W), 0), max(int((yc - h / 2) * H), 0), min(int((xc + w / 2) * W), W), min(int((yc + h / 2) * H), H)]


def box_iou(a, b):
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0])); iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    i = ix * iy; u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - i
    return i / u if u else 0


def detect(model, img, gt_box):
    r = model.predict(img, imgsz=640, conf=0.25, device="cpu", verbose=False)[0]
    best, bi = None, 0.5                                        # a detection counts if IoU >= 0.5 with the GT box
    for b, c in zip(r.boxes.xyxy.cpu().numpy().astype(int), r.boxes.conf.cpu().numpy()):
        v = box_iou(b, gt_box)
        if v >= bi:
            best, bi = [int(x) for x in b], v
    return best


def bootstrap(v, n=2000, rng=None):
    v = np.asarray(v); rng = rng or np.random.default_rng(SEED)
    means = [v[rng.integers(0, len(v), len(v))].mean() for _ in range(n)]
    return v.mean(), np.percentile(means, 2.5), np.percentile(means, 97.5)


def main():
    from ultralytics import YOLO
    fr = pd.read_csv(DATA / "masks" / "frames.csv")
    models = {}
    rows = []
    for cond in CONDITIONS:
        for r in fr.itertuples():
            img = cv2.imread(str(cond_dir(cond, r.game) / "test" / "images" / f"{r.name}.jpg"))
            gt = cv2.imread(str(DATA / "masks" / f"{r.name}.png"), 0)
            H, W = img.shape[:2]
            gtbox = xywhn_to_xyxy((r.xc, r.yc, r.w, r.h), W, H)
            key = (r.game, cond)
            if key not in models:
                models[key] = YOLO(str(RUNS / f"ex_{r.game}_{cond}_{DET_SEED}" / "weights" / "last.pt"))
            detbox = detect(models[key], img, gtbox)
            for mode, box in (("gt", gtbox), ("det", detbox)):
                for name, fn in METHODS.items():
                    if box is None:
                        iou = dice = 0.0
                    else:
                        iou, dice = iou_dice(clean(fn(img, box)) if name != "box" else fn(img, box), gt)
                    rows.append(dict(name=r.name, game=r.game, condition=cond, box_mode=mode, method=name,
                                     detected=box is not None, iou=iou, dice=dice))
    d = pd.DataFrame(rows); d.to_csv(RESULTS / "segmentation.csv", index=False)
    out = []
    for (mode, method), g in d.groupby(["box_mode", "method"]):
        base = g[g.condition == "raw"].set_index("name").iou
        for cond, gc in g.groupby("condition"):
            m, lo, hi = bootstrap(gc.iou.values)
            diff = (gc.set_index("name").iou - base).dropna().values
            dm, dlo, dhi = bootstrap(diff) if cond != "raw" else (0, 0, 0)
            out.append(dict(box_mode=mode, method=method, condition=cond, n=len(gc), detected=int(gc.detected.sum()),
                            iou=m, iou_lo=lo, iou_hi=hi, dice=gc.dice.mean(), diff_vs_raw=dm, diff_lo=dlo, diff_hi=dhi))
    s = pd.DataFrame(out).round(4); s.to_csv(RESULTS / "segmentation_summary.csv", index=False)
    print(s.to_string(index=False))


if __name__ == "__main__":
    main()
