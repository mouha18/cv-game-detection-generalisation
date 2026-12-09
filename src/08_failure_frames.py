"""Pick failure frames for the paper: worst detections per held-out game (raw, seed 42 LOGO models)
and the worst Otsu segmentations. Outputs figures/fig_failures_detection.png and fig_failures_segmentation.png
plus results/failure_frames.csv (so the captions can be checked against numbers)."""
import sys
from pathlib import Path
import cv2, numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).parent))
from config import SUB, RUNS, RESULTS, ROOT, GAMES, DATA
import importlib
seg = importlib.import_module("05_segment")


def yolo_boxes(path, W, H):
    out = []
    for l in Path(path).read_text().splitlines():
        if l.strip():
            p = l.split(); xc, yc, w, h = map(float, p[1:5]); out.append(seg.xywhn_to_xyxy((xc, yc, w, h), W, H))
    return out


def main():
    from ultralytics import YOLO
    meta = pd.read_csv(SUB / "subset.csv"); rows, tiles = [], []
    for g in GAMES:
        model = YOLO(str(RUNS / f"ex_{g}_raw_42" / "weights" / "last.pt"))
        best = None
        for n in meta[(meta.game == g) & (meta.split == "test")].name:
            img = cv2.imread(str(SUB / "raw" / "test" / "images" / f"{n}.jpg")); H, W = img.shape[:2]
            gt = yolo_boxes(SUB / "raw" / "test" / "labels" / f"{n}.txt", W, H)
            if len(gt) < 2:
                continue
            r = model.predict(img, imgsz=640, conf=0.25, device="cpu", verbose=False)[0]
            pr = [list(map(int, b)) for b in r.boxes.xyxy.cpu().numpy()]
            tp = sum(any(seg.box_iou(p, q) >= 0.5 for p in pr) for q in gt)
            fp = sum(not any(seg.box_iou(p, q) >= 0.5 for q in gt) for p in pr)
            score = tp / len(gt) - 0.1 * fp                       # lower = worse
            if best is None or score < best[0]:
                best = (score, n, img, gt, pr, tp, fp)
        score, n, img, gt, pr, tp, fp = best
        for b in gt: cv2.rectangle(img, tuple(b[:2]), tuple(b[2:]), (0, 200, 0), 2)
        for b in pr: cv2.rectangle(img, tuple(b[:2]), tuple(b[2:]), (0, 0, 255), 2)
        cv2.putText(img, f"{g}: {tp}/{len(gt)} found, {fp} false", (6, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        tiles.append(cv2.resize(img, (640, 360))); rows.append(dict(kind="detection", game=g, name=n, gt=len(gt), found=tp, false_pos=fp))
    cv2.imwrite(str(ROOT / "figures" / "fig_failures_detection.png"), np.vstack([np.hstack(tiles[:2]), np.hstack(tiles[2:])]))
    s = pd.read_csv(RESULTS / "segmentation.csv"); s = s[(s.condition == "raw") & (s.box_mode == "gt") & (s.method == "otsu")].sort_values("iou").head(3)
    fr = pd.read_csv(DATA / "masks" / "frames.csv").set_index("name"); tiles = []
    for r in s.itertuples():
        img = cv2.imread(str(SUB / "raw" / "test" / "images" / f"{r.name}.jpg")); H, W = img.shape[:2]; f = fr.loc[r.name]
        b = seg.xywhn_to_xyxy((f.xc, f.yc, f.w, f.h), W, H); gt = cv2.imread(str(DATA / "masks" / f"{r.name}.png"), 0)
        pm = seg.clean(seg.seg_otsu(img, b)); pad = 25
        x0, y0, x1, y1 = max(b[0] - pad, 0), max(b[1] - pad, 0), min(b[2] + pad, W), min(b[3] + pad, H)
        o = img.copy(); o[gt > 0] = (0.5 * o[gt > 0] + 0.5 * np.array([0, 255, 0])).astype(np.uint8)
        o[pm > 0] = (0.5 * o[pm > 0] + 0.5 * np.array([0, 0, 255])).astype(np.uint8)
        t = cv2.resize(o[y0:y1, x0:x1], (300, 300)); cv2.putText(t, f"{r.game} IoU {r.iou:.2f}", (6, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2)
        tiles.append(t); rows.append(dict(kind="segmentation", game=r.game, name=r.name, iou=round(r.iou, 3)))
    cv2.imwrite(str(ROOT / "figures" / "fig_failures_segmentation.png"), np.hstack(tiles))
    pd.DataFrame(rows).to_csv(RESULTS / "failure_frames.csv", index=False); print(pd.DataFrame(rows).to_string())


if __name__ == "__main__":
    main()
