"""Pick demo frames per game for the dashboard: raw, seed 42, conf 0.25. A good frame has >= 1 true box, the seen model
finds every one, and the held-out model finds some but not all or finds them with lower confidence, so both panels show
detections and the drop is visible. Writes results/demo_frames.csv (game, name, n_gt, seen_found, out_found, seen_fp, out_fp)."""
import sys
from pathlib import Path
import cv2, pandas as pd
sys.path.insert(0, str(Path(__file__).parent))
from config import SUB, RUNS, RESULTS, GAMES
import importlib
seg = importlib.import_module("05_segment")


def main():
    from ultralytics import YOLO
    meta = pd.read_csv(SUB / "subset.csv"); seen = YOLO(str(RUNS / "all_raw_42" / "weights" / "last.pt")); rows = []
    for g in GAMES:
        out = YOLO(str(RUNS / f"ex_{g}_raw_42" / "weights" / "last.pt"))
        for n in meta[(meta.game == g) & (meta.split == "test")].name:
            img = cv2.imread(str(SUB / "raw" / "test" / "images" / f"{n}.jpg")); H, W = img.shape[:2]
            gt = [seg.xywhn_to_xyxy(tuple(map(float, l.split()[1:5])), W, H) for l in (SUB / "raw" / "test" / "labels" / f"{n}.txt").read_text().splitlines() if l.strip()]
            if not gt:
                continue
            res = []
            for m in (seen, out):
                pr = [list(map(int, b)) for b in m.predict(img, imgsz=640, conf=0.25, verbose=False)[0].boxes.xyxy.cpu().numpy()]
                tp = sum(any(seg.box_iou(p, q) >= 0.5 for p in pr) for q in gt)
                res.append((tp, sum(not any(seg.box_iou(p, q) >= 0.5 for q in gt) for p in pr)))
            rows.append(dict(game=g, name=n, n_gt=len(gt), seen_found=res[0][0], out_found=res[1][0], seen_fp=res[0][1], out_fp=res[1][1]))
    d = pd.DataFrame(rows); d.to_csv(RESULTS / "demo_frames_all.csv", index=False)
    good = d[(d.seen_found == d.n_gt) & (d.out_found >= 1) & (d.out_found < d.n_gt) & (d.seen_fp <= 1)]
    ok = d[(d.seen_found == d.n_gt) & (d.out_found >= 1) & (d.seen_fp <= 1) & ~d.name.isin(good.name)]
    pick = pd.concat([good.assign(tier=1), ok.assign(tier=2)]).sort_values(["game", "tier", "n_gt"], ascending=[True, True, False]).groupby("game").head(5)
    pick.to_csv(RESULTS / "demo_frames.csv", index=False); print(pick.to_string())


if __name__ == "__main__":
    main()
