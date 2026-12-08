"""Draw ground-truth character masks for the segmentation experiment (8 frames per game).

For each selected test frame one character (the box shown in green) must be outlined.
The view is a 3x zoom of that box. Masks are saved as 640-px-wide binary PNGs in
data/masks/ and an index (frame, game, box) in data/masks/frames.csv.

  python tools/annotate_masks.py --select      # only write the frame list, no GUI
  python tools/annotate_masks.py               # annotate (resumes where you stopped)

Keys   left click: add vertex      right click or Z: undo vertex
       ENTER: save mask, next      S: skip frame (a replacement is NOT drawn; frame is dropped)
       R: clear polygon            Q: quit (progress is kept)
Outline only the character inside the green box: head to feet, body only. Do NOT include held weapons
(stop at the hand), matching what the detection boxes cover. Be consistent across frames.
"""
import argparse, sys
from pathlib import Path
import cv2, numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from config import SUB, DATA, GAMES, SEED

PER_GAME = 8
OUT = DATA / "masks"
ZOOM = 3


def read_boxes(game_name):
    p = SUB / "raw" / "test" / "labels" / f"{game_name}.txt"
    return [tuple(map(float, l.split()[1:5])) for l in p.read_text().splitlines() if l.strip()]


def select():
    rng = np.random.default_rng(SEED)
    meta = pd.read_csv(SUB / "subset.csv")
    rows = []
    for g in GAMES:
        m = meta[(meta.game == g) & (meta.split == "test")].sample(frac=1, random_state=SEED)
        seen_groups = {}
        for r in m.itertuples():
            if len([x for x in rows if x["game"] == g]) >= PER_GAME:
                break
            if seen_groups.get(r.group, 0) >= 3:        # at most three frames per video sequence
                continue
            boxes = [b for b in read_boxes(r.name) if 0.0015 <= b[2] * b[3] <= 0.25]
            if not boxes:
                continue
            b = boxes[int(np.argmax([x[2] * x[3] for x in boxes]))] if len(boxes) == 1 else sorted(boxes, key=lambda x: x[2] * x[3])[len(boxes) // 2]
            seen_groups[r.group] = seen_groups.get(r.group, 0) + 1
            rows.append(dict(name=r.name, game=g, xc=b[0], yc=b[1], w=b[2], h=b[3]))
    OUT.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(OUT / "frames.csv", index=False)
    print(pd.DataFrame(rows).groupby("game").size().to_string())


def annotate():
    fr = pd.read_csv(OUT / "frames.csv")
    todo = [r for r in fr.itertuples() if not (OUT / f"{r.name}.png").exists()]
    print(f"{len(fr) - len(todo)} done, {len(todo)} to draw")
    for k, r in enumerate(todo):
        img = cv2.imread(str(SUB / "raw" / "test" / "images" / f"{r.name}.jpg"))
        H, W = img.shape[:2]
        x0, y0 = int((r.xc - r.w / 2 * 1.35) * W), int((r.yc - r.h / 2 * 1.35) * H)
        x1, y1 = int((r.xc + r.w / 2 * 1.35) * W), int((r.yc + r.h / 2 * 1.35) * H)
        x0, y0, x1, y1 = max(x0, 0), max(y0, 0), min(x1, W), min(y1, H)
        crop = cv2.resize(img[y0:y1, x0:x1], None, fx=ZOOM, fy=ZOOM, interpolation=cv2.INTER_CUBIC)
        bx = [int((r.xc - r.w / 2) * W - x0) * ZOOM, int((r.yc - r.h / 2) * H - y0) * ZOOM,
              int((r.xc + r.w / 2) * W - x0) * ZOOM, int((r.yc + r.h / 2) * H - y0) * ZOOM]
        pts = []
        win = f"{r.game} {k + 1}/{len(todo)}  [left=add right/Z=undo ENTER=save S=skip R=clear Q=quit]"
        def on_mouse(ev, x, y, *_):
            if ev == cv2.EVENT_LBUTTONDOWN:
                pts.append((x, y))
            elif ev == cv2.EVENT_RBUTTONDOWN and pts:
                pts.pop()
        cv2.namedWindow(win, cv2.WINDOW_AUTOSIZE); cv2.setMouseCallback(win, on_mouse)
        while True:
            view = crop.copy()
            cv2.rectangle(view, (bx[0], bx[1]), (bx[2], bx[3]), (0, 255, 0), 2)
            if len(pts) > 1:
                cv2.polylines(view, [np.array(pts, np.int32)], False, (0, 0, 255), 1)
            for p in pts:
                cv2.circle(view, p, 2, (0, 255, 255), -1)
            cv2.imshow(win, view)
            key = cv2.waitKey(20) & 0xFF
            if key in (ord("z"), ord("Z")) and pts:
                pts.pop()
            elif key in (ord("r"), ord("R")):
                pts.clear()
            elif key in (ord("s"), ord("S")):
                fr = fr[fr.name != r.name]; break
            elif key in (ord("q"), ord("Q")):
                cv2.destroyAllWindows(); fr.to_csv(OUT / "frames.csv", index=False); return
            elif key == 13 and len(pts) >= 3:
                m = np.zeros((H, W), np.uint8)
                full = (np.array(pts, np.float32) / ZOOM + [x0, y0]).astype(np.int32)
                cv2.fillPoly(m, [full], 255)
                cv2.imwrite(str(OUT / f"{r.name}.png"), m); break
        cv2.destroyWindow(win)
    fr.to_csv(OUT / "frames.csv", index=False)
    cv2.destroyAllWindows()


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--select", action="store_true")
    a = ap.parse_args()
    if a.select or not (OUT / "frames.csv").exists():
        select()
    if not a.select:
        annotate()
