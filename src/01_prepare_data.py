"""Subsample, split by sequence, resize to 640 px wide, merge classes to one 'character'.

In-game games: 1500 frames each = 1200 train + 300 test. The test split is made of whole
video sequences (group key) so near-duplicate neighbouring frames cannot leak.
Valorant: all 'enemy' boxes of the 620 original images are kept as a zero-shot set.
Writes data/subset/raw/{train,test}/{images,labels} and data/subset/subset.csv.
"""
import sys, shutil
from pathlib import Path
import numpy as np, pandas as pd
from PIL import Image
sys.path.insert(0, str(Path(__file__).parent))
from config import DATA, RAW, SUB, SEED, GAMES, FRAMES_PER_GAME, IMGSZ, is_hud_box

N_TEST = 300


def read_boxes(label_path, keep=None):
    out = []
    for l in Path(label_path).read_text().splitlines():
        p = l.split()
        if len(p) >= 5 and (keep is None or int(p[0]) in keep):
            out.append(p[1:5])
    return out


def write(img_path, boxes, dst_dir, name, game=None):
    boxes = [b for b in boxes if not is_hud_box(game, float(b[1]), float(b[2]))]
    (dst_dir / "images").mkdir(parents=True, exist_ok=True)
    (dst_dir / "labels").mkdir(parents=True, exist_ok=True)
    im = Image.open(img_path).convert("RGB")
    w, h = im.size
    im.resize((IMGSZ, round(IMGSZ * h / w)), Image.LANCZOS).save(dst_dir / "images" / f"{name}.jpg", quality=95)
    (dst_dir / "labels" / f"{name}.txt").write_text("".join(f"0 {' '.join(b)}\n" for b in boxes))


def main():
    rng = np.random.default_rng(SEED)
    df = pd.read_csv(DATA / "games.csv")
    df = df.drop_duplicates("uid", keep="first")            # Roboflow augmented copies share the id
    if SUB.exists():
        shutil.rmtree(SUB)
    rows = []
    for game in GAMES:
        d = df[df.game == game]
        groups = np.array(sorted(d.group.unique()))
        overall = d.tod.value_counts(normalize=True).reindex(["day", "night", "unk"], fill_value=0)
        best, best_cost = None, 1e9
        for _ in range(500):                                 # test = whole sequences whose day/night mix matches the game
            order = rng.permutation(groups); chosen, n = [], 0
            for g in order:
                if n >= N_TEST * 1.3: break
                chosen.append(g); n += (d.group == g).sum()
            part = d[d.group.isin(chosen)]
            mix = part.tod.value_counts(normalize=True).reindex(["day", "night", "unk"], fill_value=0)
            cost = float((mix - overall).abs().sum()) + (10 if len(part) < N_TEST else 0)
            if cost < best_cost:
                best, best_cost = chosen, cost
        test_groups = best
        te = d[d.group.isin(test_groups)]; tr = d[~d.group.isin(test_groups)]
        te = te.sample(min(N_TEST, len(te)), random_state=SEED)
        tr = tr.sample(FRAMES_PER_GAME - len(te), random_state=SEED)
        for split, part in (("train", tr), ("test", te)):
            for r in part.itertuples():
                lab = r.path.replace("/images/", "/labels/").rsplit(".jpg", 1)[0] + ".txt"
                name = f"{game}_{r.uid}"
                write(r.path, read_boxes(lab), SUB / "raw" / split, name, game)
                rows.append(dict(name=name, game=game, split=split, group=r.group, tod=r.tod))
    vroot = next((RAW / "valorant").rglob("data.yaml")).parent / "labeled data"
    for img in sorted((vroot / "images").glob("*.jpg")):
        boxes = read_boxes(vroot / "labels" / (img.stem + ".txt"), keep={1})   # 1 = enemy
        if boxes:
            name = f"valorant_{len(rows)}"
            write(img, boxes, SUB / "raw" / "valorant", name)
            rows.append(dict(name=name, game="valorant", split="valorant", group="", tod="unk"))
    out = pd.DataFrame(rows); out.to_csv(SUB / "subset.csv", index=False)
    print(out.groupby(["game", "split"]).size().unstack(fill_value=0).to_string())
    print(pd.crosstab([out.game, out.split], out.tod, normalize="index").round(2).to_string())
    ig = out[out.game.isin(GAMES)]
    for game in GAMES:                                       # no sequence shared between train and test
        g = ig[ig.game == game]
        assert not set(g[g.split == "test"].group) & set(g[g.split == "train"].group), game


if __name__ == "__main__":
    main()
