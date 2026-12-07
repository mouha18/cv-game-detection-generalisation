"""Leave-one-game-out (LOGO) and in-game training + evaluation.

Run keys: kind = ex_<game> (train on the other three games, test on <game>) or all
(train on all four games' train splits, test on each game's held-in test split).
Both are evaluated on the SAME 300 test frames per game, so the generalisation drop is
mAP(all, game) - mAP(ex_game, game). Every LOGO model is also scored zero-shot on Valorant.
Results are appended to results/runs.csv; finished runs are skipped (resume-safe).

  python src/03_train_eval.py --smoke            # 1 epoch, ex_cs2, raw
  python src/03_train_eval.py                    # everything
  python src/03_train_eval.py --conditions raw clahe
"""
import argparse, sys, time, csv
from pathlib import Path
import numpy as np, pandas as pd, yaml
sys.path.insert(0, str(Path(__file__).parent))
from config import SUB, DATA, RESULTS, RUNS, GAMES, CONDITIONS, SEEDS, IMGSZ, EPOCHS, BATCH, MODEL

FIELDS = ["kind", "condition", "seed", "eval_game", "subset", "n_images", "map50", "map5095",
          "precision", "recall", "epochs", "train_s"]


def img_dir(cond, kind):
    if cond == "histmatch":
        return SUB / ("histmatch_all" if kind == "all" else f"histmatch_{kind.replace('ex_', 'ex_')}")
    return SUB / cond


def listing(d, split, games=None, names=None):
    if split == "valorant":                      # written names differ from the source filenames
        return sorted(str(p).replace("\\", "/") for p in (d / split / "images").glob("*.jpg")), None
    meta = pd.read_csv(SUB / "subset.csv")
    m = meta[meta.split == split]
    if games is not None:
        m = m[m.game.isin(games)]
    if names is not None:
        m = m[m.name.isin(names)]
    return [str(d / split / "images" / f"{n}.jpg").replace("\\", "/") for n in m.name], m


def write_list(path, items):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(items) + "\n")
    return str(path).replace("\\", "/")


def make_yaml(key, train, val):
    y = DATA / "yaml" / f"{key}.yaml"
    y.parent.mkdir(parents=True, exist_ok=True)
    y.write_text(yaml.safe_dump({"path": str(SUB).replace("\\", "/"), "train": train, "val": val, "names": {0: "character"}}))
    return str(y)


def done(key_row):
    f = RESULTS / "runs.csv"
    if not f.exists():
        return False
    d = pd.read_csv(f)
    q = d[(d.kind == key_row[0]) & (d.condition == key_row[1]) & (d.seed == key_row[2])]
    return len(q) > 0


def append(rows):
    f = RESULTS / "runs.csv"
    new = not f.exists()
    with open(f, "a", newline="") as fh:
        w = csv.DictWriter(fh, FIELDS)
        if new:
            w.writeheader()
        w.writerows(rows)


def run(kind, cond, seed, epochs, tag=""):
    from ultralytics import YOLO
    d = img_dir(cond, kind)
    train_games = GAMES if kind == "all" else [g for g in GAMES if g != kind.replace("ex_", "")]
    tr, _ = listing(d, "train", train_games)
    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(tr)); nval = len(tr) // 10        # 10% of TRAINING games for monitoring
    val = [tr[i] for i in idx[:nval]]; tr = [tr[i] for i in idx[nval:]]
    key = f"{tag}{kind}_{cond}_{seed}"
    y = make_yaml(key, write_list(DATA / "yaml" / f"{key}_train.txt", tr), write_list(DATA / "yaml" / f"{key}_val.txt", val))
    t0 = time.time()
    model = YOLO(MODEL)
    model.train(data=y, epochs=epochs, imgsz=IMGSZ, batch=BATCH, seed=seed, deterministic=False, workers=4,
                project=str(RUNS), name=key, exist_ok=True, patience=0, plots=False, verbose=False, amp=True)
    train_s = round(time.time() - t0)
    best = YOLO(str(RUNS / key / "weights" / "last.pt"))        # fixed epoch budget -> final weights, no early stop on val
    rows = []
    eval_games = GAMES if kind == "all" else [kind.replace("ex_", "")]
    evals = []
    for g in eval_games:
        te, m = listing(d, "test", [g])
        evals.append((g, "all", te))
        for t in ("night", "day"):
            sub = [p for p, n in zip(te, m.tod) if n == t]
            if len(sub) >= 30:
                evals.append((g, t, sub))
    if kind != "all":
        va, _ = listing(d, "valorant")
        evals.append(("valorant", "all", va))
    for g, sset, items in evals:
        yy = make_yaml(f"{key}_{g}_{sset}", write_list(DATA / "yaml" / f"{key}_{g}_{sset}.txt", items),
                       write_list(DATA / "yaml" / f"{key}_{g}_{sset}.txt", items))
        r = best.val(data=yy, imgsz=IMGSZ, batch=BATCH, verbose=False, plots=False, project=str(RUNS), name=f"{key}_eval", exist_ok=True)
        rows.append(dict(kind=kind, condition=cond, seed=seed, eval_game=g, subset=sset, n_images=len(items),
                         map50=round(float(r.box.map50), 4), map5095=round(float(r.box.map), 4),
                         precision=round(float(r.box.mp), 4), recall=round(float(r.box.mr), 4), epochs=epochs, train_s=train_s))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--smoke-epochs", type=int, default=1)
    ap.add_argument("--conditions", nargs="*", default=CONDITIONS)
    ap.add_argument("--seeds", nargs="*", type=int, default=SEEDS)
    a = ap.parse_args()
    RESULTS.mkdir(exist_ok=True)
    if a.smoke:
        rows = run("ex_cs2", "raw", 42, a.smoke_epochs, tag="smoke_")
        pd.DataFrame(rows).to_csv(RESULTS / "smoke.csv", index=False)
        print(pd.DataFrame(rows).to_string())
        return
    kinds = ["all"] + [f"ex_{g}" for g in GAMES]
    for seed in a.seeds:
        for cond in a.conditions:
            for kind in kinds:
                if done((kind, cond, seed)):
                    continue
                print(f"=== {kind} {cond} seed {seed}", flush=True)
                append(run(kind, cond, seed, EPOCHS))


if __name__ == "__main__":
    main()
