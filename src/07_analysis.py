"""Tables, hypothesis verdicts and figures from results/runs.csv and results/segmentation*.csv.

Generalisation drop = mAP(model trained on all four games, tested on game g)
                    - mAP(model trained on the other three, tested on g), same 300 frames.
Decision rules (fixed in the plan before the results):
  H1  raw drop is largest for marvel (mean over seeds).
  H2  some condition has a lower mean drop than raw, in >= 3 of 4 held-out games,
      with a gain larger than the seed-to-seed spread.
  H3  the H2 winner (else the best held-out-mAP condition) has higher segmentation IoU than raw,
      95% bootstrap CI of the paired difference above zero.
"""
import sys
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
sys.path.insert(0, str(Path(__file__).parent))
from config import RESULTS, ROOT, GAMES, CONDITIONS, SEED

FIG = ROOT / "figures"; FIG.mkdir(exist_ok=True)
COL = {"raw": "#7f7f7f", "clahe": "#0072B2", "histmatch": "#E69F00", "gray": "#009E73"}   # Okabe-Ito, colour-blind safe
NAME = {"raw": "Raw", "clahe": "CLAHE", "histmatch": "Hist. match", "gray": "Grayscale"}
GNAME = {"cs2": "CS2", "rust": "Rust", "marvel": "Marvel Rivals", "apex": "Apex Legends"}
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False, "figure.dpi": 150})


def boot_ci(v, n=5000):
    rng = np.random.default_rng(SEED); v = np.asarray(v, float)
    m = [v[rng.integers(0, len(v), len(v))].mean() for _ in range(n)]
    return v.mean(), np.percentile(m, 2.5), np.percentile(m, 97.5)


def main():
    d = pd.read_csv(RESULTS / "runs.csv")
    a = d[d.subset == "all"]
    ing = a[a.kind == "all"].rename(columns={"map50": "in50", "map5095": "in5095"})[["condition", "seed", "eval_game", "in50", "in5095"]]
    ho = a[a.kind.str.startswith("ex_") & (a.eval_game != "valorant")].rename(columns={"map50": "ho50", "map5095": "ho5095"})[["condition", "seed", "eval_game", "ho50", "ho5095"]]
    m = ing.merge(ho, on=["condition", "seed", "eval_game"])
    m["drop50"] = m.in50 - m.ho50
    m["drop5095"] = m.in5095 - m.ho5095
    assert len(m) == 4 * 4 * 2, len(m)
    m.to_csv(RESULTS / "drops_per_run.csv", index=False)

    # ---- tables
    pg = m.groupby(["condition", "eval_game"]).agg(in50=("in50", "mean"), ho50=("ho50", "mean"), drop50=("drop50", "mean"),
                                                    drop_sd=("drop50", "std"), drop5095=("drop5095", "mean")).round(4)
    pg.to_csv(RESULTS / "drops_by_game.csv")
    seed_mean = m.groupby(["condition", "seed"]).drop50.mean().unstack()
    cond = pd.DataFrame({"mean_drop50": m.groupby("condition").drop50.mean(),
                         "seed_sd": seed_mean.std(axis=1), "seed42": seed_mean[42], "seed43": seed_mean[43],
                         "in_game_mAP50": m.groupby("condition").in50.mean(), "heldout_mAP50": m.groupby("condition").ho50.mean(),
                         "mean_drop5095": m.groupby("condition").drop5095.mean()}).loc[CONDITIONS].round(4)
    cond.to_csv(RESULTS / "drops_by_condition.csv")

    # paired differences vs raw: positive = the condition shrinks the drop
    piv = m.pivot_table(index=["eval_game", "seed"], columns="condition", values="drop50")
    pair = {}
    for c in CONDITIONS[1:]:
        diff = piv["raw"] - piv[c]
        by_game = diff.groupby("eval_game").mean()
        mean, lo, hi = boot_ci(diff.values)
        pair[c] = dict(gain=mean, lo=lo, hi=hi, games_improved=int((by_game > 0).sum()),
                       seed_sd=float(seed_mean.loc[["raw", c]].std(axis=1).max()),
                       held_out_gain=float(m[m.condition == c].ho50.mean() - m[m.condition == "raw"].ho50.mean()))
    pair = pd.DataFrame(pair).T.round(4)
    pair.to_csv(RESULTS / "paired_vs_raw.csv")

    # ---- verdicts
    raw_drop = pg.loc["raw"].drop50
    h1 = raw_drop.idxmax() == "marvel"
    h2c = [c for c in pair.index if pair.loc[c, "gain"] > 0 and pair.loc[c, "games_improved"] >= 3 and pair.loc[c, "gain"] > pair.loc[c, "seed_sd"]]
    h2 = len(h2c) > 0
    seg = pd.read_csv(RESULTS / "segmentation_summary.csv")
    cand = h2c[0] if h2c else cond.heldout_mAP50.drop("raw").idxmax()
    sg = seg[(seg.condition == cand) & (seg.box_mode == "gt") & (seg.method == "otsu")].iloc[0]
    sd_ = seg[(seg.condition == cand) & (seg.box_mode == "det") & (seg.method == "otsu")].iloc[0]
    h3 = bool(sg.diff_lo > 0)

    # ---- valorant, day/night
    vrows = d[d.eval_game == "valorant"]
    val = vrows.groupby("condition").map50.agg(["mean", "std"]).loc[CONDITIONS].round(4)
    val.to_csv(RESULTS / "valorant_zero_shot.csv")
    vf = vrows.groupby(["kind", "condition"]).map50.mean().unstack()[CONDITIONS].round(3)
    tod = d[d.subset.isin(["day", "night"]) & (d.condition == "raw")].groupby(["kind", "eval_game", "subset"]).agg(
        map50=("map50", "mean"), n=("n_images", "first")).round(3)
    tod.to_csv(RESULTS / "day_night_raw.csv")

    # ---- figures
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.8), gridspec_kw={"width_ratios": [1.6, 1]})
    w = 0.2
    for i, c in enumerate(CONDITIONS):
        mu = [pg.loc[(c, g)].drop50 for g in GAMES]
        sd = [pg.loc[(c, g)].drop_sd for g in GAMES]
        ax[0].bar(np.arange(4) + (i - 1.5) * w, mu, w, yerr=sd, color=COL[c], label=NAME[c], capsize=2, error_kw={"lw": 0.8})
    ax[0].set_xticks(range(4)); ax[0].set_xticklabels([GNAME[g] for g in GAMES]); ax[0].set_ylabel("Generalisation drop (mAP@0.5)")
    ax[0].set_title("Drop when the game is unseen (mean of 2 seeds, bar = seed sd)", fontsize=9, loc="left")
    ax[0].legend(frameon=False, fontsize=8)
    cs = CONDITIONS[1:]
    for i, c in enumerate(cs):
        ax[1].errorbar(pair.loc[c, "gain"], i, xerr=[[pair.loc[c, "gain"] - pair.loc[c, "lo"]], [pair.loc[c, "hi"] - pair.loc[c, "gain"]]],
                       fmt="o", color=COL[c], ecolor="black", ms=9, capsize=3)
    ax[1].axvline(0, color="#444", lw=0.8)
    ax[1].set_yticks(range(3)); ax[1].set_yticklabels([NAME[c] for c in cs])
    ax[1].set_xlabel("Drop reduction vs raw, 95% CI (right = better)")
    ax[1].set_title("Paired over 8 game x seed pairs", fontsize=9, loc="left")
    fig.tight_layout(); fig.savefig(FIG / "fig_drop.png"); plt.close(fig)

    fig, ax = plt.subplots(figsize=(6.4, 3.6))
    r = pg.loc["raw"]
    ax.bar(np.arange(4) - 0.2, [r.loc[g].in50 for g in GAMES], 0.38, color="#56B4E9", label="Seen (trained on all four games)")
    ax.bar(np.arange(4) + 0.2, [r.loc[g].ho50 for g in GAMES], 0.38, color="#D55E00", label="Game held out")
    ax.set_xticks(range(4)); ax.set_xticklabels([GNAME[g] for g in GAMES]); ax.set_ylabel("mAP@0.5 (raw frames)")
    ax.legend(frameon=False, fontsize=8); ax.set_ylim(0, 1)
    fig.tight_layout(); fig.savefig(FIG / "fig_in_vs_heldout.png"); plt.close(fig)

    g = seg[seg.box_mode == "gt"]
    fig, ax = plt.subplots(figsize=(6.6, 3.6))
    for j, meth in enumerate(["box", "otsu", "grabcut"]):
        for i, c in enumerate(CONDITIONS):
            q = g[(g.method == meth) & (g.condition == c)].iloc[0]
            ax.bar(j + (i - 1.5) * 0.2, q.iou, 0.2, color=COL[c], label=NAME[c] if j == 0 else None,
                   yerr=[[q.iou - q.iou_lo], [q.iou_hi - q.iou]], capsize=2, error_kw={"lw": 0.8})
    ax.set_xticks(range(3)); ax.set_xticklabels(["Whole box", "Otsu", "GrabCut"]); ax.set_ylabel("Mean IoU, 28 hand masks (95% CI)")
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout(); fig.savefig(FIG / "fig_segmentation.png"); plt.close(fig)

    fig, ax = plt.subplots(figsize=(5, 3.4))
    ax.bar(range(4), val["mean"], yerr=val["std"], color=[COL[c] for c in CONDITIONS], capsize=3)
    ax.set_xticks(range(4)); ax.set_xticklabels([NAME[c] for c in CONDITIONS]); ax.set_ylabel("Zero-shot mAP@0.5 on Valorant")
    fig.tight_layout(); fig.savefig(FIG / "fig_valorant.png"); plt.close(fig)

    # ---- headline numbers
    L = ["# Headline numbers (generated by src/07_analysis.py)", "",
         "## Drop by condition (mAP@0.5, mean of 4 games x 2 seeds)", cond.to_markdown(), "",
         "## Drop by held-out game", pg.to_markdown(), "",
         "## Paired reduction vs raw (positive = smaller drop)", pair.to_markdown(), "",
         "## Valorant zero-shot mAP@0.5 (mean/sd over 4 folds x 2 seeds)", val.to_markdown(), "", vf.to_markdown(), "",
         "## Day vs night (raw)", tod.to_markdown(), "",
         "## Segmentation (Otsu) for the H3 candidate", f"candidate: {cand}",
         f"GT box: IoU {sg.iou:.3f}, diff vs raw {sg.diff_vs_raw:+.3f} [{sg.diff_lo:+.3f}, {sg.diff_hi:+.3f}]",
         f"Detected box: IoU {sd_.iou:.3f}, diff vs raw {sd_.diff_vs_raw:+.3f} [{sd_.diff_lo:+.3f}, {sd_.diff_hi:+.3f}]", "",
         "## Verdicts",
         f"H1 (largest drop is Marvel Rivals): {'SUPPORTED' if h1 else 'NOT SUPPORTED'}; raw drops: " + ", ".join(f"{GNAME[x]} {raw_drop[x]:.3f}" for x in GAMES),
         f"H2 (a step reduces the drop): {'SUPPORTED by ' + ', '.join(h2c) if h2 else 'NOT SUPPORTED'}",
         f"H3 (same step raises segmentation IoU): {'SUPPORTED' if h3 else 'NOT SUPPORTED'}"]
    (RESULTS / "headline_numbers.md").write_text("\n".join(L), encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
