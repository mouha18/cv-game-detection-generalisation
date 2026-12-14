"""Local still-image dashboard for the project.   usage: streamlit run app/dashboard.py

Needs the local data/ and runs/ folders produced by the pipeline (both are git-ignored).
Still images only: it runs the trained detectors on a frame you pick or upload. There is no screen capture
and no live-game input, by design (see the Ethics section of the paper).
"""
import sys, importlib
from pathlib import Path
import cv2, numpy as np, pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from config import SUB, DATA, RUNS, RESULTS, GAMES, CONDITIONS, SEED, IMGSZ

prep = importlib.import_module("02_preprocess")
seg = importlib.import_module("05_segment")

GN = {"cs2": "CS2", "rust": "Rust", "marvel": "Marvel Rivals", "apex": "Apex Legends"}
CN = {"raw": "Raw", "clahe": "CLAHE", "histmatch": "Histogram matching", "gray": "Grayscale"}
GT_COL, PRED_COL = (0, 200, 0), (0, 0, 255)       # BGR

st.set_page_config(page_title="Game-character detection demo", layout="wide")


# ---------------------------------------------------------------- cached resources
@st.cache_resource
def load_model(kind, cond, seed=42):
    from ultralytics import YOLO
    return YOLO(str(RUNS / f"{kind}_{cond}_{seed}" / "weights" / "last.pt"))


@st.cache_resource
def hist_ref(fold):
    """Same reference as 02_preprocess: 100 train frames per game; 'all' uses all four, a game name leaves it out."""
    rng = np.random.default_rng(SEED)
    meta = pd.read_csv(SUB / "subset.csv"); tr = meta[meta.split == "train"]
    names = {g: sorted(rng.choice(tr[tr.game == g].name.values, prep.N_REF, replace=False)) for g in GAMES}
    games = GAMES if fold == "all" else [g for g in GAMES if g != fold]
    return prep.build_reference([SUB / "raw" / "train" / "images" / f"{n}.jpg" for g in games for n in names[g]])


@st.cache_data
def test_frames():
    meta = pd.read_csv(SUB / "subset.csv")
    return meta[meta.split == "test"].reset_index(drop=True)


@st.cache_data
def hand_masks():
    p = DATA / "masks" / "frames.csv"
    return pd.read_csv(p).set_index("name") if p.exists() else pd.DataFrame()


def condition(img, cond, fold):
    if cond == "clahe":
        return prep.clahe(img)
    if cond == "gray":
        return prep.gray(img)
    if cond == "histmatch":
        return prep.hist_match(img, hist_ref(fold))
    return img


def detect(img, kind, cond, conf):
    r = load_model(kind, cond).predict(img, imgsz=IMGSZ, conf=conf, verbose=False)[0]
    return [(list(map(int, b)), float(c)) for b, c in zip(r.boxes.xyxy.cpu().numpy(), r.boxes.conf.cpu().numpy())]


def draw(img, preds, gts=None):
    o = img.copy()
    for b in (gts or []):
        cv2.rectangle(o, tuple(b[:2]), tuple(b[2:]), GT_COL, 2)
    for b, c in preds:
        cv2.rectangle(o, tuple(b[:2]), tuple(b[2:]), PRED_COL, 2)
        cv2.putText(o, f"{c:.2f}", (b[0], max(b[1] - 4, 12)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, PRED_COL, 2)
    return cv2.cvtColor(o, cv2.COLOR_BGR2RGB)


def gt_boxes(name, shape):
    p = SUB / "raw" / "test" / "labels" / f"{name}.txt"
    H, W = shape[:2]
    return [seg.xywhn_to_xyxy(tuple(map(float, l.split()[1:5])), W, H) for l in p.read_text().splitlines() if l.strip()]


def match(preds, gts):
    return sum(any(seg.box_iou(p[0], g) >= 0.5 for p in preds) for g in gts)


# ---------------------------------------------------------------- sidebar: choose a frame
st.sidebar.title("Frame")
src = st.sidebar.radio("Source", ["Sample test frame", "Upload an image"])
name, gts, hand = None, None, None
if src == "Sample test frame":
    game = st.sidebar.selectbox("Game", GAMES, format_func=GN.get, index=2)
    fr = test_frames(); fr = fr[fr.game == game]
    demo_p = RESULTS / "demo_frames.csv"
    use_demo = st.sidebar.checkbox("Suggested frames (seen model finds all, held-out finds some)", value=demo_p.exists())
    only_hand = st.sidebar.checkbox("Only frames with my hand-drawn mask", value=False)
    if use_demo and demo_p.exists():
        fr = fr[fr.name.isin(pd.read_csv(demo_p).name)]
    if only_hand:
        fr = fr[fr.name.isin(hand_masks().index)]
    if fr.empty:
        st.warning("No frame matches these filters.")
        st.stop()
    k = st.sidebar.slider("Frame", 0, len(fr) - 1, 0) if len(fr) > 1 else 0
    name = fr.iloc[k]["name"]
    img0 = cv2.imread(str(SUB / "raw" / "test" / "images" / f"{name}.jpg"))
    gts = gt_boxes(name, img0.shape)
    st.sidebar.caption(f"{name}  |  time of day: {fr.iloc[k]['tod']}  |  {len(gts)} true box(es)")
    fold = game
    if name in hand_masks().index:
        hand = cv2.imread(str(DATA / "masks" / f"{name}.png"), 0)
else:
    up = st.sidebar.file_uploader("Frame (png / jpg)", ["png", "jpg", "jpeg"])
    if up is None:
        st.info("Upload a frame in the sidebar, or switch to a sample test frame.")
        st.stop()
    img0 = cv2.imdecode(np.frombuffer(up.read(), np.uint8), cv2.IMREAD_COLOR)
    img0 = cv2.resize(img0, (IMGSZ, round(IMGSZ * img0.shape[0] / img0.shape[1])), interpolation=cv2.INTER_AREA)
    fold = st.sidebar.selectbox("Pretend this game is unseen: use the model that left out", GAMES, format_func=GN.get)
conf = st.sidebar.slider("Confidence threshold", 0.05, 0.9, 0.25, 0.05)
st.sidebar.caption(f"Held-out model for this frame: trained on the three games other than {GN[fold]}. Seen model: trained on all four. Seed 42, 20 epochs.")

st.title("Do classical preprocessing steps help game-character detection generalise to unseen games?")
st.caption("Green = true box, red = detection with confidence. Still images only.")
tabs = st.tabs(["1. Four conditions", "2. Seen vs held-out game", "3. Segmentation in the box", "4. Results", "5. Failure frames"])

# ---------------------------------------------------------------- tab 1
with tabs[0]:
    st.subheader(f"Held-out model (never saw {GN[fold]}), four preprocessing conditions")
    cols = st.columns(4)
    for col, c in zip(cols, CONDITIONS):
        im = condition(img0, c, fold)
        pr = detect(im, f"ex_{fold}", c, conf)
        col.image(draw(im, pr, gts), caption=f"{CN[c]}: {len(pr)} detection(s)" + (f", {match(pr, gts)}/{len(gts)} true found" if gts is not None else ""), width='stretch')
    st.caption("Each condition uses its own model, trained on the same preprocessing. Grayscale was the only step that reduced the mean drop in the paper.")

# ---------------------------------------------------------------- tab 2
with tabs[1]:
    c = st.selectbox("Condition", CONDITIONS, format_func=CN.get, key="c2")
    a, b = st.columns(2)
    im_seen, im_out = condition(img0, c, "all"), condition(img0, c, fold)
    p_seen, p_out = detect(im_seen, "all", c, conf), detect(im_out, f"ex_{fold}", c, conf)
    a.image(draw(im_seen, p_seen, gts), caption=f"Seen model (trained on all four games): {len(p_seen)} detection(s)" + (f", {match(p_seen, gts)}/{len(gts)} found" if gts is not None else ""), width='stretch')
    b.image(draw(im_out, p_out, gts), caption=f"Held-out model (never saw {GN[fold]}): {len(p_out)} detection(s)" + (f", {match(p_out, gts)}/{len(gts)} found" if gts is not None else ""), width='stretch')
    pg = pd.read_csv(RESULTS / "drops_by_game.csv", index_col=[0, 1]).loc[(c, fold)]
    st.markdown(f"**Whole test set, {GN[fold]}, {CN[c]}:** seen mAP@0.5 **{pg.in50:.3f}**, held-out **{pg.ho50:.3f}**, drop **{pg.drop50:.3f}** (mean of 2 seeds). One frame is an anecdote; the numbers are over 300 frames.")

# ---------------------------------------------------------------- tab 3
with tabs[2]:
    c3 = st.selectbox("Condition applied before segmenting", CONDITIONS, format_func=CN.get, key="c3")
    im3 = condition(img0, c3, fold)
    dets = detect(condition(img0, "raw", fold), f"ex_{fold}", "raw", conf)
    opts = [f"Detected box {i + 1} (conf {d[1]:.2f})" for i, d in enumerate(dets)] + ([f"True box {i + 1}" for i in range(len(gts))] if gts else []) + ["Draw a box"]
    pick = st.selectbox("Box", opts)
    H, W = im3.shape[:2]
    if pick.startswith("Detected"):
        box = dets[int(pick.split()[2]) - 1][0]
    elif pick.startswith("True"):
        box = gts[int(pick.split()[2]) - 1]
    else:
        x = st.slider("x range", 0, W, (W // 3, 2 * W // 3)); y = st.slider("y range", 0, H, (H // 4, 3 * H // 4))
        box = [x[0], y[0], x[1], y[1]]
    box = [max(box[0], 0), max(box[1], 0), min(box[2], W), min(box[3], H)]
    if box[2] - box[0] < 8 or box[3] - box[1] < 8:
        st.warning("Box too small.")
    else:
        cols = st.columns(4)
        shown = [("Image + box", None)] + [(m, m) for m in ("box", "otsu", "grabcut")]
        for col, (title, m) in zip(cols, shown):
            o = im3.copy()
            if m is None:
                cv2.rectangle(o, tuple(box[:2]), tuple(box[2:]), PRED_COL, 2)
                col.image(cv2.cvtColor(o, cv2.COLOR_BGR2RGB), caption=title, width='stretch')
                continue
            mask = seg.clean(seg.METHODS[m](im3, box)) if m != "box" else seg.METHODS[m](im3, box)
            o[mask > 0] = (0.5 * o[mask > 0] + 0.5 * np.array([0, 255, 0])).astype(np.uint8)
            cap = {"box": "Whole box", "otsu": "Otsu", "grabcut": "GrabCut"}[m]
            if hand is not None:
                iou, dice = seg.iou_dice(mask, hand)
                cap += f": IoU {iou:.2f}, Dice {dice:.2f}"
            col.image(cv2.cvtColor(o, cv2.COLOR_BGR2RGB), caption=cap, width='stretch')
        st.caption("Green = predicted mask." + (" IoU and Dice are against my hand-drawn mask for this frame (it covers one character, so use the true box)." if hand is not None else " This frame has no hand-drawn mask, so no score."))
        st.caption("Paper result: Otsu (0.470 IoU) barely beats the whole box (0.458) and GrabCut is worse; preprocessing does not help segmentation.")

# ---------------------------------------------------------------- tab 4
with tabs[3]:
    cond_t = pd.read_csv(RESULTS / "drops_by_condition.csv", index_col=0).loc[CONDITIONS]
    pair = pd.read_csv(RESULTS / "paired_vs_raw.csv", index_col=0)
    verdicts = [l for l in (RESULTS / "headline_numbers.md").read_text(encoding="utf-8").splitlines() if l.startswith(("H1", "H2", "H3"))]
    st.subheader("Verdicts")
    for v in verdicts:
        st.write("- " + v)
    c1, c2 = st.columns([1.1, 1])
    c1.image(str(ROOT / "figures" / "fig_drop.png"), width='stretch')
    c2.image(str(ROOT / "figures" / "fig_in_vs_heldout.png"), width='stretch')
    st.dataframe(cond_t.rename(index=CN))
    st.dataframe(pair.rename(index=CN))
    d1, d2 = st.columns(2)
    d1.image(str(ROOT / "figures" / "fig_segmentation.png"), width='stretch')
    d2.image(str(ROOT / "figures" / "fig_valorant.png"), width='stretch')

# ---------------------------------------------------------------- tab 5
with tabs[4]:
    st.image(str(ROOT / "figures" / "fig_failures_detection.png"), caption="Worst held-out detections (raw, seed 42): green = truth, red = prediction.", width='stretch')
    st.image(str(ROOT / "figures" / "fig_failures_segmentation.png"), caption="Worst Otsu masks: green = my mask, red = Otsu.", width='stretch')
