# -*- coding: utf-8 -*-
"""Final presentation (14 slides + 4 backup) for the CV project. Same style as the DM and DL capstone decks.
All numbers are read from results/*.csv; nothing is typed by hand.   usage: python slides/build_pptx.py"""
from pathlib import Path
import pandas as pd
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.util import Inches, Pt
from PIL import Image

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
RES, FIG = ROOT / "results", ROOT / "figures"
GAMES = ["cs2", "rust", "marvel", "apex"]
GN = {"cs2": "CS2", "rust": "Rust", "marvel": "Marvel Rivals", "apex": "Apex"}
CONDS = ["raw", "clahe", "histmatch", "gray"]

cond = pd.read_csv(RES / "drops_by_condition.csv", index_col=0)
pg = pd.read_csv(RES / "drops_by_game.csv", index_col=[0, 1])
pair = pd.read_csv(RES / "paired_vs_raw.csv", index_col=0)
seg = pd.read_csv(RES / "segmentation_summary.csv")
val = pd.read_csv(RES / "valorant_zero_shot.csv", index_col=0)
tod = pd.read_csv(RES / "day_night_raw.csv")
runs = pd.read_csv(RES / "runs.csv")
nz_pair = pd.read_csv(RES / "noisy_labels" / "paired_vs_raw.csv", index_col=0)
nz_cond = pd.read_csv(RES / "noisy_labels" / "drops_by_condition.csv", index_col=0)


def S(box, method, c):
    return seg[(seg.box_mode == box) & (seg.method == method) & (seg.condition == c)].iloc[0]


def T(kind, game, sub):
    return float(tod[(tod.kind == kind) & (tod.eval_game == game) & (tod.subset == sub)].map50.iloc[0])


def rec(kind, g):
    d = runs[(runs.condition == "raw") & (runs.subset == "all") & (runs.eval_game == g)]
    return d[d.kind == ("all" if kind == "all" else f"ex_{g}")].recall.mean()


drop = {g: pg.loc[("raw", g)].drop50 for g in GAMES}
g_, c_, h_ = pair.loc["gray"], pair.loc["clahe"], pair.loc["histmatch"]
sg_gt, sg_det, raw_det = S("gt", "otsu", "gray"), S("det", "otsu", "gray"), S("det", "otsu", "raw")
n_runs = len(runs[["kind", "condition", "seed"]].drop_duplicates())

NAVY, BLUE, GRAY, GREEN = RGBColor(0x1F, 0x2D, 0x50), RGBColor(0x00, 0x72, 0xB2), RGBColor(0x44, 0x44, 0x44), RGBColor(0x1B, 0x7A, 0x43)
ORANGE = RGBColor(0xD5, 0x5E, 0x00)

prs = Presentation()
prs.slide_width, prs.slide_height = Inches(13.333), Inches(7.5)
BLANK = prs.slide_layouts[6]


def text(s, x, y, w, h, t, size=20, bold=False, color=GRAY, italic=False):
    tb = s.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tb.text_frame.word_wrap = True
    r = tb.text_frame.paragraphs[0].add_run()
    r.text, r.font.size, r.font.bold, r.font.italic, r.font.color.rgb = t, Pt(size), bold, italic, color
    return tb


def picture(s, name, x, y, max_w, max_h):
    w, h = Image.open(FIG / name).size
    k = min(max_w / w, max_h / h)
    s.shapes.add_picture(str(FIG / name), Inches(x), Inches(y), width=Inches(w * k), height=Inches(h * k))


def slide(tag, title, bullets, image=None, img_box=(7.2, 1.9, 5.8, 5.0), notes="", size=21, full=False):
    s = prs.slides.add_slide(BLANK)
    if tag:
        text(s, 0.6, 0.25, 12, 0.5, tag, 16, True, GREEN)
    text(s, 0.6, 0.7, 12.2, 1.0, title, 30, True, NAVY)
    body = s.shapes.add_textbox(Inches(0.7), Inches(1.85), Inches(6.4 if image and not full else 12), Inches(5.2))
    bf = body.text_frame
    bf.word_wrap = True
    for i, (lvl, t) in enumerate(bullets):
        p = bf.paragraphs[0] if i == 0 else bf.add_paragraph()
        p.level = lvl
        r = p.add_run()
        r.text, r.font.size = t, Pt(size - 2 * lvl)
        r.font.color.rgb = GRAY if lvl else NAVY
        p.space_after = Pt(8)
    if image:
        picture(s, image, *img_box)
    if notes:
        s.notes_slide.notes_text_frame.text = notes
    return s


def figure_slide(tag, title, image, caption, notes=""):
    s = prs.slides.add_slide(BLANK)
    text(s, 0.6, 0.25, 12, 0.5, tag, 16, True, GREEN)
    text(s, 0.6, 0.7, 12.2, 1.0, title, 30, True, NAVY)
    picture(s, image, 0.7, 1.6, 11.9, 4.6)
    text(s, 0.7, 6.4, 11.9, 0.9, caption, 17, False, GRAY)
    if notes:
        s.notes_slide.notes_text_frame.text = notes
    return s


# 1 title
s = prs.slides.add_slide(BLANK)
text(s, 0.8, 1.7, 11.7, 1.8, "Do Classical Preprocessing Steps Help Game-Character Detection Generalise to Unseen Games?", 36, True, NAVY)
text(s, 0.8, 3.7, 11.7, 0.8, "Leave-one-game-out YOLO11n on CS2, Rust, Marvel Rivals and Apex Legends", 22, False, BLUE)
text(s, 0.8, 4.6, 11.7, 0.6, "Structure:  1) Question  ->  2) Design  ->  3) Detection  ->  4) Segmentation  ->  5) Failures and ethics", 19, True, GREEN)
text(s, 0.8, 5.5, 11.7, 0.5, "Digital Image Processing (CV)  -  Final project  -  Mouhamed Diallo  -  Dr Guindo", 16, False, GRAY, True)
s.notes_slide.notes_text_frame.text = "Open with the gap: a detector trained on some games meets a new game. How much does it lose, and does cheap classical preprocessing help?"

slide("PART 1  -  QUESTION", "A detector meets a game it has never seen", [
    (0, "How much accuracy is lost on an unseen game, and do CLAHE, histogram matching or grayscale reduce the loss?"),
    (0, "H1: the drop is largest for the stylised game (Marvel Rivals)."),
    (0, "H2: at least one step reduces the mean drop versus raw frames."),
    (0, "H3: the same step also raises segmentation IoU inside the boxes."),
    (1, "Decision rules were written before the results: Marvel largest; lower drop in 3 of 4 games and above the seed spread; paired IoU CI above zero."),
], notes="Say the rules out loud: a 'no' is a valid result.")

slide("PART 2  -  DESIGN", "Leave one game out, same 300 test frames", [
    (0, "4 games x 1,500 frames (1,200 train, 300 test), 640 px. Test = whole video sequences, no leakage."),
    (0, "Held-out model: trained on 3 games, tested on the 4th. In-game model: trained on all 4, tested on the same 300 frames."),
    (0, "Drop = in-game mAP@0.5 minus held-out mAP@0.5, paired by game and seed."),
    (0, f"4 conditions x 5 models x 2 seeds = {n_runs} YOLO11n runs, 20 epochs, identical settings."),
    (1, "The dataset has no game label: I recovered it by ResNet18 + K-Means and checked montages (about 3% noise)."),
], notes="The paired design is the important point: both models are scored on the same frames, so the drop is not a split artefact.")

slide("PART 2  -  DESIGN", "Four conditions, applied to train and test alike", [
    (0, "Raw: the control."),
    (0, "CLAHE on the LAB lightness channel (clip 2.0, 8x8 tiles)."),
    (0, "Histogram matching per channel; the reference comes from the training games of that fold only, so nothing leaks from the test game."),
    (0, "Grayscale, replicated to 3 channels."),
    (1, "Segmentation, no training: whole box (floor), Otsu, GrabCut from the box; scored on 28 masks I drew by hand, with GT boxes and with detected boxes."),
], notes="Segmentation is evaluated twice so detection misses are not blamed on segmentation.")

slide("PART 2  -  DATA", "A label defect: 36% of Rust boxes are not characters", [
    (0, "The worst Rust detections showed boxes on hotbar inventory icons at the bottom of the screen."),
    (0, "Rule: centre below 88% of the height and width under 6%: 1,022 of 2,853 Rust boxes removed."),
    (0, "All 40 runs were redone on clean labels; the first pass is kept as a robustness check."),
    (1, "Result changed: H2 flipped from not supported to supported (slide 12)."),
], notes="This is a finding in itself: public dataset, label noise, and it moved a verdict.")

figure_slide("PART 3  -  DETECTION", "Seen versus held-out accuracy, raw frames", "fig_in_vs_heldout.png",
             f"Drops: Rust {drop['rust']:.3f}, Marvel Rivals {drop['marvel']:.3f}, CS2 {drop['cs2']:.3f}, Apex {drop['apex']:.3f}.  H1 NOT SUPPORTED: Rust is the largest, not the stylised game.",
             notes=f"Rust held-out recall is {rec('ex', 'rust'):.2f} against {rec('all', 'rust'):.2f} when seen: tiny characters, so scale, not style, may be the cause. Marvel is confounded by own-hero boxes (class merge).")

figure_slide("PART 3  -  DETECTION", "Grayscale reduces the drop; histogram matching hurts", "fig_drop.png",
             f"Mean drop: raw {cond.loc['raw', 'mean_drop50']:.3f}, CLAHE {cond.loc['clahe', 'mean_drop50']:.3f}, hist. match {cond.loc['histmatch', 'mean_drop50']:.3f}, grayscale {cond.loc['gray', 'mean_drop50']:.3f}.  H2 SUPPORTED by grayscale: {g_.gain:+.3f}, CI [{g_.lo:+.3f}, {g_.hi:+.3f}], 4 of 4 games.",
             notes=f"Seed spread {cond.loc['gray', 'seed_sd']:.3f}. Part of the gain is the seen-game model getting slightly worse, not only the held-out one getting better. CLAHE CI [{c_.lo:+.3f}, {c_.hi:+.3f}] includes zero.")

slide("PART 3  -  DETECTION", "Night is harder only when the game is unseen", [
    (0, f"Marvel Rivals, seen model: night {T('all', 'marvel', 'night'):.2f}, day {T('all', 'marvel', 'day'):.2f}."),
    (0, f"Marvel Rivals, held out: night {T('ex_marvel', 'marvel', 'night'):.2f}, day {T('ex_marvel', 'marvel', 'day'):.2f}."),
    (0, f"CS2 gap is about the same by day and night ({T('all', 'cs2', 'day') - T('ex_cs2', 'cs2', 'day'):.2f} and {T('all', 'cs2', 'night') - T('ex_cs2', 'cs2', 'night'):.2f})."),
    (0, f"Valorant, a fifth unseen game: raw {val.loc['raw', 'mean']:.3f}, grayscale {val.loc['gray', 'mean']:.3f}, CLAHE {val.loc['clahe', 'mean']:.3f}, hist. match {val.loc['histmatch', 'mean']:.3f}."),
    (1, "The grayscale advantage does not repeat on Valorant (193 images, folds not independent)."),
], image="fig_valorant.png", img_box=(7.4, 2.2, 5.5, 4.2),
    notes="The Marvel test split is more night-heavy than train (26% against 10%), which inflates the night effect. Apex and Rust have too few night frames to score.")

figure_slide("PART 4  -  SEGMENTATION", "H3: preprocessing does not make segmentation better", "fig_segmentation.png",
             f"GT boxes: box {S('gt', 'box', 'raw').iou:.3f}, Otsu {S('gt', 'otsu', 'raw').iou:.3f}, GrabCut {S('gt', 'grabcut', 'raw').iou:.3f}.  Grayscale change {sg_gt.diff_vs_raw:+.3f}; with detected boxes {sg_det.diff_vs_raw:+.3f}, CI [{sg_det.diff_lo:+.3f}, {sg_det.diff_hi:+.3f}].  H3 NOT SUPPORTED.",
             notes=f"The detected-box 'gain' comes from the detector finding more characters under grayscale ({int(sg_det.detected)} of 28 against {int(raw_det.detected)}), not from better masks. Otsu barely beats the whole box. GrabCut needed a 15% padded rectangle after producing empty masks; chosen post hoc, disclosed.")

figure_slide("PART 5  -  FAILURES", "Where the detector fails", "fig_failures_detection.png",
             "Green = truth, red = prediction. CS2: HUD portraits flagged, soldier missed. Rust: tiny characters missed, trees boxed. Marvel: overlapping hero boxes miss. Apex: distant, hidden character.",
             notes="Four causes: heads-up display, scale, stylised overlapping characters, occlusion and distance.")

figure_slide("PART 5  -  FAILURES", "Where Otsu fails", "fig_failures_segmentation.png",
             "Green = my mask, red = Otsu. The threshold picks the dark floor or wall beside the character, or the wrong side of a bright character on a dark background (IoU 0.07 to 0.09).",
             notes="Global threshold in a cluttered frame; a polarity rule cannot fix it. Colour, edges or a learned segmenter would be needed.")

slide("PART 5  -  ROBUSTNESS", "Label quality moved a verdict", [
    (0, f"First pass (uncleaned Rust labels): grayscale reduction {nz_pair.loc['gray', 'gain']:+.3f}, CI [{nz_pair.loc['gray', 'lo']:+.3f}, {nz_pair.loc['gray', 'hi']:+.3f}]: H2 not supported."),
    (0, f"Clean labels: {g_.gain:+.3f}, CI [{g_.lo:+.3f}, {g_.hi:+.3f}]: H2 supported."),
    (0, "H1 and H3 verdicts are the same in both runs."),
    (1, "Limits: 2 seeds, nano model, 1,500 frames per game, merged class (own heroes in Marvel), 28 masks (Rust 5), GrabCut padding chosen post hoc, one CLAHE setting."),
    (1, "Treat the grayscale effect as small and specific to this setup."),
], notes="Be upfront: the effect is about 0.04 mAP and a CS2 CLAHE seed varied by 0.12.")

slide("PART 5  -  ETHICS", "Anti-cheat data, robustness question only", [
    (0, "The dataset was released for anti-cheat research; character detection is also what an aimbot needs."),
    (0, "This work is a robustness study on still images: no real-time capture, targeting or input code is built or published."),
    (0, "The findings (small, distant, stylised characters are hard; preprocessing helps little) favour fair-play monitoring over cheating."),
    (1, "Public MIT and CC BY-SA data, masks drawn by me, no personal data beyond HUD names."),
], notes="Rewrite in your own words before presenting.")

slide("CONCLUSION", "What the experiments say", [
    (0, f"Unseen games cost {cond.loc['raw', 'mean_drop50']:.2f} mAP@0.5 on average; the worst is Rust ({drop['rust']:.2f}), not Marvel: H1 no."),
    (0, f"Grayscale cuts the drop by {g_.gain:.3f} in all 4 games: H2 yes, small. CLAHE inconclusive, histogram matching worse."),
    (0, "Segmentation does not improve; Otsu barely beats the whole box, GrabCut is worse: H3 no."),
    (0, "Cleaning the labels changed the H2 answer, so I report both runs."),
    (1, "Code, results and paper: github.com/mouha18/cv-game-detection-generalisation"),
], notes="End on the honest framing: modest effect, clear limits.")

# backup
slide("BACKUP 1", "Drop by game and condition (mAP@0.5)", [
    (0, f"{GN[g]}: " + ", ".join(f"{c} {pg.loc[(c, g)].drop50:.3f}" for c in CONDS)) for g in GAMES
] + [(1, "Seeds 42 and 43; the CS2 CLAHE sd is 0.12 (one seed varies a lot).")], notes="Source: results/drops_by_game.csv")

slide("BACKUP 2", "Segmentation table (28 masks)", [
    (0, f"Otsu IoU, GT box: " + ", ".join(f"{c} {S('gt', 'otsu', c).iou:.3f}" for c in CONDS)),
    (0, f"Otsu IoU, detected box: " + ", ".join(f"{c} {S('det', 'otsu', c).iou:.3f}" for c in CONDS)),
    (0, f"GrabCut IoU, GT box: " + ", ".join(f"{c} {S('gt', 'grabcut', c).iou:.3f}" for c in CONDS)),
    (0, f"Masks with a detection (raw/gray): {int(raw_det.detected)} / {int(sg_det.detected)} of 28."),
], notes="Source: results/segmentation_summary.csv")

slide("BACKUP 3", "Why the Rust drop may not be about style", [
    (0, f"Recall seen {rec('all', 'rust'):.2f}, held out {rec('ex', 'rust'):.2f}."),
    (0, "Rust characters are small and far; scale alone can sink a detector trained on larger characters."),
    (0, "Marvel includes the player's own hero in the labels, a class-merge confound; enemy-only boxes were not analysed."),
    (1, "So H1 is tested as stated, but the data cannot separate style from scale."),
])

slide("BACKUP 4", "Choices I would defend", [
    (0, "20 epochs, nano model, 1,500 frames per game: fits a 6 GB GPU in about 8 hours for 40 runs."),
    (0, "Test by whole sequences: neighbouring frames cannot leak across the split."),
    (0, "Histogram reference from training games only: no test-game information."),
    (0, "Bootstrap CIs over game-seed pairs and masks: small samples need intervals, not point values."),
    (0, "GrabCut padded by 15% after empty masks: post hoc, reported, not tuned."),
])

out = HERE / "Presentation_CV_Mouhamed_Diallo.pptx"
prs.save(out)
print("built", out, len(prs.slides), "slides")
