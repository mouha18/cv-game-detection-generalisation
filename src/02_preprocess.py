"""Build the cached preprocessing conditions from data/subset/raw.

clahe      CLAHE on the L channel of LAB (clip 2.0, tile 8x8)
gray       grayscale replicated to 3 channels (pretrained weights expect 3)
histmatch  per-channel histogram matching to a reference CDF averaged over training frames.
           A separate reference is built for each leave-one-game-out fold from the three
           training games only (histmatch_ex_<game>); histmatch_all uses all four for the
           in-game run. Test frames use the reference of the fold they are evaluated in.
Every image set keeps the layout {train,test,valorant}/{images,labels} so YOLO finds labels.
"""
import sys, shutil
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import cv2, numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).parent))
from config import SUB, GAMES, SEED

N_REF = 100   # reference frames per game


def clahe(img, clip=2.0, tile=8):
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    lab[..., 0] = cv2.createCLAHE(clipLimit=clip, tileGridSize=(tile, tile)).apply(lab[..., 0])
    return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)


def gray(img):
    return cv2.cvtColor(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), cv2.COLOR_GRAY2BGR)


def cdf(ch):
    h = np.bincount(ch.ravel(), minlength=256).astype(np.float64)
    return np.cumsum(h) / h.sum()


def build_reference(paths):
    ref = np.zeros((3, 256))
    for p in paths:
        im = cv2.imread(str(p))
        for c in range(3):
            ref[c] += cdf(im[..., c])
    return ref / len(paths)


def hist_match(img, ref):
    out = np.empty_like(img)
    for c in range(3):
        lut = np.searchsorted(ref[c], cdf(img[..., c]), side="left").clip(0, 255).astype(np.uint8)
        out[..., c] = lut[img[..., c]]
    return out


def convert(name, fn):
    dst = SUB / name
    if dst.exists():
        shutil.rmtree(dst)
    jobs = []
    for split in ("train", "test", "valorant"):
        (dst / split / "images").mkdir(parents=True, exist_ok=True)
        shutil.copytree(SUB / "raw" / split / "labels", dst / split / "labels")
        jobs += [(p, dst / split / "images" / p.name) for p in (SUB / "raw" / split / "images").glob("*.jpg")]

    def work(j):
        cv2.imwrite(str(j[1]), fn(cv2.imread(str(j[0]))), [cv2.IMWRITE_JPEG_QUALITY, 95])
    with ThreadPoolExecutor(8) as ex:
        list(ex.map(work, jobs))
    print(name, len(jobs), "images")


def main():
    rng = np.random.default_rng(SEED)
    meta = pd.read_csv(SUB / "subset.csv")
    tr = meta[meta.split == "train"]
    ref_names = {g: sorted(rng.choice(tr[tr.game == g].name.values, N_REF, replace=False)) for g in GAMES}

    def ref_for(games):
        return build_reference([SUB / "raw" / "train" / "images" / f"{n}.jpg" for g in games for n in ref_names[g]])

    convert("clahe", clahe)
    convert("gray", gray)
    ref = ref_for(GAMES); convert("histmatch_all", lambda im: hist_match(im, ref))
    for g in GAMES:
        ref = ref_for([x for x in GAMES if x != g])
        convert(f"histmatch_ex_{g}", lambda im, r=ref: hist_match(im, r))


if __name__ == "__main__":
    main()
