"""Recover the game of each frame (the Kaggle export has no game label).

ResNet18 features -> PCA(50) -> KMeans(12). The 12 clusters were mapped to games by
eye on a labelled montage (HUD and art style are unambiguous); see CLUSTER_TO_GAME.
Output: data/games.csv (path, game, group, uid, tod).
"""
import json, re, sys
from pathlib import Path
import numpy as np, pandas as pd, torch, torchvision
from PIL import Image
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
sys.path.insert(0, str(Path(__file__).parent))
from config import DATA, RAW, SEED

CLUSTER_TO_GAME = {0: "marvel", 3: "marvel", 1: "apex", 9: "apex", 4: "rust", 5: "rust",
                   11: "rust", 8: "rust", 2: "cs2", 6: "cs2", 7: "cs2", 10: "cs2"}


def features(files):
    cache = DATA / "feats.npy"
    if cache.exists():
        return np.load(cache)
    m = torchvision.models.resnet18(weights=torchvision.models.ResNet18_Weights.DEFAULT).cuda().eval()
    m.fc = torch.nn.Identity()
    mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1).cuda()
    std = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1).cuda()
    out = []
    with torch.no_grad():
        for i in range(0, len(files), 64):
            b = [np.asarray(Image.open(f).convert("RGB").resize((320, 180))) for f in files[i:i + 64]]
            x = torch.from_numpy(np.stack(b)).permute(0, 3, 1, 2).float().cuda() / 255
            out.append(m((x - mean) / std).cpu().numpy())
    F = np.concatenate(out)
    np.save(cache, F)
    return F


def meta(path):
    stem = Path(path).name.split(".rf.")[0]
    uid = int(re.match(r"(\d+)_", stem).group(1))
    g = re.sub(r"_jpg$", "", re.sub(r"^\d+_", "", stem))
    g = re.sub(r"_?\d+$", "", g)                      # drop frame index -> video key
    tod = "night" if "night" in stem.lower() else "day" if "day" in stem.lower() else "unk"
    return uid, g, tod


def main():
    files = sorted(str(p).replace("\\", "/") for p in (RAW / "ingame").glob("*/images/*.jpg"))
    X = PCA(50, random_state=SEED).fit_transform(features(files))
    lab = KMeans(12, n_init=10, random_state=SEED).fit_predict(X)
    rows = []
    for f, l in zip(files, lab):
        uid, grp, tod = meta(f)
        rows.append(dict(path=f, game=CLUSTER_TO_GAME[int(l)], cluster=int(l), group=grp, uid=uid, tod=tod))
    df = pd.DataFrame(rows)
    df.to_csv(DATA / "games.csv", index=False)
    print(df.game.value_counts().to_string())


if __name__ == "__main__":
    main()
