"""Apply the Rust HUD-box cleaning to label files that already exist (same result as re-running
01_prepare_data.py, without re-encoding the images). Touches every image set under data/subset."""
import sys
from pathlib import Path
import pandas as pd
sys.path.insert(0, str(Path(__file__).parent))
from config import SUB, is_hud_box

meta = pd.read_csv(SUB / "subset.csv")
rust = meta[meta.game == "rust"]
removed = kept = 0
for d in [p for p in SUB.iterdir() if p.is_dir()]:
    for r in rust.itertuples():
        f = d / r.split / "labels" / f"{r.name}.txt"
        if not f.exists():
            continue
        lines = [l for l in f.read_text().splitlines() if l.strip()]
        keep = [l for l in lines if not is_hud_box("rust", float(l.split()[2]), float(l.split()[3]))]
        if d.name == "raw":
            removed += len(lines) - len(keep); kept += len(keep)
        f.write_text("".join(l + "\n" for l in keep))
    for c in d.rglob("labels.cache"):
        c.unlink()
print(f"Rust boxes removed {removed}, kept {kept}")
