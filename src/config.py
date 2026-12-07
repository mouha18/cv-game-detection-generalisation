"""Shared paths, seeds and experiment constants."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
RAW = DATA / "raw"            # downloaded Kaggle archives, extracted
SUB = DATA / "subset"         # 640px subsample, one folder per condition
RESULTS = ROOT / "results"
RUNS = ROOT / "runs"

SEED = 42
SEEDS = [42, 43]
GAMES = ["cs2", "rust", "marvel", "apex"]
CONDITIONS = ["raw", "clahe", "histmatch", "gray"]
FRAMES_PER_GAME = 1500
IMGSZ = 640
EPOCHS = 20
BATCH = 16
MODEL = "yolo11n.pt"
