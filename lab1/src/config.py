from pathlib import Path
from datetime import datetime
import random
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "output"
OUT.mkdir(exist_ok=True)
SEED = 42
COLS = ["x1", "x2", "y"]
FEATURES = [f"x{i}" for i in range(1, 6)]
TASKS = {}
STAMP = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")


def set_seeds():
    random.seed(SEED)
    np.random.seed(SEED)
    np.set_printoptions(precision=5, linewidth=82, suppress=True)


def task(n, title, description):
    def register(func):
        TASKS[n] = (func, title, description)
        return func
    return register


def path(name, ext):
    return OUT / f"{name}_{STAMP}.{ext}"

