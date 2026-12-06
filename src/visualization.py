import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

FIGURES_DIR = Path(__file__).parent.parent / "figures"

def table_visualization(df: pd.DataFrame, bins: int = 50) -> None:
    """Save a density histogram of each numeric column in figures/<name>/."""
    out_dir = FIGURES_DIR / time.time()
    out_dir.mkdir(parents=True, exist_ok=True)

    for col in df.columns:
        values = df[col]
        if values.map(lambda v: isinstance(v, (list, np.ndarray))).any():  # *_agg list columns
            values = pd.Series(np.concatenate(values.map(np.ravel).to_numpy()))
        values = pd.to_numeric(values, errors="coerce").dropna()
        if values.empty:  # text columns like label
            continue

        fig, ax = plt.subplots()
        ax.hist(values, bins=bins, density=True)
        ax.set(title=col, xlabel=col, ylabel="density")
        fig.savefig(out_dir / f"{col}.png", dpi=150, bbox_inches="tight")
        plt.close(fig)