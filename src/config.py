import os
from pathlib import Path

SEED=42
label_colors = {
    "Cargo":        "tab:blue",
    "Tanker":       "tab:orange",
    "Passenger":    "tab:green",
    "Fishing":      "tab:red",
    "Recreational": "tab:purple",
    "Service":      "tab:brown",
}

PIPELINE_DIR = Path(__file__).resolve().parents[0]
DEFAULT_DATA_DIR = Path(os.environ.get("PIPELINE_DATA_DIR", PIPELINE_DIR.parent / "data"))