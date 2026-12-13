# --- Colab setup (does nothing when running locally) ---------------------------------
# 1. VS Code Explorer: right-click colab_bundle.zip > "Upload to Colab"
# 2. Run this cell, then the rest of the notebook
import importlib
import os
import subprocess
import sys
from pathlib import Path

IN_COLAB = "COLAB_RELEASE_TAG" in os.environ
if IN_COLAB:
    ROOT = Path("/content/project3")
    bundle = next(iter([*Path("/content").glob("colab_bundle.zip"), *Path("/content").glob("*/colab_bundle.zip")]), None)
    if bundle:   # always unpack the uploaded bundle, so a new processing.py replaces the old one
        subprocess.run(["unzip", "-q", "-o", str(bundle), "-d", str(ROOT)], check=True)
    assert (ROOT / "src" / "processing.py").exists(), "upload colab_bundle.zip first (right-click > Upload to Colab)"
    (ROOT / "artifacts").mkdir(exist_ok=True)
    os.chdir(ROOT / "src")                  # so relative paths like ../artifacts work as locally
    sys.path.insert(0, str(ROOT / "src"))   # so `import processing` works

    # same versions as the local dev env, so the saved model loads in make_submission_xgboost.py
    subprocess.run([sys.executable, "-m", "pip", "install", "-q",
                    "xgboost==2.1.4", "optuna==4.2.1", "scikit-learn==1.6.1"], check=True)

for m in ["numpy", "pandas", "sklearn", "xgboost", "optuna", "plotly", "seaborn"]:
    print(f"{m:10s}", importlib.import_module(m).__version__)

import processing

missing = [f for f in ["X.csv", "groups.csv", "X_train.csv", "groups_train.csv", "X_test.csv", "groups_test.csv",
                    "te_src.pkl", "links.csv"]
        if not (processing.DATA_DIR / f).exists()]
assert not missing, f"missing in {processing.DATA_DIR}: {missing}"
assert hasattr(processing, "link_features"), "old processing.py loaded: restart the session and run this cell again"
print("ready, data in", processing.DATA_DIR)





















# download model from Colab
import json
import shutil

from google.colab import drive

# numpy-independent copy: Colab has numpy 2.4.6, your local env has 1.26.4
final_xgb.save_model("../artifacts/xgb_final.json")
with open("../artifacts/xgb_final_meta.json", "w") as f:
    json.dump({"classes": encoder.classes_.tolist(), "cv_accuracy": float(scores.mean())}, f)

drive.mount("/content/drive")
dest = Path("/content/drive/MyDrive/project3_artifacts")
dest.mkdir(parents=True, exist_ok=True)
for name in ["xgb_final.joblib", "xgb_final.json", "xgb_final_meta.json"]:
    shutil.copy(Path("../artifacts") / name, dest / name)
    print(f"{name:22s} {(dest / name).stat().st_size / 1e6:6.1f} MB -> My Drive/project3_artifacts/")
drive.flush_and_unmount()


# zip for Colab
"""Pack what training.ipynb needs on Colab into colab_bundle.zip (keeps the src/ + data/ layout)."""
import zipfile
from pathlib import Path

ROOT = Path.cwd().parent   # notebook runs in src/, the project root is one level up
FILES = ["src/processing.py"] + [f"data/{n}" for n in [
    "X.csv", "y.csv", "groups.csv",
    "X_train.csv", "y_train.csv", "groups_train.csv",
    "X_test.csv", "y_test.csv", "groups_test.csv",
    "te_src.pkl", "links.csv",
]]

missing = [f for f in FILES if not (ROOT / f).exists()]
assert not missing, f"missing files: {missing}"

bundle = ROOT / "colab_bundle.zip"
with zipfile.ZipFile(bundle, "w", zipfile.ZIP_DEFLATED, compresslevel=6) as z:
    for f in FILES:
        z.write(ROOT / f, f)   # same relative path inside the zip
print(f"{bundle.name}: {bundle.stat().st_size / 1e6:.0f} MB, {len(FILES)} files")