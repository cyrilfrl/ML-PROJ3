"""
cd project3/src/submission
uv run make_submission_stack.py

(uv env defined by pyproject.toml, pinned to the Colab versions sk_stack.joblib was pickled with;
the imputers are read from artifacts/imputer_*.json, which load with any XGBoost version)
"""
import os
import sys
import warnings

import joblib
import pandas as pd

SRC_DIR = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, SRC_DIR)

from processing import (
    add_behaviour_features,
    add_circular_features,
    add_extra_features,
    add_more_features,
    add_ops_features,
    add_path_km,
    add_spatial_te,
    aggregate_tracks,
    calc_timeseries_stats,
    compute_dt,
    compute_turn_rates,
    dim_ratio,
    fill_dimensions,
    frac_below,
    impute_missing_timeseries,
    interpolate_timeseries,
    join_entity_features,
)

ROOT_DIR = os.path.join(SRC_DIR, "..")
DATA_DIR = os.path.join(ROOT_DIR, "data")
MODEL_PATH = os.path.join(ROOT_DIR, "artifacts", "sk_stack.joblib")
ESTIMATED_ACCURACY = 0.8266

TS_COLS = [
    "t_interp", "lon_interp", "lat_interp", "sog_interp", "cog_interp",
    "dt_interp", "heading_rate", "heading_acc", "cog_rate", "cog_acc",
]
EXPAND_COLS = ["t_agg", "lat_interp", "lon_interp", "sog_interp", "cog_interp"]


def load_data(data_dir=DATA_DIR):
    def read(name):
        return pd.read_csv(os.path.join(data_dir, name))
    return (read("train_tracks.csv"), read("train_static.csv"), read("train_labels.csv"),
            read("test_tracks.csv"), read("test_static.csv"))


def expand_lists(df, cols):
    parts = [pd.DataFrame(df[c].tolist(), index=df.index).add_prefix(f"{c}_") for c in cols]
    return pd.concat([df, *parts], axis=1)


def features_before_te(df):
    """data.ipynb: behaviour -> ops -> extra -> interpolation."""
    df = add_behaviour_features(df)
    df = add_ops_features(df)
    df = add_extra_features(df)
    return interpolate_timeseries(df, n=100)


def features_after_te(df):
    """data.ipynb: everything after the spatial target encoding."""
    df = compute_turn_rates(df)
    df = expand_lists(df, EXPAND_COLS)
    df = compute_dt(df)
    df = calc_timeseries_stats(df, TS_COLS)
    df = frac_below(df, ["sog_interp"], [1, 5, 10])
    df = dim_ratio(df)
    df = add_more_features(df)
    df = add_path_km(df)
    df = add_circular_features(df)
    return df.set_index("track_id").select_dtypes("number")


def write_submission(track_ids, predictions, probabilities, classes, estimated_score, path="submission.csv"):
    sub = pd.DataFrame({"Id": track_ids, "Predicted": predictions})
    for k, c in enumerate(classes):
        sub[f"P_{c}"] = probabilities[:, k]
    with open(path, "w") as f:
        f.write(",".join(sub.columns) + "\n")
        f.write(f"Estimated,{estimated_score}" + ",0" * len(classes) + "\n")
        sub.to_csv(f, index=False, header=False)
    print(f"Submission written to '{path}' ({len(sub)} tracks).")


if __name__ == "__main__":
    warnings.filterwarnings("ignore", category=RuntimeWarning)
    warnings.filterwarnings("ignore", category=pd.errors.PerformanceWarning)

    if ESTIMATED_ACCURACY is None:
        sys.exit("Set ESTIMATED_ACCURACY at the top of make_submission_stack.py before generating the submission.")
    if not os.path.exists(MODEL_PATH):
        sys.exit(f"Model not found at '{MODEL_PATH}': run the stacking cell of training.ipynb first.")

    train_tracks, train_static, train_labels, test_tracks, test_static = load_data()
    print(f"Learning set: {len(train_labels)} tracks, {len(train_tracks)} positions")
    print(f"Test set:     {test_tracks.track_id.nunique()} tracks, {len(test_tracks)} positions")

    artifact = joblib.load(MODEL_PATH)
    model, encoder = artifact["model"], artifact["encoder"]
    features = list(model.feature_names_in_)  # StackingClassifier was fit on the X DataFrame of training.ipynb
    # the XGBoost base model was trained on GPU; predict on CPU so the script runs anywhere without device warnings
    model.named_estimators_["xgb"].set_params(device="cpu")

    train_df = impute_missing_timeseries(join_entity_features(aggregate_tracks(train_tracks), train_static, train_labels))
    test_df = impute_missing_timeseries(aggregate_tracks(test_tracks).merge(test_static, on="track_id", how="left"))
    train_df, test_df = fill_dimensions(train_df, test_df)  # test filled with train-fitted KNN / means
    train_df, test_df = features_before_te(train_df), features_before_te(test_df)

    # out-of-fold encoding on train (as in data.ipynb), full-train encoding on test
    train_df, test_df = add_spatial_te(train_df, test_df)
    train_df, test_df = add_spatial_te(train_df, test_df, stopped=True)

    train_medians = features_after_te(train_df).reindex(columns=features).median()
    X_test = features_after_te(test_df).reindex(columns=features).fillna(train_medians)

    proba = model.predict_proba(X_test)
    predictions = encoder.inverse_transform(proba.argmax(axis=1))

    write_submission(X_test.index, predictions, proba, classes=encoder.classes_, estimated_score=ESTIMATED_ACCURACY)
