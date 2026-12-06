"""
Project 3 - Vessel type classification
Starter code: download the data, compute two very simple features per track,
train a 1-nearest-neighbour classifier, and write a valid submission file

Usage:
    python starter_code.py

Requirements: scikit-learn, pandas
"""
import os

import joblib
import pandas as pd

from processing import (
    aggregate_tracks,
    calc_timeseries_stats,
    fill_dimensions,
    interpolate_timeseries,
    replace_nan_with_zero,
)

ROOT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
DATA_DIR = os.path.join(ROOT_DIR, "data")
# MODEL_PATH = os.path.join(ROOT_DIR, "artifacts", "best_rf.joblib")
MODEL_PATH = os.path.join(ROOT_DIR, "artifacts", "xgb.joblib")

# ----------------------------------------------------------------------------
# Data
# ----------------------------------------------------------------------------

def load_data(data_dir=DATA_DIR):
    """Return the learning data and the test data.
    
    All files in the archive ("data.zip") are expected to be present in the
    DATA_DIR directory.
    """
    def read(name, **kw):
        return pd.read_csv(os.path.join(data_dir, name), **kw)
    train_tracks = read("train_tracks.csv")
    train_static = read("train_static.csv", index_col="track_id")
    train_labels = read("train_labels.csv", index_col="track_id")
    test_tracks = read("test_tracks.csv")
    test_static = read("test_static.csv", index_col="track_id")
    return train_tracks, train_static, train_labels, test_tracks, test_static


def compute_features(tracks, static):
    """Turn each track (a variable number of rows) into a fixed-size feature vector.

    This naive version only uses two features: the mean speed over ground, computed from
    the track, and the length of the ship.
    """
    df = aggregate_tracks(tracks).merge(static[["length", "width"]], left_on="track_id", right_index=True, how="left")
    df = fill_dimensions(df)
    for col in ["sog_agg", "cog_agg", "heading_agg"]:
        df[col] = df[col].apply(replace_nan_with_zero)
    df = interpolate_timeseries(df, n=100)
    df = calc_timeseries_stats(df, ["t_interp", "lon_interp", "lat_interp", "sog_interp", "cog_interp"])
    X = df.set_index("track_id").select_dtypes("number")
    return X


def write_submission(track_ids, predictions, probabilities, classes, estimated_score, path="submission.csv"):
    """Write a submission file in the expected format.

    Columns: Id, Predicted, then one column P_<class> per class with the predicted probabilities.
    The second line contains your estimation of the accuracy of your model on the test set.
    """
    sub = pd.DataFrame({"Id": track_ids, "Predicted": predictions})
    for k, c in enumerate(classes):
        sub[f"P_{c}"] = probabilities[:, k]
    with open(path, "w") as f:
        f.write(",".join(sub.columns) + "\n")
        f.write(f"Estimated,{estimated_score}" + ",0" * len(classes) + "\n")
        sub.to_csv(f, index=False, header=False)
    print(f"Submission written to '{path}' ({len(sub)} tracks).")


# ----------------------------------------------------------------------------
if __name__ == "__main__":

    train_tracks, train_static, train_labels, test_tracks, test_static = load_data()
    print(f"Learning set: {train_labels.shape[0]} tracks, {len(train_tracks)} positions")
    print(f"Test set:     {test_tracks.track_id.nunique()} tracks, {len(test_tracks)} positions")

    # estimated_accuracy = 0.8324819668593421 # staging.ipynb
    # model = joblib.load(MODEL_PATH)
    # X_test = compute_features(test_tracks, test_static)[model.feature_names_in_]
    # write_submission(X_test.index, model.predict(X_test), model.predict_proba(X_test), classes=model.classes_, estimated_score=estimated_accuracy)

    estimated_accuracy = 0.7640089660403611
    artifact = joblib.load(MODEL_PATH)
    model, encoder = artifact["model"], artifact["encoder"]

    X_test = compute_features(test_tracks, test_static)[model.get_booster().feature_names]
    predictions = encoder.inverse_transform(model.predict(X_test))

    write_submission(X_test.index, predictions, model.predict_proba(X_test), classes=encoder.classes_, estimated_score=estimated_accuracy)