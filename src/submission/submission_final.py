"""Generate a submission using the final Stage 1 model saved by training.ipynb."""
import argparse
import sys
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

SRC_DIR = Path(__file__).resolve().parents[1]
ROOT_DIR = SRC_DIR.parent
sys.path.insert(0, str(SRC_DIR))

from processing import (  # noqa: E402
    add_behaviour_features,
    add_circular_features,
    add_extra_features,
    add_more_features,
    add_ops_features,
    add_path_km,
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

DATA_DIR = ROOT_DIR / "data"
MODEL_PATH = ROOT_DIR / "artifacts" / "stage1_nb.joblib"
OUTPUT_PATH = SRC_DIR / "submission" / "submission_final.csv"

TS_COLS = [
    "t_interp", "lon_interp", "lat_interp", "sog_interp", "cog_interp",
    "dt_interp", "heading_rate", "heading_acc", "cog_rate", "cog_acc",
]
EXPAND_COLS = ["t_agg", "lat_interp", "lon_interp", "sog_interp", "cog_interp"]


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--model", type=Path, default=MODEL_PATH)
    parser.add_argument("--output", type=Path, default=OUTPUT_PATH)
    return parser.parse_args()


def expand_lists(df, columns):
    expanded = [
        pd.DataFrame(df[column].tolist(), index=df.index).add_prefix(f"{column}_")
        for column in columns
    ]
    return pd.concat([df, *expanded], axis=1)


def features_before_te(df):
    df = add_behaviour_features(df)
    df = add_ops_features(df)
    df = add_extra_features(df)
    return interpolate_timeseries(df, n=100)


def features_after_te(df):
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


def make_cells(df):
    lengths = df["lat_interp"].map(len).to_numpy()
    track_ids = np.repeat(df["track_id"].to_numpy(), lengths)
    lat = np.concatenate([np.asarray(values, dtype=float) for values in df["lat_interp"]])
    lon = np.concatenate([np.asarray(values, dtype=float) for values in df["lon_interp"]])
    sog = np.concatenate([np.asarray(values, dtype=float) for values in df["sog_interp"]])
    cell_ids = (
        np.floor(lat / 0.1).astype(np.int64) * 10_000_000
        + np.floor(lon / 0.1).astype(np.int64)
    )
    points = pd.DataFrame({"track_id": track_ids, "cell": cell_ids})
    return {
        "geo_": points.drop_duplicates(ignore_index=True),
        "geo_stop_": points[sog < 1].drop_duplicates(ignore_index=True),
    }


def encode_test_geo(df, tables, classes, columns, medians):
    points_by_prefix = make_cells(df)
    encoded = pd.DataFrame(index=pd.Index(df["track_id"], name="track_id"))

    for prefix, points in points_by_prefix.items():
        part = (
            points.merge(tables[prefix], left_on="cell", right_index=True, how="left")
            .groupby("track_id")[classes]
            .mean()
            .add_prefix(prefix)
        )
        encoded = encoded.join(part)

    return encoded.reindex(columns=columns).fillna(medians)


def write_submission(path, track_ids, probabilities, classes, estimated_accuracy):
    predictions = np.asarray(classes)[probabilities.argmax(axis=1)]
    submission = pd.DataFrame({"Id": track_ids, "Predicted": predictions})
    for index, class_name in enumerate(classes):
        submission[f"P_{class_name}"] = probabilities[:, index]

    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as output:
        output.write(",".join(submission.columns) + "\n")
        output.write(
            f"Estimated,{estimated_accuracy:.4f}" + ",0" * len(classes) + "\n"
        )
        submission.to_csv(output, index=False, header=False)
    print(f"Submission written to {path} ({len(submission):,} tracks)")


def main():
    args = parse_args()
    warnings.filterwarnings("ignore", category=RuntimeWarning)
    warnings.filterwarnings("ignore", category=pd.errors.PerformanceWarning)

    if not args.model.exists():
        raise SystemExit(
            f"Model not found: {args.model}. Run the final model-training cell "
            "in training.ipynb first."
        )

    artifact = joblib.load(args.model)
    if artifact.get("stage2") is not None:
        raise SystemExit(
            "This script expects the final Stage 1-only model bundle "
            "(stage2=None) saved by training.ipynb."
        )

    train_tracks = pd.read_csv(args.data_dir / "train_tracks.csv")
    train_static = pd.read_csv(args.data_dir / "train_static.csv")
    train_labels = pd.read_csv(args.data_dir / "train_labels.csv")
    test_tracks = pd.read_csv(args.data_dir / "test_tracks.csv")
    test_static = pd.read_csv(args.data_dir / "test_static.csv")

    print(f"Training tracks: {train_labels['track_id'].nunique():,}")
    print(f"Test tracks: {test_tracks['track_id'].nunique():,}")

    train_df = impute_missing_timeseries(
        join_entity_features(aggregate_tracks(train_tracks), train_static, train_labels)
    )
    test_df = impute_missing_timeseries(
        aggregate_tracks(test_tracks).merge(test_static, on="track_id", how="left")
    )
    train_df, test_df = fill_dimensions(train_df, test_df)
    test_df = features_before_te(test_df)

    classes = artifact["classes"]
    feature_columns = artifact["feature_columns"]
    geo_columns = artifact["geo_columns"]
    base_columns = [column for column in feature_columns if column not in geo_columns]

    # Keep missing base features as NaN, matching the final notebook model's training input.
    test_features = features_after_te(test_df).reindex(columns=base_columns)

    probabilities = np.zeros((len(test_features), len(classes)))
    for member in artifact["stage1"]:
        geo = encode_test_geo(
            test_df,
            member["geo_tables"],
            classes,
            geo_columns,
            member["geo_medians"],
        )
        model_input = pd.concat([test_features, geo], axis=1).reindex(
            columns=feature_columns
        )
        model = member["model"].set_params(device="cpu")
        probabilities += model.predict_proba(model_input) / len(artifact["stage1"])

    if not np.allclose(probabilities.sum(axis=1), 1.0):
        raise ValueError("Predicted class probabilities do not sum to 1.")

    write_submission(
        args.output,
        test_features.index,
        probabilities,
        classes,
        artifact["estimated_accuracy"],
    )


if __name__ == "__main__":
    main()
