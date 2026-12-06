"""
Project 3 - Vessel type classification
Submission with the XGBoost model from staging.ipynb (artifacts/xgb_trained.joblib).

Usage:
    python make_submission_xgb.py

Requirements: scikit-learn, pandas, numpy, xgboost, joblib
"""
import os
import sys
import warnings

import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

SRC_DIR = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, SRC_DIR)

from processing import (
    aggregate_tracks,
    calc_timeseries_stats,
    compute_dt,
    fill_dimensions,
    impute_missing_timeseries,
    interpolate_timeseries,
    replace_nan_with_zero,
)

ROOT_DIR = os.path.join(SRC_DIR, "..")
DATA_DIR = os.path.join(ROOT_DIR, "data")
MODEL_PATH = os.path.join(ROOT_DIR, "artifacts", "xgb_trained.joblib")

TS_COLS = [
    "t_interp", "lon_interp", "lat_interp", "sog_interp", "cog_interp",
    "dt_interp", "heading_rate", "heading_acc", "cog_rate", "cog_acc"
    ]

# ----------------------------------------------------------------------------
# Data
# ----------------------------------------------------------------------------

def load_data(data_dir=DATA_DIR):
    def read(name, **kw):
        return pd.read_csv(os.path.join(data_dir, name), **kw)
    train_tracks = read("train_tracks.csv")
    train_static = read("train_static.csv")
    train_labels = read("train_labels.csv", index_col="track_id")
    test_tracks = read("test_tracks.csv")
    test_static = read("test_static.csv")
    return train_tracks, train_static, train_labels, test_tracks, test_static


# ----------------------------------------------------------------------------
# Features (from staging.ipynb)
# ----------------------------------------------------------------------------

def _haversine(lat1, lon1, lat2, lon2):
    lat1, lon1, lat2, lon2 = map(np.radians, (lat1, lon1, lat2, lon2))
    a = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    return 2 * 6371 * np.arcsin(np.sqrt(a))


def _track_features(lat, lon, sog, cog, heading):
    lat, lon, sog, cog, heading = (np.asarray(a, float) for a in (lat, lon, sog, cog, heading))
    moving = sog > 3
    path = np.nansum(_haversine(lat[:-1], lon[:-1], lat[1:], lon[1:]))
    net = _haversine(lat[0], lon[0], lat[-1], lon[-1])
    drift = np.abs((heading - cog + 180) % 360 - 180)[moving]
    return {
        "straightness": net / path if path > 0 else np.nan,
        "radius_km": np.nanmean(_haversine(lat, lon, np.nanmean(lat), np.nanmean(lon))),
        "n_stops": np.sum(np.diff((sog < 1).astype(int)) == 1),
        "sog_change": np.nanmean(np.abs(np.diff(sog))),
        "cruise_speed": np.nanmedian(sog[moving]),
        "drift_angle": np.nanmedian(drift),
        "start_lat": lat[0], "start_lon": lon[0], "end_lat": lat[-1], "end_lon": lon[-1],
    }


def add_behaviour_features(df):
    cols = ["lat_agg", "lon_agg", "sog_agg", "cog_agg", "heading_agg"]
    feats = pd.DataFrame([_track_features(*r) for r in df[cols].itertuples(index=False)], index=df.index)
    df[feats.columns] = feats
    return df


def _stop_durations(t, sog):
    edges = np.diff(np.r_[0, (sog < 1).astype(int), 0])
    starts, ends = np.flatnonzero(edges == 1), np.flatnonzero(edges == -1) - 1
    return t[ends] - t[starts]


def _ops_features(t, sog, cog):
    t, sog, cog = (np.asarray(a, float) for a in (t, sog, cog))
    hours = (t[-1] - t[0]) / 3600
    stops = _stop_durations(t, sog)
    dt = np.diff(t)
    dcog = np.abs((np.diff(cog) + 180) % 360 - 180)
    moving = (sog[1:] > 3) & (dt > 0)
    return {
        "stops_per_hour": len(stops) / hours,
        "stop_median_min": np.median(stops) / 60 if len(stops) else 0.0,
        "stop_max_min": stops.max(initial=0) / 60,
        "sharp_turns_per_hour": np.sum(dcog[moving] > 45) / hours,
        "max_turn_rate": np.nanmax(dcog[moving] / dt[moving], initial=0),
    }


def add_ops_features(df):
    feats = pd.DataFrame([_ops_features(*r) for r in df[["t_agg", "sog_agg", "cog_agg"]].itertuples(index=False)], index=df.index)
    df[feats.columns] = feats
    return df


def _cells(df, cell=0.1, stopped=False):
    c = df[["track_id", "lat_interp", "lon_interp", "sog_interp"]].explode(["lat_interp", "lon_interp", "sog_interp"])
    if stopped:
        c = c[c.sog_interp.astype(float) < 1]
    c["cell"] = ((c.lat_interp.astype(float) // cell).astype(int).astype(str) + "_"
                 + (c.lon_interp.astype(float) // cell).astype(int).astype(str))
    return c[["track_id", "cell"]].drop_duplicates()


def _encode(fit_cells, fit_labels, apply_cells, classes, prefix, alpha=5):
    m = fit_cells.merge(fit_labels, on="track_id")
    counts = pd.crosstab(m.cell, m.label).reindex(columns=classes, fill_value=0)
    prior = fit_labels.label.value_counts(normalize=True).reindex(classes)
    probs = (counts + alpha * prior).div(counts.sum(1) + alpha, axis=0)
    out = apply_cells.merge(probs, left_on="cell", right_index=True, how="left")
    return out.groupby("track_id")[classes].mean().add_prefix(prefix)


def add_spatial_te(train_df, test_df, cell=0.1, stopped=False, n_splits=5, seed=42):
    prefix = f"geo{'_stop' if stopped else ''}_"
    classes = sorted(train_df.label.unique())
    lab = train_df[["track_id", "label"]]
    ctr, cte = _cells(train_df, cell, stopped), _cells(test_df, cell, stopped)
    oof = []
    for fit, app in StratifiedGroupKFold(n_splits, shuffle=True, random_state=seed).split(train_df, train_df.label, train_df.vessel_id):
        ids_fit, ids_app = set(train_df.track_id.iloc[fit]), set(train_df.track_id.iloc[app])
        oof.append(_encode(ctr[ctr.track_id.isin(ids_fit)], lab[lab.track_id.isin(ids_fit)],
                           ctr[ctr.track_id.isin(ids_app)], classes, prefix))
    te = _encode(ctr, lab, cte, classes, prefix)
    train_df = train_df.merge(pd.concat(oof), on="track_id", how="left")
    test_df = test_df.merge(te, on="track_id", how="left")
    return train_df, test_df


def _rate(t, x, angle=False):
    dx, dt = np.diff(np.asarray(x, float)), np.diff(np.asarray(t, float))
    if angle:
        dx = (dx + 180) % 360 - 180
    rate = np.divide(dx, dt, out=np.full_like(dx, np.nan), where=dt > 0)
    return np.concatenate([[np.nan], rate])


def compute_turn_rates(df):
    for a in ["heading", "cog"]:
        df[f"{a}_rate"] = [_rate(t, x, angle=True) for t, x in zip(df["t_agg"], df[f"{a}_agg"])]
        df[f"{a}_acc"] = [_rate(t, r) for t, r in zip(df["t_agg"], df[f"{a}_rate"])]
    return df


def frac_below(df, cols, values):
    for c in cols:
        for v in values:
            df[f"{c}_below_{v}"] = df[c].map(lambda x: np.mean(np.asarray(x) < v))
    return df


def dim_ratio(df):
    df["width_length_ratio"] = df["width"] / df["length"]
    return df


def _more_features(t, lat, lon, sog, cog, heading, length):
    t, lat, lon, sog, cog, heading = (np.asarray(a, float) for a in (t, lat, lon, sog, cog, heading))
    dt = np.diff(t)
    dcog = np.abs((np.diff(cog) + 180) % 360 - 180)
    from_start = _haversine(lat[0], lon[0], lat, lon)
    moving = sog[sog > 3]
    return {
        "froude": np.median(moving) * 0.5144 / np.sqrt(9.81 * length),
        "time_stopped": np.sum(dt[sog[:-1] < 1]) / (t[-1] - t[0]),
        "cruise_sog_cv": np.std(moving) / np.mean(moving),
        "heading_missing": np.mean(np.isnan(heading)),
        "dt_median": np.median(dt),
        "dt_max": dt.max(initial=0),
        "max_from_start_km": np.nanmax(from_start),
        "loop_ratio": from_start[-1] / np.nanmax(from_start),
        "sharp_turns": np.mean(dcog[sog[1:] > 3] > 45),
        "max_sog": np.nanmax(sog),
    }


def add_more_features(df):
    cols = ["t_agg", "lat_agg", "lon_agg", "sog_agg", "cog_agg", "heading_agg", "length"]
    feats = pd.DataFrame([_more_features(*r) for r in df[cols].itertuples(index=False)], index=df.index)
    df[feats.columns] = feats
    return df

def _q(x, p):
    return np.nanpercentile(x, p) if np.isfinite(x).any() else np.nan

def _extra_features(t, lat, lon, sog, cog, heading):
    t, lat, lon, sog, cog, heading = (np.asarray(a, float) for a in (t, lat, lon, sog, cog, heading))
    dt = np.diff(t, append=t[-1])                     # time spent at each point
    total = max(dt.sum(), 1)
    share = lambda m: dt[m].sum() / total             # time-weighted share
    dcog = np.abs((np.diff(cog) + 180) % 360 - 180)

    # 2. anchoring (Tanker)
    stopped = sog < 1
    edges = np.diff(np.r_[0, stopped.astype(int), 0])
    starts, ends = np.flatnonzero(edges == 1), np.flatnonzero(edges == -1)
    longest_stop_h = max((t[e - 1] - t[s] for s, e in zip(starts, ends)), default=0) / 3600
    h = np.radians(heading[stopped & ~np.isnan(heading)])
    heading_spread_stop = 1 - np.hypot(np.cos(h).mean(), np.sin(h).mean()) if len(h) > 1 else np.nan  # circular variance
    stop_radius_km = (np.nanmean(_haversine(lat[stopped], lon[stopped], np.nanmean(lat[stopped]), np.nanmean(lon[stopped])))
                      if stopped.sum() > 1 else np.nan)

    # 3. cruise steadiness (Cargo vs Tanker)
    cruise = sog > 5
    cs = sog[cruise]
    med = np.nanmedian(cs) if cruise.any() else np.nan
    cruise_band_share = dt[cruise][np.abs(cs - med) <= 1].sum() / max(dt[cruise].sum(), 1) if cruise.any() else np.nan

    # 4. trawling band (Fishing vs Service)
    trawl = (sog >= 2) & (sog <= 5)
    trawl_turns = np.mean(dcog[trawl[1:]] > 30) if trawl[1:].any() else 0.0

    # 5. route repetition (Passenger)
    mv = sog > 3
    cells = np.stack([np.floor(lat[mv] / 0.01), np.floor(lon[mv] / 0.01)], axis=1)
    revisit_ratio = 1 - len(np.unique(cells, axis=0)) / len(cells) if len(cells) > 1 else 0.0
    from_start = _haversine(lat[0], lon[0], lat, lon)
    near = (from_start < 1).astype(int)
    returns_to_start = np.sum(np.diff(near) == 1)

    # 6. sideways motion (Service)
    drift_ok = mv & ~np.isnan(heading)
    drift = np.abs((heading - cog + 180) % 360 - 180)[drift_ok]

    return {
        "longest_stop_h": longest_stop_h,
        "heading_spread_stop": heading_spread_stop,
        "stop_radius_km": stop_radius_km,
        "cruise_q10": _q(cs, 10),
        "cruise_q90": _q(cs, 90),
        "cruise_iqr": _q(cs, 75) - _q(cs, 25),
        "cruise_band_share": cruise_band_share,
        "trawl_share": share(trawl),
        "trawl_turns": trawl_turns,
        "revisit_ratio": revisit_ratio,
        "returns_to_start": returns_to_start,
        "drift_q90": _q(drift, 90),
        "drift_max": np.max(drift) if len(drift) else np.nan,
        "drift_share_20": dt[drift_ok][drift > 20].sum() / max(dt[drift_ok].sum(), 1) if len(drift) else np.nan,
    }

def add_extra_features(df: pd.DataFrame) -> pd.DataFrame:
    cols = ["t_agg", "lat_agg", "lon_agg", "sog_agg", "cog_agg", "heading_agg"]
    feats = pd.DataFrame([_extra_features(*r) for r in df[cols].itertuples(index=False)], index=df.index)
    return pd.concat([df, feats], axis=1)

def _wrap(d):
    return (np.asarray(d, float) + 180) % 360 - 180


def _circ_stats(deg):
    r = np.radians(np.asarray(deg, float))
    s, c = np.nanmean(np.sin(r)), np.nanmean(np.cos(r))
    return s, c, np.hypot(s, c)


def _reverse_share(h, c, s):
    h, c, s = (np.asarray(v, float) for v in (h, c, s))
    d = np.abs(_wrap(h - c))[s > 1]
    d = d[~np.isnan(d)]
    return np.mean(d > 150) if d.size else np.nan


def add_circular_features(df):
    df[["cog_sin_mean", "cog_cos_mean", "cog_R"]] = df["cog_agg"].apply(lambda x: pd.Series(_circ_stats(x)))
    df["reverse_share"] = [_reverse_share(*v) for v in zip(df["heading_agg"], df["cog_agg"], df["sog_agg"])]
    df["lat_plus_lon"] = df["lat_interp_mean"] + df["lon_interp_mean"]
    df["lat_minus_lon"] = df["lat_interp_mean"] - df["lon_interp_mean"]
    df["area"] = df["length"] * df["width"]
    df.loc[df["width_length_ratio"] > 1, "width_length_ratio"] = np.nan
    return df  # NaN filled with train medians in main


def aggregate(tracks, static):
    """Aggregate per track + XGB imputation of sog/cog/heading (before fill_dimensions, as in the notebook)."""
    df = aggregate_tracks(tracks).merge(static, on="track_id", how="left")
    return impute_missing_timeseries(df)


def prepare_features(df):
    """Pipeline up to interpolation (before the spatial target encoding)."""
    df = add_behaviour_features(df)
    df = add_ops_features(df)
    df = add_extra_features(df)
    for col in ["sog_agg", "cog_agg", "heading_agg"]:
        df[col] = df[col].apply(replace_nan_with_zero)
    return interpolate_timeseries(df, n=100)


def finish_features(df):
    """Pipeline after the spatial target encoding."""
    df = compute_dt(df)
    df = compute_turn_rates(df)
    df = calc_timeseries_stats(df, TS_COLS)
    df = frac_below(df, ["sog_interp"], [1, 5, 10])
    df = dim_ratio(df)
    df = add_more_features(df)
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

# ----------------------------------------------------------------------------
if __name__ == "__main__":
    warnings.filterwarnings("ignore", category=RuntimeWarning)
    warnings.filterwarnings("ignore", category=pd.errors.PerformanceWarning)

    train_tracks, train_static, train_labels, test_tracks, test_static = load_data()
    print(f"Learning set: {train_labels.shape[0]} tracks, {len(train_tracks)} positions")
    print(f"Test set:     {test_tracks.track_id.nunique()} tracks, {len(test_tracks)} positions")

    estimated_accuracy = 0.8252  # grouped CV, staging.ipynb -- update after retraining with geo features
    artifact = joblib.load(MODEL_PATH)
    model, encoder = artifact["model"], artifact["encoder"]
    features = model.get_booster().feature_names

    train_df = aggregate(train_tracks, train_static).merge(train_labels, left_on="track_id", right_index=True, how="left")
    test_df = aggregate(test_tracks, test_static)
    train_df, test_df = fill_dimensions(train_df, test_df)  # test filled with train-fitted KNN / means
    train_df, test_df = prepare_features(train_df), prepare_features(test_df)

    # out-of-fold encoding on train (as in the notebook), full-train encoding on test
    train_df, test_df = add_spatial_te(train_df, test_df)
    train_df, test_df = add_spatial_te(train_df, test_df, stopped=True)

    train_medians = finish_features(train_df)[features].median()
    X_test = finish_features(test_df)[features].fillna(train_medians)

    proba = model.predict_proba(X_test)
    predictions = encoder.inverse_transform(proba.argmax(axis=1))

    write_submission(X_test.index, predictions, proba, classes=encoder.classes_, estimated_score=estimated_accuracy)