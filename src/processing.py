from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.neighbors import KNeighborsRegressor

SEED=42
DATA_DIR = Path(__file__).parent.parent / "data"
ARTIFACTS_DIR = Path(__file__).parent.parent / "artifacts"

def load_data(filename: str) -> pd.DataFrame:
    """Load file from the data directory

    Args:
        filename (str): the name of the file in the data directory (with extension)

    Returns:
        pd.DataFrame: dataframe of the loaded data
    """
    path = DATA_DIR / filename
    return pd.read_csv(path, index_col=0)

def save_data(df: pd.DataFrame, filename: str) -> None:
    """Save dataframe to the data directory

    Args:
        df (pd.DataFrame): the dataframe to save
        filename (str): the name of the file in the data directory (with extension)
    """
    path = DATA_DIR / filename
    df.to_csv(path)

def aggregate_tracks(df: pd.DataFrame, cols: list[str] = ["t", "lat", "lon", "sog", "cog", "heading"]) -> pd.DataFrame:
    return (
        df
        .groupby("track_id")[cols]
        .agg(list)
        .add_suffix("_agg")
        .reset_index()
        )

def join_entity_features(
        tracks: pd.DataFrame,
        static: pd.DataFrame,
        labels: pd.DataFrame
        ) -> pd.DataFrame:
    return (
        tracks
        .merge(static, on="track_id", how="left")
        .merge(labels, on="track_id", how="left")
    )

def fill_dimensions(df):
    complete = df[["width", "length"]].dropna()

    width_model = KNeighborsRegressor(n_neighbors=5).fit(complete[["length"]], complete["width"])
    length_model = KNeighborsRegressor(n_neighbors=5).fit(complete[["width"]], complete["length"])

    missing_width = df["width"].isna() & df["length"].notna()
    missing_length = df["length"].isna() & df["width"].notna()

    X_missing_width = df.loc[missing_width, ["length"]]
    X_missing_length = df.loc[missing_length, ["width"]]

    if len(X_missing_width) > 0:
        df.loc[missing_width, "width"] = width_model.predict(X_missing_width)
    if len(X_missing_length) > 0:
        df.loc[missing_length, "length"] = length_model.predict(X_missing_length)

    df[["width", "length"]] = df[["width", "length"]].fillna(df[["width", "length"]].median())

    return df

def interp_to_n(values: np.ndarray, n=50):
    x_old = np.linspace(0, 1, len(values))
    x_new = np.linspace(0, 1, n)
    return np.interp(x_new, x_old, values)

def interp_angle_to_n(values: np.ndarray, n=50):
    """Interpolate an angle in degrees through sin/cos, so 350° -> 10° goes through 0°, not 180°."""
    rad = np.radians(np.asarray(values, dtype=float))
    s, c = interp_to_n(np.sin(rad), n), interp_to_n(np.cos(rad), n)
    return np.degrees(np.arctan2(s, c)) % 360

def interpolate_timeseries(df: pd.DataFrame, n=50):
    df["t_interp"] = df["t_agg"].apply(interp_to_n, n=n)
    df["lon_interp"] = df["lon_agg"].apply(interp_to_n, n=n)
    df["lat_interp"] = df["lat_agg"].apply(interp_to_n, n=n)
    df["sog_interp"] = df["sog_agg"].apply(interp_to_n, n=n)
    df["cog_interp"] = df["cog_agg"].apply(interp_angle_to_n, n=n)
    return df

def calc_timeseries_stats(df: pd.DataFrame, col: str) -> pd.DataFrame:
    """Compute statistics for a given set of columns and add to the original
    table col_<feature_i>

    Args:
        df (pd.DataFrame): input table
        col (str): columns containg an array

    Returns:
        pd.DataFrame: original table with new columns
    """

    for c in col:
        df[f"{c}_mean"] = df[c].apply(np.nanmean)
        df[f"{c}_std"] = df[c].apply(np.nanstd)
        df[f"{c}_min"] = df[c].apply(np.nanmin)
        df[f"{c}_q05"] = df[c].apply(lambda x: np.nanpercentile(x, 5))
        df[f"{c}_q10"] = df[c].apply(lambda x: np.nanpercentile(x, 10))
        df[f"{c}_q25"] = df[c].apply(lambda x: np.nanpercentile(x, 25))
        df[f"{c}_median"] = df[c].apply(np.nanmedian)
        df[f"{c}_q75"] = df[c].apply(lambda x: np.nanpercentile(x, 75))
        df[f"{c}_q90"] = df[c].apply(lambda x: np.nanpercentile(x, 90))
        df[f"{c}_q95"] = df[c].apply(lambda x: np.nanpercentile(x, 95))
        df[f"{c}_max"] = df[c].apply(np.nanmax)
        df[f"{c}_range"] = df[f"{c}_max"] - df[f"{c}_min"]
        df[f"{c}_count"] = df[c].apply(lambda x: len(x) if isinstance(x, (list, np.ndarray)) else 0)

    return df
    
def replace_nan_with_zero(values):
    values = np.array(values, dtype=float)
    values[np.isnan(values)] = 0
    return values

def compute_dt(df: pd.DataFrame, col: str = "t_interp") -> pd.DataFrame:
    df["dt_interp"] = df[col].apply(lambda t: np.diff(t, prepend=t[:1]))
    return df

def fill_dimensions(df_train, df_test=None):
    cols = ["width", "length"]
    complete = df_train[cols].dropna()
    width_model = KNeighborsRegressor(n_neighbors=29).fit(complete[["length"]], complete["width"])
    length_model = KNeighborsRegressor(n_neighbors=20).fit(complete[["width"]], complete["length"])

    def _fill(df):
        df = df.copy()
        miss_w = df["width"].isna() & df["length"].notna()
        miss_l = df["length"].isna() & df["width"].notna()
        if miss_w.any():
            df.loc[miss_w, "width"] = width_model.predict(df.loc[miss_w, ["length"]])
        if miss_l.any():
            df.loc[miss_l, "length"] = length_model.predict(df.loc[miss_l, ["width"]])
        return df

    df_train = _fill(df_train)
    means = df_train[cols].mean()
    df_train[cols] = df_train[cols].fillna(means)

    if df_test is None:
        return df_train
    df_test = _fill(df_test)
    df_test[cols] = df_test[cols].fillna(means) # fill with mean of the train set
    return df_train, df_test

def train_test_split_disjoint_vessel(df, test_size=0.2, seed=SEED):
    """Split while making sure vessel cannot appear in both train and test sets. Also
    stratifiy by label to keep the same distribution in both sets.

    Args:
        df (_type_): _description_
        test_size (float, optional): _description_. Defaults to 0.2.
        seed (_type_, optional): _description_. Defaults to SEED.

    Returns:
        _type_: _description_
    """
    rng = np.random.default_rng(seed)
    vessels = df.groupby("vessel_id")["label"].first()

    train_ids, test_ids = [], []
    for label in vessels.unique():
        ids = vessels[vessels == label].index.to_numpy()
        rng.shuffle(ids)
        cut = int((1 - test_size) * len(ids))
        train_ids += list(ids[:cut])
        test_ids += list(ids[cut:])

    return df[df["vessel_id"].isin(train_ids)], df[df["vessel_id"].isin(test_ids)]

def add_motion_features(df):
    track = df.index.to_numpy()
    first = track != np.roll(track, 1)
    first[0] = True

    lat2, lon2 = np.radians(df["lat"].to_numpy()), np.radians(df["lon"].to_numpy())
    lat1, lon1 = np.roll(lat2, 1), np.roll(lon2, 1)  # previous point
    dt = df["t"].to_numpy() - np.roll(df["t"].to_numpy(), 1)

    # distance (haversine), km -> knots
    a = np.sin((lat2 - lat1) / 2)**2 + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2)**2
    dist_km = 2 * 6371 * np.arcsin(np.sqrt(a))
    with np.errstate(divide="ignore", invalid="ignore"):
        speed = dist_km / (dt / 3600) / 1.852
    speed[~np.isfinite(speed)] = np.nan  # dt = 0 -> inf

    # bearing in degrees, 0-360
    y = np.sin(lon2 - lon1) * np.cos(lat2)
    x = np.cos(lat1) * np.sin(lat2) - np.sin(lat1) * np.cos(lat2) * np.cos(lon2 - lon1)
    bearing = np.degrees(np.arctan2(y, x)) % 360

    # first point: previous row is another track -> take the next point's value
    for v in (speed, bearing):
        v[first] = np.nan
        v[first] = np.roll(v, -1)[first]

    df["speed_calc"] = speed
    df["bearing_calc"] = bearing
    df["bearing_sin"] = np.sin(np.radians(bearing))
    df["bearing_cos"] = np.cos(np.radians(bearing))
    return df

def load_imputer(target: str):
    """XGBoost imputer trained in missing.ipynb. Prefers the native JSON export (loads with any
    XGBoost version), falls back to the joblib pickle (needs the XGBoost version it was saved with)."""
    path = ARTIFACTS_DIR / f"imputer_{target}.json"
    if path.exists():
        from xgboost import XGBRegressor
        model = XGBRegressor()
        model.load_model(str(path))
    else:
        model = joblib.load(ARTIFACTS_DIR / f"imputer_{target}.joblib")
    return model.set_params(device="cpu")

def impute_missing_timeseries(df_agg: pd.DataFrame) -> pd.DataFrame:
    """Fill missing sog, cog and heading in an aggregated table (one row per track,
    *_agg list columns) using the XGBoost imputers trained in missing.ipynb."""
    models = {t: load_imputer(t) for t in ["sog", "cog", "heading"]}
    feats = ["t", "lat", "lon", "length", "width", "speed_calc", "bearing_sin", "bearing_cos"]

    def sincos(deg):
        rad = np.radians(deg)
        return np.c_[np.sin(rad), np.cos(rad)]

    def to_deg(p):
        return np.degrees(np.arctan2(p[:, 0], p[:, 1])) % 360

    # lists -> one row per point
    agg_cols = [f"{c}_agg" for c in ["t", "lat", "lon", "sog", "cog", "heading"]]
    long = (df_agg.set_index("track_id")[agg_cols]
            .explode(agg_cols)
            .rename(columns=lambda c: c.removesuffix("_agg"))
            .astype(float)
            .join(df_agg.set_index("track_id")[["length", "width"]]))
    long = add_motion_features(long)

    # sog -> cog -> heading, same order as in training
    m = long["sog"].isna()
    if m.any():
        long.loc[m, "sog"] = models["sog"].predict(long.loc[m, feats])

    m = long["cog"].isna()
    if m.any():
        long.loc[m, "cog"] = to_deg(models["cog"].predict(long.loc[m, feats + ["sog"]]))
    long["cog_sin"], long["cog_cos"] = sincos(long["cog"]).T

    f_head = feats + ["sog", "cog_sin", "cog_cos"]
    m = long["heading"].isna()
    if m.any():
        long.loc[m, "heading"] = to_deg(models["heading"].predict(long.loc[m, f_head]))

    # back to one row per track
    filled = long.groupby(level="track_id")[["sog", "cog", "heading"]].agg(list)
    out = df_agg.copy()
    for c in ["sog", "cog", "heading"]:
        out[f"{c}_agg"] = out["track_id"].map(filled[c])
    return out

def _haversine(lat1, lon1, lat2, lon2):
    lat1, lon1, lat2, lon2 = map(np.radians, (lat1, lon1, lat2, lon2))
    a = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    return 2 * 6371 * np.arcsin(np.sqrt(a))  # km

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

def add_behaviour_features(df: pd.DataFrame) -> pd.DataFrame:
    cols = ["lat_agg", "lon_agg", "sog_agg", "cog_agg", "heading_agg"]
    feats = pd.DataFrame([_track_features(*r) for r in df[cols].itertuples(index=False)], index=df.index)
    df[feats.columns] = feats
    return df


def _stop_durations(t, sog):
    edges = np.diff(np.r_[0, (sog < 1).astype(int), 0])
    starts, ends = np.flatnonzero(edges == 1), np.flatnonzero(edges == -1) - 1
    return t[ends] - t[starts]  # seconds per stop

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
        "max_turn_rate": np.nanmax(dcog[moving] / dt[moving], initial=0),  # deg/s
    }

def add_ops_features(df: pd.DataFrame) -> pd.DataFrame:
    feats = pd.DataFrame([_ops_features(*r) for r in df[["t_agg", "sog_agg", "cog_agg"]].itertuples(index=False)], index=df.index)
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

from sklearn.model_selection import StratifiedGroupKFold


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

# columns needed to (re)compute the spatial target encoding
TE_SRC_COLS = ["track_id", "vessel_id", "label", "lat_interp", "lon_interp", "sog_interp"]

def spatial_te(fit_df, apply_df):
    """geo_* and geo_stop_* features, indexed by track_id.

    Rows of fit_df get out-of-fold encodings (grouped folds inside fit_df only).
    Rows of apply_df are encoded with the labels of all of fit_df.
    """
    fit = fit_df[TE_SRC_COLS].reset_index(drop=True)
    app = apply_df[["track_id", "lat_interp", "lon_interp", "sog_interp"]].reset_index(drop=True)
    for stopped in (False, True):
        fit, app = add_spatial_te(fit, app, stopped=stopped)
    return (fit.set_index("track_id").filter(regex="^geo_"),
            app.set_index("track_id").filter(regex="^geo_"))

def grouped_te_folds(X, y, groups, te_src, n_splits, seed=SEED):
    """StratifiedGroupKFold splits of X, with the geo_* encodings recomputed inside each fold.

    The geo_* columns saved in X were fit on all of X, so in a plain CV the training rows
    would carry labels of the validation tracks. Here the training fold gets out-of-fold
    encodings from the training fold only, and the validation fold is encoded from the
    training fold only. NaN (track never in an encoded cell) is filled with the training-fold median.

    Returns a list of (train_idx, val_idx, geo_train, geo_val), to be used with grouped_te_cv.
    """
    geo_cols = [c for c in X.columns if c.startswith("geo_")]
    cv = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    folds = []
    for tr, va in cv.split(X, y, groups):
        te_tr, te_va = spatial_te(te_src.loc[X.index[tr]], te_src.loc[X.index[va]])
        te_tr = te_tr.reindex(index=X.index[tr], columns=geo_cols)
        te_va = te_va.reindex(index=X.index[va], columns=geo_cols)
        med = te_tr.median()
        folds.append((tr, va, te_tr.fillna(med), te_va.fillna(med)))
    return folds

def grouped_te_cv(model, X, y, folds, verbose=False):
    """Accuracy of `model` on each fold of grouped_te_folds (y: encoded labels, numpy array)."""
    from sklearn.base import clone
    from sklearn.metrics import accuracy_score

    y = np.asarray(y)
    scores = []
    for k, (tr, va, te_tr, te_va) in enumerate(folds, start=1):
        X_tr, X_va = X.iloc[tr].copy(), X.iloc[va].copy()
        X_tr[te_tr.columns] = te_tr.to_numpy()
        X_va[te_va.columns] = te_va.to_numpy()
        fitted = clone(model).fit(X_tr, y[tr])
        scores.append(accuracy_score(y[va], fitted.predict(X_va)))
        if verbose:
            print(f"[fold {k}/{len(folds)}] accuracy={scores[-1]:.4f}")
    return np.array(scores)

def grouped_te_oof(model, X, y, folds, verbose=False):
    """Out-of-fold predict_proba of `model` over the folds of grouped_te_folds.

    Returns (oof, fold_models): oof[i] comes from the model that did not see track i's vessel.
    """
    from sklearn.base import clone
    from sklearn.metrics import accuracy_score

    y = np.asarray(y)
    oof, models = None, []
    for k, (tr, va, te_tr, te_va) in enumerate(folds, start=1):
        X_tr, X_va = X.iloc[tr].copy(), X.iloc[va].copy()
        X_tr[te_tr.columns] = te_tr.to_numpy()
        X_va[te_va.columns] = te_va.to_numpy()
        fitted = clone(model).fit(X_tr, y[tr])
        proba = fitted.predict_proba(X_va)
        if oof is None:
            oof = np.full((len(X), proba.shape[1]), np.nan)
        oof[va] = proba
        models.append(fitted)
        if verbose:
            print(f"[fold {k}/{len(folds)}] accuracy={accuracy_score(y[va], proba.argmax(1)):.4f}")
    return oof, models


# --- vessel-level (cross-track) features ---------------------------------------------

def link_endpoints(tracks: pd.DataFrame, static: pd.DataFrame) -> pd.DataFrame:
    """First/last position of each track and its raw length/width (before any filling), indexed by track_id."""
    tracks = tracks.reset_index() if "track_id" not in tracks.columns else tracks
    static = static.reset_index() if "track_id" not in static.columns else static
    g = tracks.sort_values(["track_id", "t"]).groupby("track_id")
    ends = pd.DataFrame({"lat0": g["lat"].first(), "lon0": g["lon"].first(),
                         "lat1": g["lat"].last(), "lon1": g["lon"].last()})
    return ends.join(static.set_index("track_id")[["length", "width"]])

def build_links(ends: pd.DataFrame, max_km: float = 5.0) -> pd.DataFrame:
    """Candidate same-vessel links: same raw (length, width), both known, and the end of one track
    within max_km of the start of the other. One row per unordered pair: [a, b, km] (a < b)."""
    known = ends.dropna(subset=["length", "width"])
    parts = []
    for _, grp in known.groupby(["length", "width"]):
        if len(grp) < 2:
            continue
        ids = grp.index.to_numpy()
        # d[i, j] = distance from the end of track i to the start of track j
        d = _haversine(grp["lat1"].to_numpy()[:, None], grp["lon1"].to_numpy()[:, None],
                       grp["lat0"].to_numpy()[None, :], grp["lon0"].to_numpy()[None, :])
        np.fill_diagonal(d, np.inf)
        d = np.minimum(d, d.T)  # either direction
        i, j = np.nonzero(np.triu(d < max_km, k=1))
        parts.append(pd.DataFrame({"a": ids[i], "b": ids[j], "km": d[i, j]}))
    if not parts:
        return pd.DataFrame(columns=["a", "b", "km"])
    return pd.concat(parts, ignore_index=True)

def link_features(track_ids, proba: np.ndarray, links: pd.DataFrame, classes, max_km: float = 5.0) -> pd.DataFrame:
    """Stacking features for one pool of tracks, from the links whose two ends are both in the pool.

    proba: predicted probabilities of these tracks (out-of-fold in training).
    Returns, indexed by track_id: p_<c> (own proba), deg (number of links), grp_size (size of the
    connected component), grp_<c> (mean proba of the other tracks of the component), hop_<c> (mean
    proba of the direct neighbours). grp_/hop_ are NaN for tracks without links.
    """
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    idx = pd.Index(track_ids)
    n, proba = len(idx), np.asarray(proba, dtype=float)
    e = links[(links["km"] < max_km) & links["a"].isin(idx) & links["b"].isin(idx)]
    i, j = idx.get_indexer(e["a"]), idx.get_indexer(e["b"])
    A = coo_matrix((np.ones(2 * len(i)), (np.r_[i, j], np.r_[j, i])), shape=(n, n)).tocsr()
    A.data[:] = 1.0  # duplicates count once

    deg = np.asarray(A.sum(axis=1)).ravel()
    _, comp = connected_components(A, directed=False)
    size = np.bincount(comp)[comp]
    comp_sum = np.zeros((comp.max() + 1, proba.shape[1]))
    np.add.at(comp_sum, comp, proba)

    with np.errstate(invalid="ignore", divide="ignore"):
        grp = (comp_sum[comp] - proba) / (size - 1)[:, None]
        hop = (A @ proba) / deg[:, None]
    grp[size == 1], hop[deg == 0] = np.nan, np.nan

    cols = {f"p_{c}": proba[:, k] for k, c in enumerate(classes)}
    cols |= {"deg": deg, "grp_size": size}
    cols |= {f"grp_{c}": grp[:, k] for k, c in enumerate(classes)}
    cols |= {f"hop_{c}": hop[:, k] for k, c in enumerate(classes)}
    return pd.DataFrame(cols, index=idx)

def _rate(t, x, angle=False):
    dx, dt = np.diff(np.asarray(x, float)), np.diff(np.asarray(t, float))
    if angle:
        dx = (dx + 180) % 360 - 180  # 350° -> 10° is +20°, not -340°
    rate = np.divide(dx, dt, out=np.full_like(dx, np.nan), where=dt > 0)
    return np.concatenate([[np.nan], rate])  # same length as t

def compute_turn_rates(df: pd.DataFrame) -> pd.DataFrame:
    for a in ["heading", "cog"]:
        df[f"{a}_rate"] = [_rate(t, x, angle=True) for t, x in zip(df["t_agg"], df[f"{a}_agg"])]
        df[f"{a}_acc"] = [_rate(t, r) for t, r in zip(df["t_agg"], df[f"{a}_rate"])]
    return df

def frac_below(df: pd.DataFrame, cols: list[str], values: list[float]) -> pd.DataFrame:
    """Compute number of time spent for a list of provided column below a list of provided values

    Args:
        df (pd.DataFrame): the data
        cols (list[str]): the colums
        values (list[float]): the values at which threshold

    Returns:
        pd.DataFrame: the thresholded fractions
    """
    for c in cols:
        for v in values:
            df[f"{c}_below_{v}"] = df[c].map(lambda x: np.mean(np.asarray(x) < v))
    return df

def dim_ratio(df: pd.DataFrame) -> pd.DataFrame:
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

def add_more_features(df: pd.DataFrame) -> pd.DataFrame:
    cols = ["t_agg", "lat_agg", "lon_agg", "sog_agg", "cog_agg", "heading_agg", "length"]
    feats = pd.DataFrame([_more_features(*r) for r in df[cols].itertuples(index=False)], index=df.index)
    df[feats.columns] = feats
    return df

def add_path_km(df: pd.DataFrame) -> pd.DataFrame:
    df["path_km"] = [
        np.nansum(_haversine(lat[:-1], lon[:-1], lat[1:], lon[1:]))
        for lat, lon in zip(df["lat_agg"].map(np.asarray), df["lon_agg"].map(np.asarray))
    ]
    return df

def wrap(d):
    return (np.asarray(d, float) + 180) % 360 - 180

def circ_stats(deg):
    r = np.radians(np.asarray(deg, float))
    s, c = np.nanmean(np.sin(r)), np.nanmean(np.cos(r))
    return s, c, np.hypot(s, c)

def reverse_share(h, c, s):
    h, c, s = (np.asarray(v, float) for v in (h, c, s))
    d = np.abs(wrap(h - c))[s > 1]  # moving points only
    d = d[~np.isnan(d)]
    return np.mean(d > 150) if d.size else np.nan

def add_circular_features(df: pd.DataFrame) -> pd.DataFrame:
    df[["cog_sin_mean", "cog_cos_mean", "cog_R"]] = df["cog_agg"].apply(lambda x: pd.Series(circ_stats(x)))
    df["reverse_share"] = [reverse_share(*v) for v in zip(df["heading_agg"], df["cog_agg"], df["sog_agg"])]
    df["lat_plus_lon"] = df["lat_interp_mean"] + df["lon_interp_mean"]
    df["lat_minus_lon"] = df["lat_interp_mean"] - df["lon_interp_mean"]
    df["area"] = df["length"] * df["width"]
    df.loc[df["width_length_ratio"] > 1, "width_length_ratio"] = np.nan

    new_cols = ["cog_sin_mean", "cog_cos_mean", "cog_R", "reverse_share",
                "lat_plus_lon", "lat_minus_lon", "area", "width_length_ratio"]
    df[new_cols] = df[new_cols].fillna(df[new_cols].median())
    return df

def _fit_spatial_table(fit_cells, fit_labels, classes, alpha):
    joined = fit_cells.merge(fit_labels, on="track_id")
    counts = pd.crosstab(joined["cell"], joined["label"])
    counts = counts.reindex(columns=classes, fill_value=0)
    prior = fit_labels["label"].value_counts(normalize=True)
    prior = prior.reindex(classes).fillna(0)
    return (counts + alpha * prior).div(counts.sum(axis=1) + alpha, axis=0)


def _apply_spatial_table(table, apply_cells, classes, prefix):
    joined = apply_cells.merge(table, left_on="cell", right_index=True, how="left")
    return (
        joined.groupby("track_id")[classes]
        .mean()
        .add_prefix(prefix)
    )


def fit_spatial_te_tables(fit_df, classes=None, cell=0.1, alpha=5):
    """Fit smoothed geo_ and geo_stop_ class-proportion tables."""
    classes = list(classes or sorted(fit_df["label"].dropna().unique()))
    labels = fit_df[["track_id", "label"]]
    tables = {}

    for stopped in (False, True):
        prefix = f"geo{'_stop' if stopped else ''}_"
        tables[prefix] = _fit_spatial_table(
            _cells(fit_df, cell, stopped),
            labels,
            classes,
            alpha,
        )

    return tables


def apply_spatial_te_tables(tables, apply_df, classes, cell=0.1):
    """Apply fitted geographic tables; rows with no matching cells remain NaN."""
    result = pd.DataFrame(
        index=pd.Index(apply_df["track_id"], name="track_id")
    )

    for stopped in (False, True):
        prefix = f"geo{'_stop' if stopped else ''}_"
        encoded = _apply_spatial_table(
            tables[prefix],
            _cells(apply_df, cell, stopped),
            classes,
            prefix,
        )
        result = result.join(encoded)

    columns = [
        f"{prefix}{class_name}"
        for prefix in ("geo_", "geo_stop_")
        for class_name in classes
    ]
    return result.reindex(columns=columns)