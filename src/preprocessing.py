"""
Preprocessing pipeline following the paper:
1. Load CML data (NetCDF) and gauge data (CSV)
2. Identify nearest CML links to each gauge
3. Downsample CML from 10s to 1min (averaging)
4. Convert gauge accumulations (mm/min) to rainfall rate (mm/h) by ×60
5. Polynomial interpolation for missing values
6. RobustScaler normalization
7. Temporal features (sin/cos encoding)
"""

import numpy as np
import pandas as pd
import netCDF4 as nc
from sklearn.preprocessing import RobustScaler
from math import radians, sin, cos, sqrt, atan2


def haversine_km(lat1, lon1, lat2, lon2):
    """Haversine distance in km between two points."""
    R = 6371.0
    dlat = radians(lat2 - lat1)
    dlon = radians(lon2 - lon1)
    a = sin(dlat / 2) ** 2 + cos(radians(lat1)) * cos(radians(lat2)) * sin(dlon / 2) ** 2
    return R * 2 * atan2(sqrt(a), sqrt(1 - a))


def load_cml_metadata(metadata_path):
    """Load CML metadata CSV."""
    df = pd.read_csv(metadata_path)
    # Compute link midpoint for distance calculation
    df["MidLat"] = (df["NearLatitude_DecDeg"] + df["FarLatitude_DecDeg"]) / 2
    df["MidLon"] = (df["NearLongitude_DecDeg"] + df["FarLongitude_DecDeg"]) / 2
    return df


def find_nearest_links(cml_meta, gauge_lat, gauge_lon, n_links=3):
    """
    Find the n nearest bidirectional CML links to a gauge.
    Returns list of Link IDs (each link has 2 sub-links: A and B).
    """
    # Get unique links with their midpoints
    links = cml_meta.groupby("Link").agg({
        "MidLat": "mean",
        "MidLon": "mean",
    }).reset_index()

    links["distance_km"] = links.apply(
        lambda r: haversine_km(gauge_lat, gauge_lon, r["MidLat"], r["MidLon"]),
        axis=1,
    )
    nearest = links.nsmallest(n_links, "distance_km")
    return nearest["Link"].tolist(), nearest["distance_km"].tolist()


def get_sublink_ids_for_links(cml_meta, link_ids):
    """Get all sublink IDs for given link IDs."""
    mask = cml_meta["Link"].isin(link_ids)
    return cml_meta[mask]["Sublink"].tolist()


def load_cml_data(nc_path, sublink_ids, time_range=None):
    """
    Load RSL data from CML NetCDF for specified sublinks.
    Returns DataFrame with DatetimeIndex and columns = sublink IDs.
    """
    dataset = nc.Dataset(nc_path, "r")

    # Time: seconds since 1970-01-01
    time_var = dataset.variables["time"][:]
    timestamps = pd.to_datetime(time_var, unit="s", utc=True)

    # Sublink dimension
    all_sublinks = dataset.variables["sublink"][:]
    rsl_var = dataset.variables["rsl"]

    # Find indices of requested sublinks
    sublink_indices = []
    found_ids = []
    for sid in sublink_ids:
        idx = np.where(all_sublinks == sid)[0]
        if len(idx) > 0:
            sublink_indices.append(idx[0])
            found_ids.append(sid)

    print(f"  Loading RSL for {len(found_ids)} sublinks: {found_ids}")

    # Load RSL data for selected sublinks
    # rsl shape: (time, sublink)
    rsl_data = {}
    for sid, idx in zip(found_ids, sublink_indices):
        data = np.array(rsl_var[:, idx], dtype=np.float64)
        # Missing value = 1e10
        data[data >= 1e9] = np.nan
        rsl_data[f"rsl_{sid}"] = data

    dataset.close()

    df = pd.DataFrame(rsl_data, index=timestamps)
    df.index.name = "time"

    if time_range is not None:
        start, end = time_range
        df = df.loc[start:end]

    return df


def load_gauge_data(gauge_csv_path, station_name, smooth_window=10):
    """
    Load gauge data for a specific station.
    Data is 1-minute accumulated rainfall in mm.
    Convert to mm/h by multiplying by 60.
    Apply moving-average smoothing (paper: "moving-average filtering
    applied to smoothed rainfall rates").
    """
    df = pd.read_csv(gauge_csv_path, parse_dates=["Time_UTC"])
    df = df.set_index("Time_UTC")
    if df.index.tz is None:
        df.index = df.index.tz_localize("UTC")
    else:
        df.index = df.index.tz_convert("UTC")

    rainfall_mm_per_min = df[station_name].astype(np.float64)
    # Convert mm/min to mm/h
    rainfall_mmh = rainfall_mm_per_min * 60.0
    # Moving-average smoothing to reduce noise
    rainfall_mmh = rainfall_mmh.rolling(
        smooth_window, center=True, min_periods=1
    ).mean()

    result = pd.DataFrame({"rainfall_mmh": rainfall_mmh.values}, index=df.index)
    return result


def downsample_cml_to_1min(cml_df):
    """Downsample CML data from 10-second to 1-minute by averaging."""
    return cml_df.resample("1min").mean()


def interpolate_missing(df, method="polynomial", order=3):
    """Polynomial interpolation for missing values."""
    return df.interpolate(method=method, order=order, limit_direction="both")


def apply_robust_scaler(train_df, val_df, test_df, columns):
    """
    RobustScaler: x_scaled = (x - median) / IQR
    Fit on training data only.
    """
    scaler = RobustScaler()
    train_df[columns] = scaler.fit_transform(train_df[columns])
    val_df[columns] = scaler.transform(val_df[columns])
    test_df[columns] = scaler.transform(test_df[columns])
    return train_df, val_df, test_df, scaler


def add_temporal_features(df):
    """
    Add sin/cos encoding of time-of-day to capture diurnal periodicity.
    Paper: temporal features encoded via sine/cosine functions.
    """
    seconds_in_day = 24 * 3600
    time_seconds = (
        df.index.hour * 3600 + df.index.minute * 60 + df.index.second
    )
    df["time_sin"] = np.sin(2 * np.pi * time_seconds / seconds_in_day)
    df["time_cos"] = np.cos(2 * np.pi * time_seconds / seconds_in_day)
    return df


def build_site_dataset(cfg, site_name):
    """
    Full preprocessing pipeline for one gauge site.
    Returns aligned, preprocessed CML features + gauge labels.
    """
    print(f"\n{'='*60}")
    print(f"Building dataset for site: {site_name}")
    print(f"{'='*60}")

    # 1. Load metadata and find nearest links
    cml_meta = load_cml_metadata(cfg["data"]["cml_metadata_path"])
    gauge_meta = pd.read_csv(cfg["data"]["gauge_metadata_path"])
    gauge_row = gauge_meta[gauge_meta["Name"] == site_name].iloc[0]
    gauge_lat = gauge_row["Latitude_DecDeg"]
    gauge_lon = gauge_row["Longitude_DecDeg"]

    n_links = cfg["data"]["n_nearest_links"]
    nearest_links, distances = find_nearest_links(cml_meta, gauge_lat, gauge_lon, n_links)
    print(f"  Gauge {site_name}: lat={gauge_lat:.4f}, lon={gauge_lon:.4f}")
    print(f"  Nearest {n_links} links: {nearest_links}")
    print(f"  Distances (km): {[f'{d:.3f}' for d in distances]}")

    sublink_ids = get_sublink_ids_for_links(cml_meta, nearest_links)
    print(f"  Sublink IDs: {sublink_ids}")

    # 2. Load CML RSL data
    time_range = (
        pd.Timestamp(cfg["data"]["split"]["train_start"], tz="UTC"),
        pd.Timestamp(cfg["data"]["split"]["test_end"], tz="UTC") + pd.Timedelta(days=1),
    )
    print(f"  Loading CML data for time range: {time_range[0]} to {time_range[1]}")
    cml_df = load_cml_data(cfg["data"]["cml_path"], sublink_ids, time_range)
    print(f"  CML raw shape: {cml_df.shape}")

    # 3. Downsample CML to 1-minute
    cml_df = downsample_cml_to_1min(cml_df)
    print(f"  CML after 1-min downsample: {cml_df.shape}")

    # 4. Load gauge data
    smooth_window = cfg["preprocessing"].get("smooth_window", 10)
    gauge_df = load_gauge_data(cfg["data"]["gauge_path"], site_name, smooth_window)
    print(f"  Gauge smoothing: {smooth_window}-min moving average")
    print(f"  Gauge raw shape: {gauge_df.shape}")

    # 5. Align CML and gauge on common timestamps
    common_idx = cml_df.index.intersection(gauge_df.index)
    cml_df = cml_df.loc[common_idx]
    gauge_df = gauge_df.loc[common_idx]
    print(f"  Aligned shape: CML={cml_df.shape}, Gauge={gauge_df.shape}")

    # 6. Interpolate missing values
    cml_df = interpolate_missing(
        cml_df,
        method=cfg["preprocessing"]["interpolation_method"],
        order=cfg["preprocessing"]["interpolation_order"],
    )
    # Fill any remaining NaNs at boundaries
    cml_df = cml_df.ffill().bfill()

    # 7. Add temporal features
    cml_df = add_temporal_features(cml_df)

    # 8. Split by date
    splits = cfg["data"]["split"]
    feature_cols = [c for c in cml_df.columns]

    def date_mask(df, start, end):
        s = pd.Timestamp(start, tz="UTC")
        e = pd.Timestamp(end, tz="UTC") + pd.Timedelta(days=1) - pd.Timedelta(seconds=1)
        return (df.index >= s) & (df.index <= e)

    train_mask = date_mask(cml_df, splits["train_start"], splits["train_end"])
    val_mask = date_mask(cml_df, splits["val_start"], splits["val_end"])
    test_mask = date_mask(cml_df, splits["test_start"], splits["test_end"])

    train_X = cml_df[train_mask].copy()
    val_X = cml_df[val_mask].copy()
    test_X = cml_df[test_mask].copy()

    train_y = gauge_df[train_mask].copy()
    val_y = gauge_df[val_mask].copy()
    test_y = gauge_df[test_mask].copy()

    print(f"  Train: {train_X.shape[0]} samples ({splits['train_start']} to {splits['train_end']})")
    print(f"  Val:   {val_X.shape[0]} samples ({splits['val_start']} to {splits['val_end']})")
    print(f"  Test:  {test_X.shape[0]} samples ({splits['test_start']} to {splits['test_end']})")

    # 9. Apply RobustScaler (fit on train only) - only on RSL columns
    rsl_cols = [c for c in feature_cols if c.startswith("rsl_")]
    train_X, val_X, test_X, scaler = apply_robust_scaler(
        train_X, val_X, test_X, rsl_cols
    )

    # 10. Log1p transform target: y' = log(1 + y)
    # Preserves 0→0, compresses large values, stays non-negative (compatible with ReLU)
    for df_y in [train_y, val_y, test_y]:
        df_y["rainfall_mmh"] = np.log1p(df_y["rainfall_mmh"].values)
    print(f"  Target log1p: train max={train_y['rainfall_mmh'].max():.3f}, "
          f"non-zero={( train_y['rainfall_mmh'] > 0).sum()}")

    return {
        "train_X": train_X,
        "train_y": train_y,
        "val_X": val_X,
        "val_y": val_y,
        "test_X": test_X,
        "test_y": test_y,
        "scaler": scaler,
        "target_scaler": "log1p",  # marker for inverse transform
        "feature_cols": feature_cols,
        "rsl_cols": rsl_cols,
        "sublink_ids": sublink_ids,
        "nearest_links": nearest_links,
        "distances": distances,
    }
