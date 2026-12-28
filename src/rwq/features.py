"""Labels, features and grouping keys."""
import numpy as np
import pandas as pd

from .config import REGION_GRID_DEG, STATION_GRID_DEG, THRESHOLD_NO3N

FIELD = ["temp", "ph", "oxygen", "oxygen_sat"]   # measured on site with a cheap probe
SEASON = ["month_sin", "month_cos"]
LOCATION = ["lat", "lon"]
HISTORY = ["hist_mean_log", "hist_sd_log", "hist_high_rate", "hist_n"]
LAND_COVER = [f"{c}_{r}km" for r in (3, 15) for c in ("tree", "grass", "crop", "built", "water", "wetland")]
UPSTREAM = ["tree_upstream", "grass_upstream", "crop_upstream", "built_upstream", "log10_upstream_km2"]
RAIN = ["rain_1d", "rain_3d", "rain_7d", "rain_30d", "rain_normal_30d", "rain_30d_vs_normal"]

FEATURE_SETS = {
    "field probe only": FIELD,
    "field probe + season": FIELD + SEASON,
    "location only": LOCATION,
    "land cover only": LAND_COVER,
    "field probe + season + location": FIELD + SEASON + LOCATION,
    "field probe + season + location + land cover": FIELD + SEASON + LOCATION + LAND_COVER,
    "... + upstream land + recent rain": FIELD + SEASON + LOCATION + LAND_COVER + UPSTREAM + RAIN,
}


def grid_key(lat: pd.Series, lon: pd.Series, step: float) -> pd.Series:
    """Label of the grid cell (step x step degrees) that contains each point."""
    i = np.floor(lat / step).astype(int).astype(str)
    j = np.floor(lon / step).astype(int).astype(str)
    return i + "_" + j


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["high"] = (out["no3n"] > THRESHOLD_NO3N).astype(int)
    month = pd.to_datetime(out["date"]).dt.month
    out["month_sin"] = np.sin(2 * np.pi * month / 12)
    out["month_cos"] = np.cos(2 * np.pi * month / 12)
    out["year"] = pd.to_datetime(out["date"]).dt.year
    out["station"] = grid_key(out["lat"], out["lon"], STATION_GRID_DEG)
    out["region"] = grid_key(out["lat"], out["lon"], REGION_GRID_DEG)
    return out


def load_dataset(samples_path, landcover_path, upstream_path=None, rain_path=None) -> pd.DataFrame:
    """Processed samples with features, the land cover around and upstream of each station,
    and the rain before each sample. Paths default to the files next to samples_path."""
    from pathlib import Path
    folder = Path(samples_path).parent
    df = add_features(pd.read_parquet(samples_path))
    df = df.join(pd.read_parquet(landcover_path), on="station")
    df = df.join(pd.read_parquet(upstream_path or folder / "upstream.parquet"), on="station")
    rain = pd.read_parquet(rain_path or folder / "rain.parquet")
    rain["date"] = pd.to_datetime(rain["date"])
    df["date"] = pd.to_datetime(df["date"])
    df = df.merge(rain, on=["station", "date"], how="left", validate="many_to_one")
    return df.reset_index(drop=True)


def station_history(df: pd.DataFrame, last_year: int) -> pd.DataFrame:
    """Each sample's station history: summary of the station's nitrate in all EARLIER years,
    never later than `last_year` - 1. A sample never sees its own year, so the history is
    something a monitoring team would really know when the sample is taken."""
    d = df.assign(log_n=np.log1p(df["no3n"]))
    d["log_n2"] = d["log_n"] ** 2
    per_year = d.groupby(["station", "year"]).agg(
        n=("log_n", "size"), s=("log_n", "sum"), s2=("log_n2", "sum"), h=("high", "sum")).reset_index()
    per_year = per_year[per_year["year"] < last_year]
    rows = d[["station", "year"]].copy()
    rows["year"] = rows["year"].clip(upper=last_year)
    merged = rows.reset_index().merge(per_year, on="station", suffixes=("", "_past"))
    merged = merged[merged["year_past"] < merged["year"]]
    agg = merged.groupby("index")[["n", "s", "s2", "h"]].sum()
    out = pd.DataFrame(index=df.index)
    out["hist_n"] = agg["n"]
    out["hist_mean_log"] = agg["s"] / agg["n"]
    out["hist_sd_log"] = np.sqrt(np.maximum(agg["s2"] / agg["n"] - out["hist_mean_log"] ** 2, 0))
    out["hist_high_rate"] = agg["h"] / agg["n"]
    return out
