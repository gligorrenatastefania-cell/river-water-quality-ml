"""Rain before each sample, from PERSIANN-CDR daily precipitation (NOAA Climate Data Record,
0.25 degree, 60S-60N, 1983 onwards; public AWS bucket noaa-cdr-precip-persiann-pds).

Rain washes nitrate out of fields into rivers, and a long dry spell lets it build up in the
soil. For every sample we compute the rain that fell at the station's grid cell in the 1, 3, 7
and 30 days before the sample day (the sample day itself is excluded), the station's normal
30-day total, and how wet the last 30 days were compared with that normal.
Stations north of 60N or south of 60S get no rain values (the model treats them as missing).

Only the ~24,000 station pixels of each daily file are kept, so the download (~12 GB in
total) is never stored. Outputs data/processed/rain.parquet (one row per station and sample day).
"""
import re
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed

import numpy as np
import pandas as pd

from .config import PROCESSED, RAW_DIR

RAIN = PROCESSED.parent / "rain.parquet"
DAILY_DIR = RAW_DIR / "persiann_station_pixels"
BUCKET = "https://noaa-cdr-precip-persiann-pds.s3.amazonaws.com/"
FIRST_DAY, LAST_DAY = "1989-11-01", "2023-10-31"
WINDOWS = (1, 3, 7, 30)


def list_files(year: int) -> list:
    keys, token = [], None
    while True:
        url = BUCKET + f"?list-type=2&prefix=data/{year}/"
        if token:
            url += "&continuation-token=" + urllib.parse.quote(token)
        xml = urllib.request.urlopen(url).read().decode()
        keys += re.findall(r"<Key>([^<]+)</Key>", xml)
        m = re.search(r"<NextContinuationToken>([^<]+)</NextContinuationToken>", xml)
        if not m:
            return keys
        token = m.group(1)


def pixel_index(lat_axis, lat, lon):
    """Row/column of the 0.25 degree cell containing each point (lat axis runs north to south)."""
    rows = np.clip(np.round((lat_axis[0] - lat) / 0.25).astype(int), 0, len(lat_axis) - 1)
    cols = np.clip(np.floor((np.asarray(lon) % 360) / 0.25).astype(int), 0, 1439)
    return rows, cols


def download(stations: pd.DataFrame) -> None:
    import netCDF4   # HDF5 is not thread-safe: download in threads, decode in this thread only
    DAILY_DIR.mkdir(parents=True, exist_ok=True)
    files = {k.split("_")[2]: k for y in range(int(FIRST_DAY[:4]), int(LAST_DAY[:4]) + 1) for k in list_files(y)}
    days = [d.strftime("%Y%m%d") for d in pd.date_range(FIRST_DAY, LAST_DAY)]
    todo = [d for d in days if d in files and not (DAILY_DIR / f"{d}.npy").exists()]
    lat, lon = stations["lat"].to_numpy(), stations["lon"].to_numpy()
    outside = np.abs(lat) > 60

    def fetch(day):
        for _ in range(4):
            try:
                return day, urllib.request.urlopen(BUCKET + files[day], timeout=60).read()
            except OSError:
                pass
        raise RuntimeError(f"could not download PERSIANN-CDR for {day}")

    index = None
    with ThreadPoolExecutor(32) as ex:
        for fut in as_completed([ex.submit(fetch, d) for d in todo]):
            day, payload = fut.result()
            ds = netCDF4.Dataset("in-memory.nc", memory=payload)
            if index is None:
                r, c = pixel_index(ds.variables["lat"][:], lat, lon)
                index = (c, r)                  # stored as (time, lon, lat)
            values = np.ma.filled(ds.variables["precipitation"][0], np.nan).astype(np.float32)[index]
            ds.close()
            values[outside] = np.nan
            np.save(DAILY_DIR / f"{day}.npy", values)


def window_features(daily: np.ndarray, day_index: np.ndarray, station_index: np.ndarray) -> pd.DataFrame:
    """daily: days x stations (mm, NaN = missing). Totals over the k days before each sample day."""
    daily = np.where(daily < 0, np.nan, daily)
    cum = np.vstack([np.zeros((1, daily.shape[1])), np.cumsum(np.nan_to_num(daily), axis=0)])
    normal_30d = np.nanmean(np.where(np.isnan(daily).all(axis=0), 0, daily), axis=0) * 30
    normal_30d[np.isnan(daily).all(axis=0)] = np.nan
    ok = (day_index >= max(WINDOWS)) & (day_index < daily.shape[0])
    out = {}
    for k in WINDOWS:
        v = np.full(len(day_index), np.nan)
        v[ok] = cum[day_index[ok], station_index[ok]] - cum[day_index[ok] - k, station_index[ok]]
        out[f"rain_{k}d"] = v
    normal = normal_30d[station_index]
    out["rain_normal_30d"] = normal
    out["rain_30d_vs_normal"] = out["rain_30d"] / np.maximum(normal, 1)
    res = pd.DataFrame(out)
    res.loc[np.isnan(normal), :] = np.nan
    return res


def main() -> None:
    from .features import add_features
    df = add_features(pd.read_parquet(PROCESSED))
    stations = df.groupby("station").agg(lat=("lat", "mean"), lon=("lon", "mean"))
    download(stations)
    days = pd.date_range(FIRST_DAY, LAST_DAY)
    daily = np.full((len(days), len(stations)), np.nan, np.float32)
    for i, d in enumerate(days):
        path = DAILY_DIR / f"{d.strftime('%Y%m%d')}.npy"
        if path.exists():
            daily[i] = np.load(path)
    day_index = (pd.to_datetime(df["date"]) - days[0]).dt.days.to_numpy()
    feats = window_features(daily, day_index, stations.index.get_indexer(df["station"]))
    out = pd.concat([df[["station", "date"]].reset_index(drop=True), feats], axis=1)
    out = out.drop_duplicates(["station", "date"])     # rain depends only on station and day
    out.to_parquet(RAIN, compression="zstd")
    print(f"Wrote {RAIN}: {len(out):,} station-days, rain missing for {feats['rain_7d'].isna().mean():.1%}")


if __name__ == "__main__":
    main()
