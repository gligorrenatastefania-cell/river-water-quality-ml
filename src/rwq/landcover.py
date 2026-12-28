"""Land cover around each station, from the ESA WorldCover 2021 map (10 m, CC BY 4.0).

Nitrate in rivers comes mostly from farmland and towns, so the share of cropland and built-up
land near a station is a natural predictor. To keep the download small (~400 tiles of 3 x 3
degrees), each tile is read at 1/32 of its full resolution (~300 m pixels, nearest pixel).
For every station we then compute the share of each land-cover class within 3 km and 15 km.

Outputs data/processed/landcover.parquet (one row per station).
"""
import os
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache

import numpy as np
import pandas as pd

from .config import PROCESSED, RAW_DIR

LANDCOVER = PROCESSED.parent / "landcover.parquet"
TILE_DIR = RAW_DIR / "worldcover"
URL = ("https://esa-worldcover.s3.eu-central-1.amazonaws.com/v200/2021/map/"
       "ESA_WorldCover_10m_2021_v200_{}_Map.tif")
DECIMATION = 32
N_PIX = 36000 // DECIMATION          # pixels per tile side after decimation
PIX_DEG = 3 / N_PIX
CLASSES = {"tree": 10, "grass": 30, "crop": 40, "built": 50, "water": 80, "wetland": 90}
RADII_KM = (3, 15)
WATER = 80


def tile_name(lat0: int, lon0: int) -> str:
    return f"{'N' if lat0 >= 0 else 'S'}{abs(lat0):02d}{'E' if lon0 >= 0 else 'W'}{abs(lon0):03d}"


def tile_origin(lat, lon):
    return (np.floor(np.asarray(lat) / 3) * 3).astype(int), (np.floor(np.asarray(lon) / 3) * 3).astype(int)


def fetch_tile(origin, tile_dir=TILE_DIR, n_pix=N_PIX) -> None:
    """Read one 3 x 3 degree WorldCover tile at n_pix x n_pix pixels (nearest pixel) and cache it."""
    import rasterio
    from rasterio.enums import Resampling
    path = tile_dir / f"{tile_name(*origin)}.npy"
    if path.exists():
        return
    try:
        with rasterio.open(URL.format(tile_name(*origin))) as r:
            arr = r.read(1, out_shape=(n_pix, n_pix), resampling=Resampling.nearest)
    except rasterio.errors.RasterioIOError:
        arr = np.full((n_pix, n_pix), WATER, np.uint8)   # WorldCover has no tile over open sea
    tmp = path.with_suffix(".tmp.npy")
    np.save(tmp, arr.astype(np.uint8))
    tmp.rename(path)                                       # never leave a half-written tile


@lru_cache(maxsize=64)
def load_tile(lat0: int, lon0: int):
    path = TILE_DIR / f"{tile_name(lat0, lon0)}.npy"
    return np.load(path) if path.exists() else None


def disc_values(lat: float, lon: float, radius_km: float, loader=load_tile) -> np.ndarray:
    """Land-cover codes of all pixels within radius_km of (lat, lon); 0 means no data."""
    coslat = max(np.cos(np.radians(lat)), 0.1)
    dlat, dlon = radius_km / 111.0, radius_km / (111.0 * coslat)
    la, lo = np.meshgrid(np.arange(lat + dlat, lat - dlat, -PIX_DEG),
                         np.arange(lon - dlon, lon + dlon, PIX_DEG), indexing="ij")
    inside = ((la - lat) * 111) ** 2 + ((lo - lon) * 111 * coslat) ** 2 <= radius_km ** 2
    la, lo = la[inside], lo[inside]
    t_lat, t_lon = tile_origin(la, lo)
    values = np.zeros(len(la), np.uint8)
    for a, b in set(zip(t_lat.tolist(), t_lon.tolist())):
        tile = loader(a, b)
        if tile is None:
            continue
        sel = (t_lat == a) & (t_lon == b)
        rows = np.clip(((a + 3 - la[sel]) / PIX_DEG).astype(int), 0, N_PIX - 1)
        cols = np.clip(((lo[sel] - b) / PIX_DEG).astype(int), 0, N_PIX - 1)
        values[sel] = tile[rows, cols]
    return values


def class_shares(values: np.ndarray) -> dict:
    valid = values[values > 0]
    return {name: float((valid == code).mean()) if len(valid) else np.nan for name, code in CLASSES.items()}


def station_landcover(stations: pd.DataFrame, loader=load_tile) -> pd.DataFrame:
    rows = {}
    for st, lat, lon in zip(stations.index, stations["lat"], stations["lon"]):
        rec = {}
        for r in RADII_KM:
            rec.update({f"{k}_{r}km": v for k, v in class_shares(disc_values(lat, lon, r, loader)).items()})
        rows[st] = rec
    return pd.DataFrame.from_dict(rows, orient="index").rename_axis("station")


def main() -> None:
    from .features import add_features
    df = add_features(pd.read_parquet(PROCESSED))
    stations = df.groupby("station").agg(lat=("lat", "mean"), lon=("lon", "mean"))
    TILE_DIR.mkdir(parents=True, exist_ok=True)
    margin_lat, margin_lon = 0.25, 0.35   # 15 km buffers can cross into the next tile
    tiles = set()
    for dlat in (-margin_lat, 0, margin_lat):
        for dlon in (-margin_lon, 0, margin_lon):
            tiles |= set(zip(*[x.tolist() for x in tile_origin(stations["lat"] + dlat, stations["lon"] + dlon)]))
    print(f"Fetching {len(tiles)} WorldCover tiles at 1/{DECIMATION} resolution ...")
    with ThreadPoolExecutor(16) as ex:
        list(ex.map(fetch_tile, sorted(tiles)))
    out = station_landcover(stations.sort_values(["lat", "lon"]))
    out.to_parquet(LANDCOVER, compression="zstd")
    print(f"Wrote {LANDCOVER}: {len(out):,} stations")


if __name__ == "__main__":
    main()
