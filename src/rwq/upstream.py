"""Land cover of the whole area that drains into each station.

A circle around a station misses where the water comes from. Here we follow the river network
upstream: MERIT Hydro IHU (Eilander et al. 2021, ODC-BY) gives the flow direction of every
5 arc-minute cell (~10 km). WorldCover land cover is summarised to the same grid, and the
shares of cropland, built-up land, tree cover and grassland are accumulated down the network,
so every cell knows the land cover of everything upstream of it. Each station takes the values
of the cell it falls in, plus the size of that cell's upstream area.

Limitation: at ~10 km resolution a station on a small stream inherits the catchment of the
largest river in its cell.

Outputs data/processed/upstream.parquet (one row per station).
"""
import urllib.request
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd

from .config import PROCESSED, RAW_DIR
from .landcover import fetch_tile

UPSTREAM = PROCESSED.parent / "upstream.parquet"
HYDRO_DIR = RAW_DIR / "merit_ihu"
TILE_DIR = RAW_DIR / "worldcover_upstream"
MERIT_URL = "https://zenodo.org/records/7936280/files/{}?download=1"
CELLS_PER_TILE = 36       # 3 degrees / 5 arc-minutes
PIX_PER_CELL = 15         # WorldCover pixels summarised per 5' cell (1/180 degree each)
CLASSES = {"tree": 10, "grass": 30, "crop": 40, "built": 50}


def download_hydro() -> None:
    HYDRO_DIR.mkdir(parents=True, exist_ok=True)
    for name in ("05min_flwdir.tif", "05min_uparea.tif"):
        path = HYDRO_DIR / name
        if not path.exists():
            urllib.request.urlretrieve(MERIT_URL.format(name), path)


def load_network():
    import pyflwdir
    import rasterio
    with rasterio.open(HYDRO_DIR / "05min_flwdir.tif") as r:
        flwdir, transform = r.read(1), r.transform
    with rasterio.open(HYDRO_DIR / "05min_uparea.tif") as r:
        uparea = r.read(1)
    flw = pyflwdir.from_array(flwdir, ftype="d8", transform=transform, latlon=True, cache=True)
    return flw, transform, uparea


def station_cells(transform, lat, lon):
    import rasterio
    rows, cols = rasterio.transform.rowcol(transform, np.asarray(lon), np.asarray(lat))
    return np.asarray(rows), np.asarray(cols)


def tiles_upstream(flw, transform, rows, cols) -> list:
    """WorldCover tiles that intersect the area draining to any station."""
    width = flw.shape[1]
    basins = flw.basins(idxs=rows * width + cols, ids=np.arange(1, len(rows) + 1, dtype=np.uint32))
    rr, cc = np.nonzero(basins > 0)
    lat = transform.f + (rr + 0.5) * transform.e
    lon = transform.c + (cc + 0.5) * transform.a
    return sorted(set(zip((np.floor(lat / 3) * 3).astype(int).tolist(), (np.floor(lon / 3) * 3).astype(int).tolist())))


def class_counts_on_grid(shape, transform, tiles) -> dict:
    """Pixel counts per land-cover class in every 5' cell, from the cached tiles."""
    counts = {k: np.zeros(shape) for k in list(CLASSES) + ["valid"]}
    top = transform.f
    for lat0, lon0 in tiles:
        path = TILE_DIR / f"{tile_name_of(lat0, lon0)}.npy"
        r0 = int(round((top - (lat0 + 3)) * 12))
        c0 = int(round((lon0 - transform.c) * 12))
        if not path.exists() or r0 < 0 or r0 + CELLS_PER_TILE > shape[0]:
            continue
        a = np.load(path).reshape(CELLS_PER_TILE, PIX_PER_CELL, CELLS_PER_TILE, PIX_PER_CELL)
        block = (slice(r0, r0 + CELLS_PER_TILE), slice(c0, c0 + CELLS_PER_TILE))
        counts["valid"][block] += (a > 0).sum(axis=(1, 3))
        for name, code in CLASSES.items():
            counts[name][block] += (a == code).sum(axis=(1, 3))
    return counts


def tile_name_of(lat0, lon0):
    from .landcover import tile_name
    return tile_name(lat0, lon0)


def upstream_shares(flw, transform, counts, rows, cols) -> pd.DataFrame:
    """Area-weighted share of each class over everything upstream of each station's cell."""
    import pyflwdir
    h, w = flw.shape
    lats = transform.f + (np.arange(h) + 0.5) * transform.e
    lons = transform.c + (np.arange(w) + 0.5) * transform.a
    cell_km2 = pyflwdir.gis_utils.reggrid_area(lats, lons) / 1e6
    km2_per_pixel = np.where(counts["valid"] > 0, cell_km2 / np.maximum(counts["valid"], 1), 0)
    valid_up = flw.accuflux(counts["valid"] * km2_per_pixel, nodata=-9999)[rows, cols]
    out = {}
    for name in CLASSES:
        up = flw.accuflux(counts[name] * km2_per_pixel, nodata=-9999)[rows, cols]
        out[f"{name}_upstream"] = np.where(valid_up > 0, up / np.maximum(valid_up, 1e-9), np.nan)
    return pd.DataFrame(out)


def main() -> None:
    from .features import add_features
    df = add_features(pd.read_parquet(PROCESSED))
    stations = df.groupby("station").agg(lat=("lat", "mean"), lon=("lon", "mean"))
    download_hydro()
    flw, transform, uparea = load_network()
    rows, cols = station_cells(transform, stations["lat"], stations["lon"])
    tiles = tiles_upstream(flw, transform, rows, cols)
    TILE_DIR.mkdir(parents=True, exist_ok=True)
    print(f"Fetching {len(tiles)} WorldCover tiles for the upstream areas ...")
    with ThreadPoolExecutor(32) as ex:
        list(ex.map(lambda t: fetch_tile(t, TILE_DIR, CELLS_PER_TILE * PIX_PER_CELL), tiles))
    counts = class_counts_on_grid(flw.shape, transform, tiles)
    out = upstream_shares(flw, transform, counts, rows, cols)
    out.index = stations.index
    out["log10_upstream_km2"] = np.log10(np.maximum(uparea[rows, cols], 1e-3))
    out.to_parquet(UPSTREAM, compression="zstd")
    print(f"Wrote {UPSTREAM}: {len(out):,} stations")


if __name__ == "__main__":
    main()
