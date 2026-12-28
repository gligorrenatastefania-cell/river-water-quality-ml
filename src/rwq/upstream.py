"""Land cover of the whole area that drains into each station.

A circle around a station misses where the water comes from. Here we follow the river network
upstream: MERIT Hydro IHU (Eilander et al. 2021, ODC-BY) gives the flow direction of every
30 arc-second cell (~1 km). Each cell gets the land-cover class of the ESA WorldCover pixel at
its centre; the area of each class is then accumulated down the network, so every cell knows
the land cover of everything upstream of it. A station takes the values of the cell it falls
in, plus the size of that cell's upstream area.

The global 1 km grid is too big to hold in memory at once, so it is processed in five
continental windows whose edges lie in the sea; a station is handled in the window that
contains it with at least 1 degree to spare.

Checked against the 10,781 stations for which GRQA reports a catchment area: 57% of the
computed areas are within a factor of 2 (72% for catchments under 100 km2), against 37% (24%)
with the 10 km version of the same network.

Outputs data/processed/upstream.parquet (one row per station).
"""
import urllib.request
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd

from .config import PROCESSED, RAW_DIR
from .landcover import fetch_tile, tile_name

UPSTREAM = PROCESSED.parent / "upstream.parquet"
HYDRO_DIR = RAW_DIR / "merit_ihu"
TILE_DIR = RAW_DIR / "worldcover_upstream"
FLWDIR = "30sec_flwdir.tif"
MERIT_URL = "https://zenodo.org/records/7936280/files/{}?download=1"
CELLS_PER_DEG = 120
TILE_PIX = 540                       # WorldCover pixels per 3-degree tile in the cache
CLASSES = {"tree": 10, "grass": 30, "crop": 40, "built": 50}
# (lat_min, lat_max, lon_min, lon_max); edges lie in oceans so no river is cut
WINDOWS = {
    "north_america": (7, 75, -170, -50),
    "south_america": (-60, 13, -85, -30),
    "europe_africa": (-36, 72, -30, 60),
    "asia": (-12, 56, 58, 150),
    "oceania": (-48, -9, 110, 180),
}


def download_hydro() -> None:
    HYDRO_DIR.mkdir(parents=True, exist_ok=True)
    path = HYDRO_DIR / FLWDIR
    if not path.exists():
        urllib.request.urlretrieve(MERIT_URL.format(FLWDIR), path)


def assign_windows(stations: pd.DataFrame) -> pd.Series:
    which = pd.Series(None, index=stations.index, dtype=object)
    for name, (la0, la1, lo0, lo1) in WINDOWS.items():
        inside = stations["lat"].between(la0 + 1, la1 - 1) & stations["lon"].between(lo0 + 1, lo1 - 1)
        which[which.isna() & inside] = name
    return which


def read_network(bounds):
    import pyflwdir
    import rasterio
    from rasterio.windows import from_bounds
    la0, la1, lo0, lo1 = bounds
    with rasterio.open(HYDRO_DIR / FLWDIR) as r:
        win = from_bounds(lo0, la0, lo1, la1, r.transform).round_offsets().round_lengths()
        flwdir, transform = r.read(1, window=win), r.window_transform(win)
    flw = pyflwdir.from_array(flwdir, ftype="d8", transform=transform, latlon=True, cache=False)
    return flw, transform


def tile_origins(bounds):
    la0, la1, lo0, lo1 = bounds
    return [(a, b) for a in range(int(np.floor(la0 / 3) * 3), la1, 3)
            for b in range(int(np.floor(lo0 / 3) * 3), lo1, 3)]


def needed_tiles(flw, transform, rows, cols) -> list:
    """Tiles that intersect the area draining to any of the given cells."""
    basins = flw.basins(idxs=rows * flw.shape[1] + cols, ids=np.arange(1, len(rows) + 1, dtype=np.uint32))
    rr, cc = np.nonzero(basins > 0)
    lat = transform.f + (rr + 0.5) * transform.e
    lon = transform.c + (cc + 0.5) * transform.a
    return sorted(set(zip((np.floor(lat / 3) * 3).astype(int).tolist(), (np.floor(lon / 3) * 3).astype(int).tolist())))


def landcover_grid(shape, transform, origins) -> np.ndarray:
    """WorldCover class at the centre of every 30" cell (0 = no data)."""
    grid = np.zeros(shape, np.uint8)
    n = 3 * CELLS_PER_DEG
    pick = np.floor((np.arange(n) + 0.5) * TILE_PIX / n).astype(int)
    for lat0, lon0 in origins:
        path = TILE_DIR / f"{tile_name(lat0, lon0)}.npy"
        if not path.exists():
            continue
        tile = np.load(path)[np.ix_(pick, pick)]
        r0 = int(round((transform.f - (lat0 + 3)) * CELLS_PER_DEG))
        c0 = int(round((lon0 - transform.c) * CELLS_PER_DEG))
        rs, cs = max(r0, 0), max(c0, 0)
        re_, ce = min(r0 + n, shape[0]), min(c0 + n, shape[1])
        if rs < re_ and cs < ce:
            grid[rs:re_, cs:ce] = tile[rs - r0:re_ - r0, cs - c0:ce - c0]
    return grid


def upstream_features(flw, transform, landcover, rows, cols) -> pd.DataFrame:
    import pyflwdir
    h, w = flw.shape
    lats = transform.f + (np.arange(h) + 0.5) * transform.e
    lons = transform.c + (np.arange(w) + 0.5) * transform.a
    cell_km2 = (pyflwdir.gis_utils.reggrid_area(lats, lons) / 1e6).astype(np.float32)
    up_km2 = flw.accuflux(cell_km2, nodata=-9999)[rows, cols]
    valid = flw.accuflux((landcover > 0) * cell_km2, nodata=-9999)[rows, cols]
    out = {}
    for name, code in CLASSES.items():
        acc = flw.accuflux((landcover == code) * cell_km2, nodata=-9999)[rows, cols]
        out[f"{name}_upstream"] = np.where(valid > 0, acc / np.maximum(valid, 1e-9), np.nan)
    out["log10_upstream_km2"] = np.log10(np.maximum(up_km2, 1e-3))
    return pd.DataFrame(out)


def main() -> None:
    import rasterio
    from .features import add_features
    df = add_features(pd.read_parquet(PROCESSED))
    stations = df.groupby("station").agg(lat=("lat", "mean"), lon=("lon", "mean"))
    download_hydro()
    TILE_DIR.mkdir(parents=True, exist_ok=True)
    which = assign_windows(stations)
    parts = []
    for name, bounds in WINDOWS.items():
        sel = stations[which == name]
        if sel.empty:
            continue
        flw, transform = read_network(bounds)
        rows, cols = (np.asarray(x) for x in rasterio.transform.rowcol(transform, sel["lon"].to_numpy(), sel["lat"].to_numpy()))
        tiles = needed_tiles(flw, transform, rows, cols)
        with ThreadPoolExecutor(32) as ex:
            list(ex.map(lambda t: fetch_tile(t, TILE_DIR, TILE_PIX), tiles))
        lc = landcover_grid(flw.shape, transform, tile_origins(bounds))
        feats = upstream_features(flw, transform, lc, rows, cols)
        feats.index = sel.index
        parts.append(feats)
        print(f"{name}: {len(sel):,} stations, {len(tiles)} WorldCover tiles", flush=True)
        del flw, lc
    out = pd.concat(parts).reindex(stations.index)
    out.to_parquet(UPSTREAM, compression="zstd")
    print(f"Wrote {UPSTREAM}: {out['crop_upstream'].notna().sum():,} of {len(out):,} stations")


if __name__ == "__main__":
    main()
