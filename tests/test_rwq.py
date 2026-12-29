import duckdb
import numpy as np
import pandas as pd
import pytest

from rwq.build_dataset import build
from rwq.config import THRESHOLD_NO3N
from rwq.evaluate import recall_cutoff, screening
from rwq.features import add_features, grid_key, station_history

HEADER = ("obs_id;lat_wgs84;lon_wgs84;obs_date;site_id;site_country;source;obs_value\n")


def write_param(path, rows):
    path.write_text(HEADER + "".join(";".join(map(str, r)) + "\n" for r in rows))


def test_threshold_is_25_mg_nitrate_as_nitrogen():
    assert THRESHOLD_NO3N == pytest.approx(5.647, abs=0.001)


def test_grid_key_groups_nearby_points_and_splits_distant_ones():
    lat = pd.Series([45.001, 45.004, 46.0])
    lon = pd.Series([25.001, 25.002, 25.0])
    k = grid_key(lat, lon, 0.01)
    assert k[0] == k[1] and k[0] != k[2]


def test_station_history_never_uses_the_same_or_later_years():
    df = pd.DataFrame({
        "lat": [45.0] * 4, "lon": [25.0] * 4,
        "date": ["2010-05-01", "2011-05-01", "2012-05-01", "2014-05-01"],
        "no3n": [1.0, 10.0, 100.0, 1000.0],
    })
    d = add_features(df)
    h = station_history(d, last_year=2013)
    assert np.isnan(h.loc[0, "hist_n"])                         # no earlier year
    assert h.loc[1, "hist_n"] == 1                              # only 2010
    assert h.loc[1, "hist_mean_log"] == pytest.approx(np.log1p(1.0))
    assert h.loc[3, "hist_n"] == 3                              # 2010-2012, never 2014 itself
    assert h.loc[3, "hist_high_rate"] == pytest.approx(2 / 3)


def test_recall_cutoff_reaches_target_recall():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 1000)
    s = rng.random(1000) + y
    c = recall_cutoff(y, s, 0.9)
    assert screening(y, s, c)["recall"] >= 0.9


def test_build_joins_same_day_and_drops_duplicates_and_bad_values(tmp_path):
    a, b = ("A", "45.0;25.0"), ("B", "45.00001;25.00001")   # same place in two databases
    rows = {
        "NO3N": [(1, *a[1].split(";"), "2015-01-01", "A", "RO", "WATERBASE", 3.0),
                 (2, *b[1].split(";"), "2015-01-01", "B", "RO", "GEMSTAT", 3.0),
                 (3, *a[1].split(";"), "2015-02-01", "A", "RO", "WATERBASE", 4.0)],
        "TEMP": [(1, *a[1].split(";"), "2015-01-01", "A", "RO", "WATERBASE", 5.0),
                 (2, *b[1].split(";"), "2015-01-01", "B", "RO", "GEMSTAT", 5.0),
                 (3, *a[1].split(";"), "2015-02-01", "A", "RO", "WATERBASE", 99.0)],   # impossible
        "pH": [(1, *a[1].split(";"), d, s, "RO", src, 7.5) for d, s, src in
               [("2015-01-01", "A", "WATERBASE"), ("2015-01-01", "B", "GEMSTAT"), ("2015-02-01", "A", "WATERBASE")]],
        "DO": [(1, *a[1].split(";"), d, s, "RO", src, 9.0) for d, s, src in
               [("2015-01-01", "A", "WATERBASE"), ("2015-01-01", "B", "GEMSTAT"), ("2015-02-01", "A", "WATERBASE")]],
        "DOSAT": [],
    }
    for p, r in rows.items():
        write_param(tmp_path / f"{p}_GRQA.csv", r)
    out = build(duckdb.connect(), raw_dir=tmp_path).df()
    assert len(out) == 1                       # duplicate merged, impossible temperature dropped
    assert out.loc[0, "source"] == "GEMSTAT"   # alphabetical preference among duplicates
    assert out.loc[0, "temp"] == 5.0 and np.isnan(out.loc[0, "oxygen_sat"])


def test_landcover_disc_reads_the_right_pixels():
    from rwq.landcover import N_PIX, class_shares, disc_values
    tile = np.full((N_PIX, N_PIX), 10, np.uint8)       # all forest
    tile[: N_PIX // 2, :] = 40                          # northern half of the tile is cropland
    loader = lambda a, b: tile if (a, b) == (45, 24) else None
    north = class_shares(disc_values(47.5, 25.5, 3, loader))
    south = class_shares(disc_values(45.5, 25.5, 3, loader))
    assert north["crop"] == 1.0 and south["tree"] == 1.0
    edge = disc_values(48.0, 25.5, 3, loader)          # half the disc lies in a tile with no data
    assert 0.4 < (edge == 0).mean() < 0.6
    assert class_shares(edge)["crop"] == 1.0           # no-data pixels are ignored


def test_rain_windows_exclude_the_sample_day():
    from rwq.rain import window_features
    daily = np.zeros((40, 2))
    daily[:, 0] = np.arange(40)           # station 0: day i has i mm of rain
    daily[:, 1] = np.nan                  # station 1: outside the rain grid
    f = window_features(daily, np.array([35, 35]), np.array([0, 1]))
    assert f.loc[0, "rain_1d"] == 34                      # only the day before
    assert f.loc[0, "rain_3d"] == 32 + 33 + 34
    assert f.loc[0, "rain_30d"] == sum(range(5, 35))
    assert f.loc[1].isna().all()


def test_upstream_shares_accumulate_down_the_river():
    import pyflwdir
    from affine import Affine
    from rwq.upstream import upstream_features
    # two identical rows of three cells flowing east (D8 code 1) into an outlet (code 0)
    flw = pyflwdir.from_array(np.array([[1, 1, 0], [1, 1, 0]], np.uint8), ftype="d8",
                              transform=Affine(1, 0, 0, 0, -1, 2), latlon=True)
    landcover = np.array([[40, 10, 10], [40, 10, 10]], np.uint8)   # cropland at the head, forest below
    out = upstream_features(flw, flw.transform, landcover, np.array([0, 0]), np.array([0, 2]))
    assert out.loc[0, "crop_upstream"] == pytest.approx(1.0)       # head cell sees only itself
    assert 0.3 < out.loc[1, "crop_upstream"] < 0.35                 # outlet sees all three cells
    assert out.loc[1, "log10_upstream_km2"] > out.loc[0, "log10_upstream_km2"]


def test_landcover_grid_places_tiles_on_the_30s_grid(tmp_path, monkeypatch):
    from affine import Affine
    from rwq import upstream
    tile = np.full((upstream.TILE_PIX, upstream.TILE_PIX), 40, np.uint8)
    tile[: upstream.TILE_PIX // 2] = 10                              # north half forest
    np.save(tmp_path / "N45E024.npy", tile)
    monkeypatch.setattr(upstream, "TILE_DIR", tmp_path)
    transform = Affine(1 / 120, 0, 24, 0, -1 / 120, 48)              # window 45-48N, 24-27E
    grid = upstream.landcover_grid((360, 360), transform, [(45, 24)])
    assert (grid[:180] == 10).all() and (grid[180:] == 40).all()


def test_lab_share_at_recall():
    from rwq.comparisons import continent, lab_share_at_recall
    y = np.array([1, 1, 0, 0, 0, 0, 0, 0, 0, 1])
    p = np.array([.9, .8, .7, .1, .1, .1, .1, .1, .1, .6])
    assert lab_share_at_recall(y, p, 0.9) == pytest.approx(0.4)    # top 4 contain all 3 positives
    c = continent(pd.Series([45.0, 48.0, 20.0, 25.0]), pd.Series([25.0, -100.0, -100.0, 80.0]))
    assert list(c) == ["Europe", "USA and Canada", "Latin America", "South Asia"]
