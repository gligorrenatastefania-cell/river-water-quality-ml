"""Turn the raw GRQA files into one table: one row per nitrate sample, with the cheap
field measurements taken at the same site on the same day.

Steps
1. For each parameter, keep the median value per site and day (some sites report replicates).
2. Join temperature, pH, dissolved oxygen (DO) and DO saturation onto each nitrate sample.
3. Keep samples where temperature, pH and DO are all present (DO saturation may be missing).
4. GRQA merges five source databases, and some rivers appear in two of them. Keep one row per
   location (rounded to ~100 m) and date, preferring sources in alphabetical order.
5. Drop physically impossible values (see VALID_RANGES).
"""
import duckdb

from .config import PARAMETERS, PROCESSED, RAW_DIR, START_DATE, VALID_RANGES

COLUMN_NAMES = {"NO3N": "no3n", "TEMP": "temp", "pH": "ph", "DO": "oxygen", "DOSAT": "oxygen_sat"}


def daily_table_sql(param: str, csv_path: str) -> str:
    return f"""
        SELECT site_id, CAST(obs_date AS DATE) AS date,
               any_value(lat_wgs84) AS lat, any_value(lon_wgs84) AS lon,
               any_value(source) AS source, any_value(site_country) AS country,
               median(obs_value) AS {COLUMN_NAMES[param]}
        FROM read_csv('{csv_path}', delim=';', header=true, sample_size=-1,
                      types={{'obs_value': 'DOUBLE', 'obs_date': 'VARCHAR', 'site_id': 'VARCHAR'}})
        WHERE CAST(obs_date AS DATE) >= DATE '{START_DATE}' AND obs_value IS NOT NULL
        GROUP BY site_id, CAST(obs_date AS DATE)"""


def range_filter_sql() -> str:
    parts = []
    for col, (lo, hi) in VALID_RANGES.items():
        cond = f"{col} BETWEEN {lo} AND {hi}"
        parts.append(f"({col} IS NULL OR {cond})" if col == "oxygen_sat" else cond)
    return " AND ".join(parts)


def build(con: duckdb.DuckDBPyConnection, raw_dir=RAW_DIR):
    for p in PARAMETERS:
        con.execute(f"CREATE OR REPLACE TABLE t_{p} AS {daily_table_sql(p, str(raw_dir / f'{p}_GRQA.csv'))}")
    joins = " ".join(
        f"LEFT JOIN (SELECT site_id, date, {COLUMN_NAMES[p]} FROM t_{p}) USING (site_id, date)"
        for p in PARAMETERS[1:]
    )
    return con.sql(f"""
        SELECT site_id, source, country, lat, lon, date, no3n, temp, ph, oxygen, oxygen_sat FROM (
            SELECT *, row_number() OVER (
                PARTITION BY round(lat, 3), round(lon, 3), date ORDER BY source, site_id) AS rn
            FROM t_NO3N {joins}
            WHERE temp IS NOT NULL AND ph IS NOT NULL AND oxygen IS NOT NULL AND lat IS NOT NULL)
        WHERE rn = 1 AND {range_filter_sql()}
        ORDER BY source, site_id, date""")


def main() -> None:
    con = duckdb.connect()
    con.execute("SET threads TO 4")
    PROCESSED.parent.mkdir(parents=True, exist_ok=True)
    build(con).write_parquet(str(PROCESSED), compression="zstd")
    n, s = con.sql(f"SELECT count(*), count(DISTINCT site_id) FROM '{PROCESSED}'").fetchall()[0]
    print(f"Wrote {PROCESSED}: {n:,} samples from {s:,} sites")


if __name__ == "__main__":
    main()
