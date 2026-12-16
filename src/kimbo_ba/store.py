"""AP1.1: convert every bundle once to Parquet; read series; per-datapoint statistics; silent hours per bundle."""
import json
from pathlib import Path

import duckdb
import pandas as pd

CSV_COLUMNS = "{'timestamp_ms':'BIGINT','iso_utc':'VARCHAR','value':'DOUBLE'}"
PARQUET_FORMAT = 2          # raise when the conversion changes; every cached Parquet file is then rebuilt


def bundle_fingerprint(g: pd.DataFrame) -> str:
    """What a cached bundle file was built from: format version plus the sorted source fingerprints of its parts
    (see discover.file_fingerprint / dir_fingerprint; without them, the part folders)."""
    src = sorted(g.fingerprint) if "fingerprint" in g else sorted(str(d) for d in g.dir)
    return json.dumps([PARQUET_FORMAT, src])


def raw_parquet_path(work: Path, bundle: str) -> Path:
    return work / "raw" / f"{bundle}.parquet"


def build_parquet(parts: pd.DataFrame, work: Path, force: bool = False) -> pd.DataFrame:
    """One Parquet file per bundle (site x trade) from all its parts. A sample that appears in several parts
    (same datapoint and timestamp, e.g. the 30-day export and a monthly file) is kept once; the counts of such
    duplicates and of duplicates whose values disagree are returned for the quality report."""
    (work / "raw").mkdir(parents=True, exist_ok=True)
    con = _duck(work)
    out = []
    for bundle, g in parts.groupby("bundle", sort=False):
        target = raw_parquet_path(work, bundle)
        stats_file = target.with_suffix(".json")
        fp = bundle_fingerprint(g)
        stale = force or not target.exists() or not stats_file.exists() \
            or json.loads(stats_file.read_text()).get("fingerprint") != fp     # sources changed: rebuild
        if stale and len(g) == 1:
            # one part (e.g. a stitched bundle, already free of duplicates): no de-duplication pass, which would
            # need the whole bundle in memory (10018 air of the student dataset: about 159 million rows)
            glob = (Path(g.dir.iloc[0]) / "series" / "*.csv").as_posix()
            con.execute(f"""
                COPY (SELECT regexp_extract(filename, '([0-9a-fA-F-]{{36}})\\.csv$', 1) AS datapoint_id,
                             timestamp_ms, value
                      FROM read_csv('{glob}', filename = true, header = true, columns = {CSV_COLUMNS})
                      ORDER BY datapoint_id, timestamp_ms)
                TO '{target.as_posix()}' (FORMAT PARQUET, COMPRESSION ZSTD)""")
            n_in = con.execute(f"SELECT count(*) FROM '{target.as_posix()}'").fetchone()[0]
            stats_file.write_text(json.dumps({"rows_in": int(n_in), "duplicates": None, "conflicts": None,
                                              "parts": 1, "fingerprint": fp}))
        elif stale:
            globs = ", ".join(f"'{(Path(d) / 'series' / '*.csv').as_posix()}'" for d in g.dir)
            con.execute(f"""
                CREATE OR REPLACE TEMP TABLE t AS
                SELECT regexp_extract(filename, '([0-9a-fA-F-]{{36}})\\.csv$', 1) AS datapoint_id, timestamp_ms, value
                FROM read_csv([{globs}], filename = true, header = true, columns = {CSV_COLUMNS})""")
            n_in, dup, conflict = con.execute("""
                SELECT (SELECT count(*) FROM t),
                       (SELECT count(*) - count(DISTINCT (datapoint_id, timestamp_ms)) FROM t),
                       (SELECT count(*) FROM (SELECT 1 FROM t GROUP BY datapoint_id, timestamp_ms
                                              HAVING count(DISTINCT value) > 1))""").fetchone()
            con.execute(f"""
                COPY (SELECT datapoint_id, timestamp_ms, max(value) AS value FROM t
                      GROUP BY datapoint_id, timestamp_ms ORDER BY datapoint_id, timestamp_ms)
                TO '{target.as_posix()}' (FORMAT PARQUET, COMPRESSION ZSTD)""")
            con.execute("DROP TABLE t")
            stats_file.write_text(json.dumps({"rows_in": int(n_in), "duplicates": int(dup),
                                              "conflicts": int(conflict), "parts": int(len(g)), "fingerprint": fp}))
        st = json.loads(stats_file.read_text())
        n = con.execute(f"SELECT count(*) FROM '{target.as_posix()}'").fetchone()[0]
        out.append({"bundle": bundle, "parquet": str(target), "parts": st["parts"], "rows_in": st["rows_in"],
                    "duplicates_dropped": st["duplicates"], "conflicting_duplicates": st["conflicts"],
                    "rows": n, "size_mb": round(target.stat().st_size / 1e6, 1)})
    return pd.DataFrame(out)


def _duck(work: Path) -> duckdb.DuckDBPyConnection:
    """In-memory DuckDB that spills large sorts and aggregations to <work>/duckdb_tmp instead of failing."""
    con = duckdb.connect()
    tmp = work / "duckdb_tmp"
    tmp.mkdir(parents=True, exist_ok=True)
    con.execute(f"SET temp_directory = '{tmp.as_posix()}'")
    con.execute("SET preserve_insertion_order = false")
    return con


def connect(work: Path) -> duckdb.DuckDBPyConnection:
    con = _duck(work)
    files = sorted((work / "raw").glob("*.parquet"))
    lst = ", ".join(f"'{f.as_posix()}'" for f in files)
    con.execute(f"CREATE OR REPLACE VIEW obs AS SELECT * FROM read_parquet([{lst}], filename = true)")
    return con


def datapoint_stats(con, batch_rows: int = 5_000_000) -> pd.DataFrame:
    """n, distinct values, share of exact zeros, share of near-zero non-zero values, median sampling gap.

    Computed in batches of consecutive datapoint ids (about batch_rows samples each): the window function and
    the median over all samples at once ran out of memory on the student data (about 199 million samples,
    9.3 GB DuckDB limit). The Parquet files are sorted by datapoint_id, so a range filter only reads the row
    groups of the batch. Same result as one pass."""
    counts = con.execute("SELECT datapoint_id, count(*) AS n FROM obs GROUP BY datapoint_id "
                         "ORDER BY datapoint_id").df()
    batches, cur, size = [], [], 0
    for i, n in zip(counts.datapoint_id, counts.n):
        if cur and size + n > batch_rows:
            batches.append((cur[0], cur[-1]))
            cur, size = [], 0
        cur.append(i)
        size += n
    if cur:
        batches.append((cur[0], cur[-1]))
    out = []
    for lo, hi in batches:
        out.append(con.execute("""
            WITH g AS (
                SELECT datapoint_id, value,
                       (timestamp_ms - lag(timestamp_ms) OVER (PARTITION BY datapoint_id ORDER BY timestamp_ms)) / 1000.0 AS gap_s
                FROM obs WHERE datapoint_id BETWEEN ? AND ?)
            SELECT datapoint_id,
                   count(*)                                              AS n,
                   count(DISTINCT value)                                 AS n_distinct,
                   avg(CASE WHEN value = 0 THEN 1.0 ELSE 0.0 END)        AS zero_share,
                   avg(CASE WHEN value <> 0 AND abs(value) < 1 THEN 1.0 ELSE 0.0 END) AS near_zero_share,
                   median(gap_s)                                         AS median_gap_s
            FROM g GROUP BY datapoint_id""", [lo, hi]).df())
    cols = ["datapoint_id", "n", "n_distinct", "zero_share", "near_zero_share", "median_gap_s"]
    return pd.concat(out, ignore_index=True) if out else pd.DataFrame(columns=cols)


def read_series(con, ids) -> pd.DataFrame:
    ids = list(dict.fromkeys(ids))
    if not ids:
        return pd.DataFrame(columns=["datapoint_id", "ts", "value"])
    con.execute("CREATE OR REPLACE TEMP TABLE want (datapoint_id VARCHAR)")
    con.executemany("INSERT INTO want VALUES (?)", [(i,) for i in ids])
    lo, hi = min(ids), max(ids)          # range filter: the Parquet files are sorted by datapoint_id (row-group pruning)
    r = con.execute("""SELECT o.datapoint_id, o.timestamp_ms, o.value FROM obs o
                       JOIN want w USING (datapoint_id)
                       WHERE o.datapoint_id BETWEEN ? AND ?
                       ORDER BY o.datapoint_id, o.timestamp_ms""", [lo, hi]).df()
    r["ts"] = pd.to_datetime(r.timestamp_ms, unit="ms", utc=True)
    return r.drop(columns="timestamp_ms")


def iter_series(con, ids, chunk: int = 40):
    """Yield (datapoint_id, raw series indexed by UTC timestamp) for every id, reading `chunk` ids at a time,
    so that never all series are in memory at once (student data: about 199 million samples). An id without
    samples yields an empty series."""
    ids = sorted({i for i in ids if isinstance(i, str)})
    for k in range(0, len(ids), chunk):
        part = ids[k:k + chunk]
        df = read_series(con, part)
        got = {i: g.set_index("ts").value for i, g in df.groupby("datapoint_id")}
        for i in part:
            yield i, got.get(i, pd.Series(dtype=float, index=pd.DatetimeIndex([], tz="UTC")))


def silence_ignore_ids(dp: pd.DataFrame, property_types) -> set:
    """Datapoints left out of the silence check: the series of the given property types (cleaning.yaml
    outage.silence_ignore_property_types; v2.0: WeatherOutdoorTemperature, the provider's weather feed)."""
    return set(dp.loc[dp.property_type.isin(list(property_types)), "datapoint_id"])


def silent_hours(work: Path, bundles: pd.DataFrame, window, ignore_ids=()) -> pd.DataFrame:
    """UTC hours in which no datapoint of a bundle writes a sample (AP1.11), not counting the samples of
    ignore_ids. Student Datasets v2.0 add a weather series to every bundle that comes from the provider's weather
    feed, not from the building, and keeps reporting during a building outage; counted, it would leave no silent
    hour and the silent-hour barrier (R-10) would do nothing.
    Columns: bundle, hour_utc, silent_with_ignored (the hour would also be silent if ignore_ids were counted;
    False = only an ignored series wrote in it). One pass over each bundle file."""
    con = duckdb.connect()
    con.execute("CREATE TEMP TABLE ign (datapoint_id VARCHAR)")
    ids = sorted({i for i in ignore_ids if isinstance(i, str)})
    if ids:
        con.executemany("INSERT INTO ign VALUES (?)", [(i,) for i in ids])
    hours = pd.date_range(window[0], window[1], freq="h", inclusive="left")
    rows = []
    for b in bundles.itertuples():
        p = raw_parquet_path(work, b.bundle).as_posix()
        h = con.execute(f"""SELECT (timestamp_ms // 3600000) * 3600000 AS h,
                                   bool_or(datapoint_id NOT IN (SELECT datapoint_id FROM ign)) AS own
                            FROM '{p}' GROUP BY h""").df()
        t = pd.to_datetime(h.h, unit="ms", utc=True)
        own, any_ = set(t[h.own.astype(bool)]), set(t)
        for x in hours:
            if x not in own:
                rows.append({"bundle": b.bundle, "hour_utc": x, "silent_with_ignored": x not in any_})
    return pd.DataFrame(rows, columns=["bundle", "hour_utc", "silent_with_ignored"])


def silence_runs(silent: pd.DataFrame) -> pd.DataFrame:
    """Collapse silent hours into runs per bundle."""
    rows = []
    for b, g in silent.sort_values("hour_utc").groupby("bundle"):
        cur = []
        for x in g.hour_utc:
            if cur and x - cur[-1] == pd.Timedelta("1h"):
                cur.append(x)
            else:
                if cur:
                    rows.append((b, cur[0], cur[-1] + pd.Timedelta("1h"), len(cur)))
                cur = [x]
        if cur:
            rows.append((b, cur[0], cur[-1] + pd.Timedelta("1h"), len(cur)))
    return pd.DataFrame(rows, columns=["bundle", "start_utc", "end_utc", "hours"])
