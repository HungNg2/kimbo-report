"""AP1 rule tests. Run with `python tests/test_ap1.py` (or with pytest once installed)."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from kimbo_ba.clean import has_sentinel, hampel_spikes, sentinel_by_month, clean_series  # noqa: E402
from kimbo_ba.grid import to_bins, interpolate_short_gaps, day_validity     # noqa: E402
from kimbo_ba.events import events_for_channel                              # noqa: E402
from kimbo_ba.discover import plant_label, normalise_module, _manifest_head, load_datapoints  # noqa: E402
from kimbo_ba.discover import resolve_trade, find_parts                     # noqa: E402
from kimbo_ba.store import build_parquet                                    # noqa: E402
from kimbo_ba.context import site_outdoor                                   # noqa: E402

W = (pd.Timestamp("2026-08-01", tz="UTC"), pd.Timestamp("2026-08-03", tz="UTC"))
TZ = "Europe/Berlin"


def heartbeat(start, minutes, value=20.0, every=15):
    idx = pd.date_range(start, periods=minutes // every, freq=f"{every}min", tz="UTC")
    return pd.Series(value, index=idx, dtype=float)


def test_hold_heartbeat_covers_continuously():
    s = heartbeat("2026-08-01", 48 * 60)
    b = to_bins(s, W, hold_minutes=16, bin_minutes=15, min_cov=0.5)
    assert b.notna().all(), "a 15-min heartbeat must cover every bin"


def test_hold_stops_after_horizon():
    s = pd.Series([1.0], index=[pd.Timestamp("2026-08-01 10:00", tz="UTC")])
    b = to_bins(s, W, hold_minutes=16, bin_minutes=15, min_cov=0.5)
    assert b.loc["2026-08-01 10:00"] == 1.0
    assert np.isnan(b.loc["2026-08-01 10:30"]), "value must not be held beyond 16 minutes"


def test_time_weighted_bin_value():
    s = pd.Series([0.0, 100.0], index=pd.to_datetime(["2026-08-01 10:00", "2026-08-01 10:05"], utc=True))
    b = to_bins(s, W, hold_minutes=16, bin_minutes=15, min_cov=0.5)
    assert abs(b.loc["2026-08-01 10:00"] - 100 * 10 / 15) < 1e-9


def test_interpolation_only_short_gaps():
    idx = pd.date_range("2026-08-01", periods=20, freq="15min", tz="UTC")
    b = pd.Series(np.arange(20.0), index=idx)
    b.iloc[3:5] = np.nan          # gap of 2 bins -> filled
    b.iloc[8:14] = np.nan         # gap of 6 bins -> stays
    f = interpolate_short_gaps(b, 4)
    assert f.iloc[3:5].notna().all() and abs(f.iloc[3] - 3.0) < 1e-9
    assert f.iloc[8:14].isna().all()


def test_day_validity_rules():
    idx = pd.date_range("2026-08-01 22:00", periods=96, freq="15min", tz="UTC")   # = 02.08 local day
    b = pd.Series(1.0, index=idx)
    v = day_validity(b, TZ, {"valid_hour_min_bins": 3, "min_valid_hours": 20, "max_gap_hours": 3})
    assert bool(v.set_index("local_date").loc[pd.Timestamp("2026-08-02").date(), "valid"])
    b2 = b.copy()
    b2.iloc[16:32] = np.nan                                                         # 4 h gap
    v2 = day_validity(b2, TZ, {"valid_hour_min_bins": 3, "min_valid_hours": 20, "max_gap_hours": 3})
    assert not bool(v2.set_index("local_date").loc[pd.Timestamp("2026-08-02").date(), "valid"])


def test_sentinel_rule():
    assert has_sentinel(0.49, 0.0, {"min_zero_share": 0.05, "max_near_zero_share": 0.01})
    assert not has_sentinel(0.10, 0.05, {"min_zero_share": 0.05, "max_near_zero_share": 0.01}), \
        "zeros surrounded by near-zero readings (winter) are real values"


def test_hampel_removes_spike_but_keeps_step():
    idx = pd.date_range("2026-08-01", periods=40, freq="15min", tz="UTC")
    s = pd.Series(20.0, index=idx)
    s.iloc[10] = 59.1                       # isolated spike
    s.iloc[25:] = 35.0                      # true step (heating switches on)
    m = hampel_spikes(s, {"half_window": "1h", "n_sigma": 3.0, "min_dev_K": 2.0, "require_spike": True})
    assert m.iloc[10]
    assert not m.iloc[24:27].any(), "a step change must not be removed"


def test_events_merge_and_chatter():
    t = pd.Timestamp("2026-08-01 08:00", tz="UTC")
    times = [t, t + pd.Timedelta("5min"), t + pd.Timedelta("20min"), t + pd.Timedelta("25min")]
    s = pd.Series([1, 0, 1, 0], index=times, dtype=float)
    ev = events_for_channel(s, TZ, merge_gap_min=60, chatter_per_day=20)
    assert len(ev) == 1 and ev.edges.iloc[0] == 2, "two pulses 15 min apart are one event"
    many = pd.Series([1, 0] * 30, index=pd.date_range(t, periods=60, freq="2min"), dtype=float)
    ev2 = events_for_channel(many, TZ, 60, 20)
    assert len(ev2) == 1 and bool(ev2.chattering.iloc[0])


def test_day_validity_dst_spring_day_has_23_hours():
    # 29.03.2026: 02:00 local does not exist; a fully covered day must be valid with 23 hours and no gap
    idx = pd.date_range("2026-03-28 23:00", "2026-03-29 22:00", freq="15min", tz="UTC", inclusive="left")
    v = day_validity(pd.Series(1.0, index=idx), TZ, {"valid_hour_min_bins": 3, "min_valid_hours": 20, "max_gap_hours": 3})
    r = v.set_index("local_date").loc[pd.Timestamp("2026-03-29").date()]
    assert r.hours_in_day == 23 and r.valid_hours == 23 and r.max_gap_hours == 0 and bool(r.valid)


def test_day_validity_counts_hours_outside_window_as_missing():
    # data from 02:00 local only (window starts at 00:00 UTC in summer): 2 leading hours missing
    idx = pd.date_range("2026-08-02 00:00", periods=88, freq="15min", tz="UTC")
    v = day_validity(pd.Series(1.0, index=idx), TZ, {"valid_hour_min_bins": 3, "min_valid_hours": 20, "max_gap_hours": 3})
    r = v.set_index("local_date").loc[pd.Timestamp("2026-08-02").date()]
    assert r.valid_hours == 22 and r.max_gap_hours == 2


def test_event_ends_at_next_off_sample():
    t = pd.Timestamp("2026-08-01 08:00", tz="UTC")
    s = pd.Series([0, 1, 1, 0, 0, 1], index=pd.date_range(t, periods=6, freq="2h"), dtype=float)
    ev = events_for_channel(s, TZ, merge_gap_min=60, chatter_per_day=20)
    assert ev.start_utc.tolist() == [t + pd.Timedelta("2h"), t + pd.Timedelta("10h")]
    assert ev.end_utc.iloc[0] == t + pd.Timedelta("6h") and pd.isna(ev.end_utc.iloc[1])


def test_plant_label_never_returns_a_free_text_name():
    assert plant_label("Lüftungsanlage (Ahu03)", "id1") == "Ahu03"
    assert plant_label("Heizungsverteiler", "id2", generic=["Heizungsverteiler"]) == "Heizungsverteiler"
    lab = plant_label("Lüftungsanlage Musterschule Raum 12", "http://x/aas/1/2")
    assert lab.startswith("P") and len(lab) == 7 and "Raum" not in lab
    assert lab == plant_label("Lüftungsanlage Musterschule Raum 12", "http://x/aas/1/2"), "stable across runs"


def test_module_names_are_normalised():
    s = pd.Series(["Luftkanal 5", "Luftkanal Zuluft", "Ventilatorbaugruppe Abluft 2", "Wärmeübertrager 1", None])
    out = normalise_module(s, ["Zuluft", "Abluft"]).tolist()
    assert out == ["Luftkanal", "Luftkanal", "Ventilatorbaugruppe", "Wärmeübertrager", ""]


def test_parts_are_merged_and_duplicates_dropped():
    import tempfile
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        rows = {"a": [(1000, 1.0), (2000, 2.0)], "b": [(2000, 2.0), (3000, 3.0), (1000, 9.0)]}   # 2000 dup, 1000 conflict
        for part, vals in rows.items():
            (tmp / part / "series").mkdir(parents=True)
            lines = ["timestamp_ms,iso_utc,value"] + [f"{t},x,{v}" for t, v in vals]
            (tmp / part / "series" / "11111111-2222-3333-4444-555555555555.csv").write_text("\n".join(lines))
        parts = pd.DataFrame({"bundle": ["1_heating", "1_heating"], "dir": [str(tmp / "a"), str(tmp / "b")]})
        out = build_parquet(parts, tmp / "work").iloc[0]
        assert out.rows_in == 5 and out.duplicates_dropped == 2 and out.conflicting_duplicates == 1 and out.rows == 3


def test_single_part_is_copied_without_dedup_pass():
    import tempfile
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        (tmp / "a" / "series").mkdir(parents=True)
        (tmp / "a" / "series" / "11111111-2222-3333-4444-555555555555.csv").write_text(
            "timestamp_ms,iso_utc,value\n2000,x,2.0\n1000,x,1.0\n")
        out = build_parquet(pd.DataFrame({"bundle": ["1_air"], "dir": [str(tmp / "a")]}), tmp / "work").iloc[0]
        assert out.rows == 2 and out.parts == 1 and out.duplicates_dropped is None


def test_batched_stats_and_chunked_reads_equal_one_pass():
    import tempfile
    from kimbo_ba import store
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        (tmp / "a" / "series").mkdir(parents=True)
        rng = np.random.default_rng(1)
        ids = [f"{k:08d}-2222-3333-4444-555555555555" for k in range(7)]
        for k, i in enumerate(ids):
            n = 50 + 10 * k
            t = np.sort(rng.choice(np.arange(0, 10**9, 900_000), size=n, replace=False))
            v = np.where(rng.random(n) < 0.1, 0.0, rng.normal(20, 3, n).round(1))
            lines = ["timestamp_ms,iso_utc,value"] + [f"{a},x,{b}" for a, b in zip(t, v)]
            (tmp / "a" / "series" / f"{i}.csv").write_text("\n".join(lines))
        store.build_parquet(pd.DataFrame({"bundle": ["1_air"], "dir": [str(tmp / "a")]}), tmp / "work")
        con = store.connect(tmp / "work")
        one = store.datapoint_stats(con, batch_rows=10**9).sort_values("datapoint_id").reset_index(drop=True)
        many = store.datapoint_stats(con, batch_rows=120).sort_values("datapoint_id").reset_index(drop=True)
        pd.testing.assert_frame_equal(one, many)
        assert len(one) == 7 and one.n.tolist() == [50 + 10 * k for k in range(7)]
        got = dict(store.iter_series(con, ids + ["missing"], chunk=3))
        assert len(got) == 8 and got["missing"].empty
        whole = store.read_series(con, ids)
        for i in ids:
            assert got[i].tolist() == whole[whole.datapoint_id == i].value.tolist()
            assert got[i].index.is_monotonic_increasing


def test_stitched_manifest_without_header_fields_and_path():
    import json as js
    import tempfile
    with tempfile.TemporaryDirectory() as tmp:
        d = Path(tmp) / "10022_air_20260701_20261030_stitched"
        d.mkdir()
        m = {"target_name": "Lufttechnische Anlagen",
             "series": [{"datapoint_id": "dp1", "n_points": 5, "first_ms": 1000, "last_ms": 9000,
                         "property_type": "MeasuredValueTemperature", "unit": "°C"}]}
        (d / "manifest.json").write_text(js.dumps(m), encoding="utf-8")
        (d / "datapoints.csv").write_text("datapoint_id,plant_name,plant_id,module_name,module_id\n"
                                          "dp1,Lüftung (RLT01),aas/10022/7,Luftkanal Zuluft 2,aas/10022/8\n",
                                          encoding="utf-8")
        head = _manifest_head(m, d.name, str(d))
        assert head["site"] == "10022" and head["bundle"] == "10022_ventilation" and pd.notna(head["start_utc"])
        dp = load_datapoints(pd.DataFrame([head]), module_suffixes=["Zuluft"])
        r = dp.iloc[0]
        assert r.plant_code == "RLT01" and r.mod_t == "Luftkanal" and r.medium_name is None


def test_outdoor_group_ignores_season_and_damped_sensors():
    rng = np.random.default_rng(0)
    idx = pd.date_range("2026-01-01", "2026-06-30", freq="15min", tz="UTC", inclusive="left")
    days = (idx - idx[0]).days.to_numpy()
    season = 25 * days / days.max()                                       # strong common trend over 6 months
    weather = np.repeat(rng.normal(0, 3, days.max() + 1), 96)[: len(idx)]
    diurnal = 5 * np.sin(2 * np.pi * (idx.hour.to_numpy() - 9) / 24)
    sensors = {f"out{k}": season + weather + diurnal + rng.normal(0, 0.3, len(idx)) for k in range(3)}
    sensors["sheltered"] = season + weather + 0.1 * diurnal              # damped daily cycle
    sensors["indoor"] = 0.6 * season + 15 + rng.normal(0, 0.3, len(idx))  # follows the season only
    bins = {k: pd.Series(v, index=idx) for k, v in sensors.items()}
    _, tab = site_outdoor(bins, {k: "1" for k in bins}, TZ, 0.9, detrend_days=7, min_diurnal_ratio=0.5)
    members = set(tab[tab.in_group].datapoint_id)
    assert members == {"out0", "out1", "out2"}, members


def test_outdoor_group_tie_ignores_sensors_without_data():
    # two components of the same size: a pair without any data in the window must never win the tie
    idx = pd.date_range("2026-09-24", "2026-10-31", freq="15min", tz="UTC", inclusive="left")
    rng = np.random.default_rng(3)
    days = (idx - idx[0]).days.to_numpy()
    weather = np.repeat(rng.normal(0, 3, days.max() + 1), 96)[: len(idx)]
    diurnal = 5 * np.sin(2 * np.pi * (idx.hour.to_numpy() - 9) / 24)
    bins = {"out0": pd.Series(10 + weather + diurnal + rng.normal(0, 0.3, len(idx)), index=idx),
            "dead0": pd.Series(np.nan, index=idx)}                      # two singleton components: a tie
    for order in (["dead0", "out0"], ["out0", "dead0"]):
        series, tab = site_outdoor({k: bins[k] for k in order}, {k: "1" for k in order}, TZ, 0.9, detrend_days=7,
                                   min_diurnal_ratio=0.5)
        assert set(tab[tab.in_group].datapoint_id) == {"out0"}, order
        assert series["1"].notna().any()


def test_event_active_at_first_sample_is_left_censored():
    t = pd.Timestamp("2026-08-01 08:00", tz="UTC")
    s = pd.Series([1, 0, 0, 1, 0], index=pd.date_range(t, periods=5, freq="3h"), dtype=float)
    ev = events_for_channel(s, TZ, merge_gap_min=60, chatter_per_day=20)
    assert len(ev) == 2
    assert ev.left_censored.tolist() == [True, False], "only the event already active at the first sample"


def test_trade_from_part_name_when_manifest_has_none():
    assert resolve_trade("Lufttechnische Anlagen", "x") == ("Lufttechnische Anlagen", "ventilation")
    assert resolve_trade(None, "10018_air_20260501_20261030_stitched.zip")[1] == "ventilation"
    assert resolve_trade(None, "10022_heating_20260701_20261030_stitched.zip")[1] == "heating"
    assert resolve_trade(None, "10022_misc_stitched.zip")[1] is None


def _student_zip(tmp: Path, name: str, n_points: str = "5", dp: str = "dp1") -> Path:
    """A stitched student bundle as delivered: manifest without series, trade or customer; all metadata in
    datapoints.csv. Synthetic values only."""
    import json as js
    import zipfile as zf_
    folder = name.replace(".zip", "")
    z = tmp / name
    with zf_.ZipFile(z, "w") as zf:
        zf.writestr(f"{folder}/manifest.json", js.dumps({"start_ts": 1779321600, "end_ts": 1793404800,
                                                        "n_series": 1, "stitched_from": ["a.zip", "b.zip"]}))
        zf.writestr(f"{folder}/datapoints.csv",
                    "datapoint_id,n_points,first_ms,last_ms,property_type,unit,nlp_label,plant_name,plant_id,"
                    "module_name,module_id,medium_name,medium_id,aggregate_name,aggregate_id\n"
                    f"{dp},{n_points},1779321600000,1779325200000,MeasuredValueTemperature,°C,x,Lüftung (RLT01),"
                    "aas/10022/7,Luftkanal Zuluft 2,aas/10022/8,Zuluft,aas/10022/9,Fühler,aas/10022/10\n")
        zf.writestr(f"{folder}/series/{dp}.csv", "timestamp_ms,iso_utc,value\n1779321600000,x,20.0\n")
    return z


def test_stitched_zip_without_series_list_is_read_from_datapoints_csv():
    import tempfile
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        _student_zip(tmp, "10022_air_20260701_20261030_stitched.zip")
        _student_zip(tmp, "10022_heating_20260701_20261030_stitched.zip", dp="dp2")
        _student_zip(tmp, "10028_air_20260901_20261030_stitched.zip", n_points="0", dp="dp3")   # no readings -> skipped
        parts = find_parts([{"zips": str(tmp / "*_stitched.zip")}], tmp / "extracted")
        assert sorted(parts.bundle) == ["10022_heating", "10022_ventilation"], "air and heating must not merge"
        r = parts.set_index("bundle").loc["10022_ventilation"]
        assert r.site == "10022" and r.points == 5 and r.series_count == 1
        assert r.start_utc == pd.Timestamp("2026-05-21", tz="UTC")
        dp = load_datapoints(parts, module_suffixes=["Zuluft"])
        v = dp[dp.bundle == "10022_ventilation"].iloc[0]
        assert v.n_points == 5 and v.property_type == "MeasuredValueTemperature" and v.plant_code == "RLT01"
        assert v.mod_t == "Luftkanal" and v.role == "measurement" and bool(v.has_data)
        assert pd.isna(v.plant_type), "v1 has no type columns: plant_type exists but is empty"
        from kimbo_ba.discover import TYPE_COLS
        assert set(TYPE_COLS) <= set(dp.columns) and dp[TYPE_COLS].isna().all().all()


V2_COLS = ("datapoint_id,file,n_points,first_ms,last_ms,n_skipped,truncated,error,property_type,unit,nlp_label,"
           "site_name,site_id,building_name,building_id,trade_name,trade_id,plant_name,plant_id,module_name,module_id,"
           "medium_name,medium_id,aggregate_name,aggregate_id,plant_type,module_type,medium_type,aggregate_type,"
           "plant_type_id,module_type_id,medium_type_id,aggregate_type_id")


def _v2_row(dp, prop, unit, plant, module, medium, aggregate, n="5"):
    """One datapoints.csv row of a Student Datasets v2.0 bundle (8 type columns). Synthetic values only."""
    hier = (f"Site 10022,aas/10022/1,Gebäude 1,aas/10022/2,Lufttechnische Anlagen,aas/10022/3,{plant},"
            f"{'aas/10022/7' if plant else ''},{module},{'aas/10022/8' if module else ''},{medium},"
            f"{'aas/10022/9' if medium else ''},{aggregate},{'aas/10022/10' if aggregate else ''}")
    types = ("Lüftungsanlage,Luftkanal,Zuluft,Fühler,gart/vocabulary/1,gart/vocabulary/2,gart/vocabulary/3,"
             "gart/vocabulary/4") if plant else ",,,,,,,"
    return f"{dp},series/{dp}.csv,{n},1779321600000,1779325200000,0,False,,{prop},{unit},x,{hier},{types}\n"


def _v2_zip(tmp: Path, name: str) -> Path:
    """A stitched v2.0 bundle (name ends _20261031): one AHU (T_sup, T_ext, FAN) and the weather series, which
    has no plant, module, medium or aggregate."""
    import json as js
    import zipfile as zf_
    folder = name.replace(".zip", "")
    rows = [("dpS", "MeasuredValueTemperature", "°C", "Lüftung (RLT01)", "Luftkanal Zuluft 1", "Zuluft", "Fühler"),
            ("dpE", "MeasuredValueTemperature", "°C", "Lüftung (RLT01)", "Luftkanal Abluft 1", "Abluft", "Fühler"),
            ("dpF", "ControlCommand", "%", "Lüftung (RLT01)", "Ventilatorbaugruppe 1", "Zuluft", "Ventilator 1"),
            ("dpW", "WeatherOutdoorTemperature", "°C", "", "", "", "")]
    z = tmp / name
    with zf_.ZipFile(z, "w") as zf:
        zf.writestr(f"{folder}/manifest.json", js.dumps({"start_ts": 1779321600, "end_ts": 1793491200,
                                                        "n_series": len(rows), "stitched_from": ["a.zip"]}))
        zf.writestr(f"{folder}/datapoints.csv", V2_COLS + "\n" + "".join(_v2_row(*r) for r in rows))
        for r in rows:
            zf.writestr(f"{folder}/series/{r[0]}.csv", "timestamp_ms,iso_utc,value\n1779321600000,x,20.0\n"
                                                       "1779322500000,x,21.0\n")
    return z


def test_v2_bundle_with_type_columns_and_weather_series_is_read():
    """Student Datasets v2.0: bundle names end _20261031, datapoints.csv has 8 type columns and one
    WeatherOutdoorTemperature series per site and trade. The weather series must not crash discovery or unit
    recognition and must not become a role of any unit."""
    import tempfile
    from kimbo_ba.units import air_handling_units
    import yaml
    tpl = yaml.safe_load((Path(__file__).resolve().parents[1] / "config" / "unit_templates.yaml")
                         .read_text(encoding="utf-8"))
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        _v2_zip(tmp, "10022_air_20260701_20261031_stitched.zip")
        parts = find_parts([{"zips": str(tmp / "*_stitched.zip")}], tmp / "extracted")
        assert list(parts.bundle) == ["10022_ventilation"] and parts.iloc[0].site == "10022"
        assert parts.iloc[0].end_utc == pd.to_datetime(1793491200, unit="s", utc=True)
        dp = load_datapoints(parts, tpl["generic_plant_names"], tpl["module_suffixes"]).set_index("datapoint_id")
        w = dp.loc["dpW"]
        assert w.role in ("unknown", "excluded") and w.key == " |  |  | WeatherOutdoorTemperature"
        assert w.plant_code.startswith("P") and "Wetter" not in w.plant_code
        assert dp.loc["dpS", "role"] == "measurement" and dp.loc["dpF", "role"] == "command"
        assert dp.loc["dpS", "plant_type"] == "Lüftungsanlage" and pd.isna(dp.loc["dpW", "plant_type"])
        from kimbo_ba.discover import TYPE_COLS
        assert dp.loc["dpS", TYPE_COLS].tolist() == ["Lüftungsanlage", "Luftkanal", "Zuluft", "Fühler",
                                                     "gart/vocabulary/1", "gart/vocabulary/2", "gart/vocabulary/3",
                                                     "gart/vocabulary/4"], "AP1 keeps all 8 v2.0 type columns"
        assert dp.loc["dpW", TYPE_COLS].isna().all()
        stats = pd.DataFrame({"datapoint_id": dp.index, "n": 2, "n_distinct": 2})
        cat, roles, other = air_handling_units(dp.reset_index(), stats, tpl["ahu"])
        assert list(cat.unit_id) == ["10022_RLT01"] and cat.iloc[0].cls == "ahu"
        assert "dpW" not in set(roles.datapoint_id)


def test_weather_series_does_not_hide_a_bundle_outage():
    """v2.0 adds a provider weather series to every bundle; it keeps reporting while the building is down. A 3 h
    outage in which only the weather series writes samples must stay silent (R-10 barrier), and the count with
    the weather series is kept for the report."""
    import tempfile
    from kimbo_ba.store import silent_hours, raw_parquet_path
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        (work / "raw").mkdir()
        t = pd.date_range("2026-08-01", "2026-08-02", freq="15min", inclusive="left", tz="UTC")
        own = t[(t.hour < 10) | (t.hour >= 13)]                      # building series silent 10:00-13:00 UTC
        ms = lambda x: (x.asi8 // 10**6).astype("int64")              # noqa: E731
        pd.concat([pd.DataFrame({"datapoint_id": "b", "timestamp_ms": ms(own), "value": 20.0}),
                   pd.DataFrame({"datapoint_id": "w", "timestamp_ms": ms(t), "value": 15.0})]) \
            .to_parquet(raw_parquet_path(work, "9_ventilation"), index=False)
        bundles = pd.DataFrame({"bundle": ["9_ventilation"]})
        win = (t[0], t[-1] + pd.Timedelta(minutes=15))
        s = silent_hours(work, bundles, win, ignore_ids={"w"})
        assert list(s.hour_utc.dt.hour) == [10, 11, 12], "the weather series must not end the silence"
        assert not s.silent_with_ignored.any(), "with the weather series counted the hours would not be silent"
        assert len(silent_hours(work, bundles, win)) == 0, "old behaviour without ignore_ids"


def test_ignored_series_for_silence_are_the_weather_series():
    from kimbo_ba.store import silence_ignore_ids
    dp = pd.DataFrame({"datapoint_id": ["a", "w1", "w2"], "property_type": [
        "MeasuredValueTemperature", "WeatherOutdoorTemperature", "WeatherOutdoorTemperature"]})
    assert silence_ignore_ids(dp, ["WeatherOutdoorTemperature"]) == {"w1", "w2"}
    assert silence_ignore_ids(dp, []) == set()


def test_heating_water_bound_keeps_120_degC_primary_water():
    """User decision 11.12.2026 (proposal 5a): water_heating_temp upper bound 130 degC; 10018 primary water
    measures 110-120 degC."""
    import yaml
    C = yaml.safe_load((Path(__file__).resolve().parents[1] / "config" / "cleaning.yaml").read_text(encoding="utf-8"))
    assert C["plausible"]["water_heating_temp"] == [5, 130]
    s = pd.Series([118.0, 120.0, 131.0], index=pd.date_range("2026-08-01", periods=3, freq="15min", tz="UTC"))
    out, cnt = clean_series(s, "F", "heating", False, False, C)
    assert list(out) == [118.0, 120.0] and cnt["out_of_range"] == 1


def test_unit_plant_type_and_fan_source_tables():
    """v2.0 type columns: the AP1 report shows our unit class against plant_type (counts only) and the AHUs per
    FAN source per site. v1 has no plant_type: the unit gets '(none)'."""
    from kimbo_ba.units import unit_plant_types, fan_source_table
    roles = pd.DataFrame({"unit_id": ["u1", "u1", "u2"], "datapoint_id": ["a", "b", "c"]})
    dp = pd.DataFrame({"datapoint_id": ["a", "b", "c"], "plant_type": ["Lüftungsanlage", "Lüftungsanlage", None]})
    assert unit_plant_types(roles, dp).to_dict() == {"u1": "Lüftungsanlage", "u2": "(none)"}
    assert unit_plant_types(roles, dp.drop(columns="plant_type")).to_dict() == {"u1": "(none)", "u2": "(none)"}
    cat = pd.DataFrame({"site": ["1", "1", "2", "2"], "cls": ["ahu", "ahu", "ahu", "heating_loop"],
                        "fan_kind": ["command", "switch", "command", ""]})
    t = fan_source_table(cat)
    assert t.set_index("site").to_dict("index") == {"1": {"ControlCommand": 1, "SwitchingCommand_fallback": 1},
                                                    "2": {"ControlCommand": 1, "SwitchingCommand_fallback": 0}}


def test_student_run_reads_v2_of_the_four_old_sites_only():
    """paths.yaml (11.12.2026): run 'student' = Student Datasets v2.0, sites 10018/10022/10026/10028, local days
    21.05.-30.10.2026; the new sites 10002 and 10004 are not read. Checks the configuration only (no glob)."""
    import yaml
    P = yaml.safe_load((Path(__file__).resolve().parents[1] / "config" / "paths.yaml").read_text(encoding="utf-8"))
    r = P["runs"]["student"]
    zips = [s["zips"] for s in r["sources"]]
    assert all(z.startswith("K:/Student_Datasets_v2.0/*/stitched/") and z.endswith("_*_stitched.zip") for z in zips), \
        "the site is matched in the file name, not in the folder name (folder names on K: are not known)"
    assert sorted(z.rsplit("/", 1)[1].split("_")[0] for z in zips) == ["10018", "10022", "10026", "10028"]
    assert r["local_dates"] == ["2026-05-21", "2026-10-30"]


def test_a_zips_source_that_matches_no_file_stops_the_run():
    """An empty glob would silently drop a site and cost an overnight run: find_parts stops and names the pattern."""
    import tempfile
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        _student_zip(tmp, "10022_air_20260701_20261030_stitched.zip")
        pat = str(tmp / "*" / "stitched" / "10018_*_stitched.zip")
        try:
            find_parts([{"zips": str(tmp / "10022_*_stitched.zip")}, {"zips": pat}], tmp / "extracted")
        except SystemExit as e:
            assert pat in str(e)
        else:
            raise AssertionError("a zips pattern without any match must stop the run")


def _fall_day_bins():
    # 25.10.2026: local day = 24.10 22:00 UTC .. 25.10 23:00 UTC; 02:00 local happens twice
    idx = pd.date_range("2026-10-24 22:00", "2026-10-25 23:00", freq="15min", tz="UTC", inclusive="left")
    return pd.Series(1.0, index=idx)


def test_day_validity_dst_autumn_day_has_25_hours():
    b = _fall_day_bins()
    assert len(b) == 100
    v = day_validity(b, TZ, {"valid_hour_min_bins": 3, "min_valid_hours": 20, "max_gap_hours": 3})
    r = v.set_index("local_date").loc[pd.Timestamp("2026-10-25").date()]
    assert r.hours_in_day == 25 and r.valid_hours == 25 and r.max_gap_hours == 0 and bool(r.valid)


def test_day_validity_gap_over_repeated_hour_is_measured_in_real_time():
    # 4 real hours missing (23:00-03:00 UTC = 01:00 CEST .. 04:00 CET); on the wall clock only 01, 02, 03 -> 3 h
    b = _fall_day_bins()
    gap = (b.index >= pd.Timestamp("2026-10-24 23:00", tz="UTC")) & (b.index < pd.Timestamp("2026-10-25 03:00", tz="UTC"))
    b[gap] = np.nan
    v = day_validity(b, TZ, {"valid_hour_min_bins": 3, "min_valid_hours": 20, "max_gap_hours": 3})
    r = v.set_index("local_date").loc[pd.Timestamp("2026-10-25").date()]
    assert r.max_gap_hours == 4 and r.valid_hours == 21 and not bool(r.valid)


def test_sentinel_per_month_catches_zeros_diluted_by_a_long_window():
    cfg = {"min_zero_share": 0.05, "max_near_zero_share": 0.01, "near_zero_abs": 1.0}
    idx = pd.date_range("2026-08-01", "2026-11-01", freq="15min", tz="UTC", inclusive="left")
    s = pd.Series(20.0, index=idx)
    aug = np.flatnonzero(idx.tz_convert(TZ).month == 8)
    s.iloc[aug[::10]] = 0.0                                                 # 10 % placeholder zeros in August only
    whole_zero = float((s == 0).mean())
    assert whole_zero < 0.05 and not has_sentinel(whole_zero, 0.0, cfg), "diluted below 5 % over three months"
    m = sentinel_by_month(s, TZ, cfg).set_index("month")
    assert bool(m.loc["2026-08", "flag"]) and not m.loc[["2026-09", "2026-10"], "flag"].any()
    full = {**cfg, "plausible": {"air_temp": [-30, 60]},
            "hampel": {"half_window": "1h", "n_sigma": 3.0, "min_dev_K": 2.0}}
    cleaned, cnt = clean_series(s, "T_sup", "air", True, True, full, sentinel_months={"2026-08"}, tz=TZ)
    assert cnt["sentinel"] == len(aug[::10]) and (cleaned != 0).all()


def test_sentinel_months_leave_zeros_in_other_months():
    cfg = {"plausible": {"air_temp": [-30, 60]}, "hampel": {"half_window": "1h", "n_sigma": 3.0, "min_dev_K": 2.0}}
    idx = pd.to_datetime(["2026-08-10 10:00", "2026-09-10 10:00"], utc=True)
    s = pd.Series([0.0, 0.0], index=idx)
    _, cnt = clean_series(s, "T_sup", "air", True, True, cfg, sentinel_months={"2026-08"}, tz=TZ)
    assert cnt["sentinel"] == 1


def _silent_hour():
    """Bundle silent 2026-08-01 13:00-14:00 UTC (no sample of any series)."""
    from kimbo_ba.grid import silent_mask
    return silent_mask(W, pd.DatetimeIndex([pd.Timestamp("2026-08-01 13:00", tz="UTC")]))


def test_hold_does_not_bridge_a_silent_hour():
    # change-only series (24 h hold): sample at 10:00, bundle silent 13-14, next sample at 18:00
    s = pd.Series([21.0, 19.0], index=pd.to_datetime(["2026-08-01 10:00", "2026-08-01 18:00"], utc=True))
    b = to_bins(s, W, hold_minutes=24 * 60, bin_minutes=15, min_cov=0.5, silent=_silent_hour())
    assert b.loc["2026-08-01 12:45"] == 21.0, "held normally before the silence"
    assert b.loc["2026-08-01 13:00":"2026-08-01 13:45"].isna().all(), "nothing inside the silent hour"
    assert b.loc["2026-08-01 14:00":"2026-08-01 17:45"].isna().all(), \
        "after a silent hour a value exists only once a new sample arrives"
    assert b.loc["2026-08-01 18:00"] == 19.0


def test_old_hold_behaviour_still_available_for_the_impact_count():
    s = pd.Series([21.0], index=pd.to_datetime(["2026-08-01 10:00"], utc=True))
    b = to_bins(s, W, 24 * 60, 15, 0.5, silent=_silent_hour(), silent_barrier=False)
    assert b.loc["2026-08-01 14:00"] == 21.0


def test_short_gap_on_a_silent_hour_is_not_filled():
    from kimbo_ba.grid import silent_bins
    s = heartbeat("2026-08-01", 48 * 60)
    sil = _silent_hour()
    b = to_bins(s, W, 16, 15, 0.5, silent=sil)
    assert b.loc["2026-08-01 13:00":"2026-08-01 13:45"].isna().all()
    blocked = silent_bins(sil, 15)
    for method in ("linear", "hold"):
        f = interpolate_short_gaps(b, 4, method, blocked=blocked)
        assert f.loc["2026-08-01 13:00":"2026-08-01 13:45"].isna().all(), f"{method}: silent hour must stay empty"
        assert f.notna().sum() == b.notna().sum()
    # without the mask (old behaviour) the 4-bin silent hour is filled
    assert interpolate_short_gaps(b, 4).loc["2026-08-01 13:00":"2026-08-01 13:45"].notna().all()


def test_gap_that_only_touches_a_silent_hour_is_not_filled_but_others_are():
    from kimbo_ba.grid import silent_bins
    idx = pd.date_range(W[0], W[1], freq="15min", inclusive="left")
    b = pd.Series(1.0, index=idx)
    b.loc["2026-08-01 12:30":"2026-08-01 13:45"] = np.nan    # 2 normal bins + the silent hour: one run of 6
    b.loc["2026-08-01 20:00":"2026-08-01 20:15"] = np.nan    # ordinary 2-bin gap
    f = interpolate_short_gaps(b, 8, blocked=silent_bins(_silent_hour(), 15))
    assert f.loc["2026-08-01 12:30":"2026-08-01 13:45"].isna().all()
    assert f.loc["2026-08-01 20:00":"2026-08-01 20:15"].notna().all()


def test_parquet_cache_is_rebuilt_when_the_source_changes():
    import os
    import tempfile
    from kimbo_ba.discover import dir_fingerprint
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        f = tmp / "a" / "series" / "11111111-2222-3333-4444-555555555555.csv"
        f.parent.mkdir(parents=True)
        f.write_text("timestamp_ms,iso_utc,value\n1000,x,1.0\n")
        parts = lambda: pd.DataFrame({"bundle": ["1_air"], "dir": [str(tmp / "a")],      # noqa: E731
                                      "fingerprint": [dir_fingerprint(tmp / "a")]})
        assert build_parquet(parts(), tmp / "work").iloc[0].rows == 1
        assert build_parquet(parts(), tmp / "work").iloc[0].rows == 1, "unchanged source: cache reused"
        f.write_text("timestamp_ms,iso_utc,value\n1000,x,1.0\n2000,x,2.0\n")
        os.utime(f, ns=(f.stat().st_atime_ns, f.stat().st_mtime_ns + 10**9))
        assert build_parquet(parts(), tmp / "work").iloc[0].rows == 2, "changed source: cache rebuilt"


def test_cache_without_fingerprint_from_an_older_run_is_rebuilt():
    import json
    import tempfile
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        (tmp / "a" / "series").mkdir(parents=True)
        (tmp / "a" / "series" / "11111111-2222-3333-4444-555555555555.csv").write_text(
            "timestamp_ms,iso_utc,value\n1000,x,1.0\n")
        p = pd.DataFrame({"bundle": ["1_air"], "dir": [str(tmp / "a")]})
        build_parquet(p, tmp / "work")
        st = tmp / "work" / "raw" / "1_air.json"
        st.write_text(json.dumps({"rows_in": 99, "duplicates": None, "conflicts": None, "parts": 1}))   # old format
        assert build_parquet(p, tmp / "work").iloc[0].rows_in == 1



def test_context_day_marks_a_possible_regional_holiday_but_not_as_holiday():
    """D-40: nationwide holidays only; 04.06.2026 (Corpus Christi in some states) is flagged separately."""
    from datetime import date
    from kimbo_ba.context import context_day
    cd = context_day({}, TZ, {}, [date(2026, 6, 4), date(2026, 6, 5)], sites=["10018"], nationwide=["2026-05-25"],
                     possible_regional=["2026-06-04"]).set_index("local_date")
    assert bool(cd.loc[date(2026, 6, 4), "possible_regional_holiday"])
    assert not bool(cd.loc[date(2026, 6, 4), "is_holiday"]) and not bool(cd.loc[date(2026, 6, 5),
                                                                                 "possible_regional_holiday"])

if __name__ == "__main__":
    tests = [v for k, v in dict(globals()).items() if k.startswith("test_")]
    for t in tests:
        t()
        print("ok  ", t.__name__)
    print(f"{len(tests)} tests passed")
