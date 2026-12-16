"""AP2 rule tests on synthetic data only. Run with `python tests/test_ap2.py`.

Covers Methodology Plan v2 AP2.1-AP2.6 for AHUs: schedule and on-only descriptors (A, D-34), hourly shape (B),
trailing per-unit robust scaling (D-29) with floors, warm-up flags, clipping, Q4, Q5, PCA.
"""
import sys
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from kimbo_ba.features import ahu_day_features, hourly_profile, flat_share          # noqa: E402
from kimbo_ba.scaling import trailing_scale, scale_features, scale_shape, clip_and_fill, q5_prune, pca_fit  # noqa: E402
from kimbo_ba.ap2 import warmup_feature_after_first_window, floor_hits             # noqa: E402

TZ = "Europe/Berlin"


def local_bins(first_day: str, days: int) -> pd.DatetimeIndex:
    """15-min bins (UTC) covering `days` local days from `first_day`."""
    a = pd.Timestamp(first_day).tz_localize(TZ)
    b = (pd.Timestamp(first_day) + pd.Timedelta(days=days)).tz_localize(TZ)
    return pd.date_range(a, b, freq="15min", inclusive="left").tz_convert("UTC")


def ahu(first_day="2026-08-03", days=1, on=(6, 18), t_on=18.0, t_off=26.0):
    """Synthetic AHU: fan 100 % between local hours on[0] and on[1], supply air t_on while running and t_off
    (static, warm duct air) while off; extract air 2 K above supply."""
    idx = local_bins(first_day, days)
    h = idx.tz_convert(TZ).hour
    run = (h >= on[0]) & (h < on[1])
    w = pd.DataFrame({"FAN": np.where(run, 100.0, 0.0), "T_sup": np.where(run, t_on, t_off)}, index=idx)
    w["T_ext"] = w.T_sup + 2.0
    return w


D0 = date(2026, 8, 3)


# ---------------------------------------------------------------- AP2.2 descriptors A
def test_on_hours_count_bins_in_real_time():
    f = ahu_day_features(ahu(), TZ)
    assert f.loc[D0, "ON_hours"] == 12.0


def test_on_first_and_on_last_are_local_clock_times():
    f = ahu_day_features(ahu(on=(6, 18)), TZ)
    assert f.loc[D0, "ON_first"] == 6.0, "summer time: 06:00 local is 04:00 UTC"
    assert f.loc[D0, "ON_last"] == 18.0, "the last running bin 17:45-18:00 ends at 18.0"


def test_on_night_counts_running_hours_between_22_and_06():
    f = ahu_day_features(ahu(on=(4, 23)), TZ)
    assert f.loc[D0, "ON_night"] == 3.0, "04-06 and 22-23"


def test_fan_starts_counts_midnight_start_only_after_an_off_evening():
    w = ahu(days=2, on=(0, 24))                     # runs around the clock
    w.loc[w.index.tz_convert(TZ).date == D0, "FAN"] = 0.0   # first day off
    f = ahu_day_features(w, TZ)
    assert f.loc[D0 + timedelta(days=1), "FAN_starts"] == 1, "off at 23:45 the day before, on at 00:00"
    w2 = ahu(days=2, on=(0, 24))
    f2 = ahu_day_features(w2, TZ)
    assert f2.loc[D0 + timedelta(days=1), "FAN_starts"] == 0, "ran through midnight: no start"


def test_missing_fan_bins_are_never_taken_as_off():
    w = ahu(on=(6, 18))
    gap = (w.index.tz_convert(TZ).hour == 10)
    w.loc[gap, "FAN"] = np.nan                      # one hour without fan data while running
    f = ahu_day_features(w, TZ)
    assert f.loc[D0, "FAN_starts"] == 1, "a gap between running bins is not a stop and a new start"
    assert f.loc[D0, "ON_hours"] == 11.0, "unknown bins are neither on nor off"


def test_on_only_features_ignore_static_air_while_fan_is_off():
    f = ahu_day_features(ahu(t_on=18.0, t_off=26.0), TZ)
    assert f.loc[D0, "SUP_mean_on"] == 18.0
    assert f.loc[D0, "EXT_mean_on"] == 20.0
    assert f.loc[D0, "DIF_mean_on"] == 2.0
    assert f.loc[D0, "FAN_mean_on"] == 100.0


def test_short_run_day_has_no_on_only_features():
    f = ahu_day_features(ahu(on=(6, 7)), TZ)        # 1 h < 2 h
    assert np.isnan(f.loc[D0, "SUP_mean_on"]) and np.isnan(f.loc[D0, "FAN_mean_on"])
    assert f.loc[D0, "ON_hours"] == 1.0, "schedule features exist on every day"


def test_day_without_running_has_no_on_first():
    f = ahu_day_features(ahu(on=(0, 0)), TZ)
    assert f.loc[D0, "ON_hours"] == 0.0 and np.isnan(f.loc[D0, "ON_first"]) and np.isnan(f.loc[D0, "ON_last"])


# ---------------------------------------------------------------- AP2.3 shape B
def test_hourly_profile_has_24_hours_on_the_autumn_dst_day():
    w = ahu("2026-10-25", 1)                         # 25 elapsed hours
    prof, off, gaps = hourly_profile(w, TZ, ["T_sup", "T_ext", "FAN"])
    d = date(2026, 10, 25)
    assert prof.shape[1] == 72 and not prof.loc[d].isna().any()
    assert gaps.loc[d] == 0


def test_hourly_profile_interpolates_a_missing_hour():
    w = ahu(on=(6, 18))
    w.loc[w.index.tz_convert(TZ).hour == 3, "T_sup"] = np.nan
    prof, _, gaps = hourly_profile(w, TZ, ["T_sup", "T_ext", "FAN"])
    assert prof.loc[D0, ("T_sup", 3)] == 26.0 and gaps.loc[D0] == 1


def test_fan_off_hour_needs_every_known_bin_off():
    w = ahu(on=(6, 18))
    i = np.flatnonzero(w.index.tz_convert(TZ).hour == 5)[-1]
    w.iloc[i, w.columns.get_loc("FAN")] = 50.0      # fan starts at 05:45
    _, off, _ = hourly_profile(w, TZ, ["T_sup", "T_ext", "FAN"])
    assert bool(off.loc[D0, 4]) and not bool(off.loc[D0, 5]) and not bool(off.loc[D0, 12])


def test_flat_share_uses_within_day_range_of_the_main_channel():
    prof = pd.DataFrame({("T_sup", h): [20.0, 20.0 + h * 0.1] for h in range(24)},
                        index=pd.MultiIndex.from_tuples([("u", D0), ("u", D0 + timedelta(days=1))]))
    assert flat_share(prof, "T_sup", 1.0) == 0.5, "first day flat (range 0), second 2.3 K"


# ---------------------------------------------------------------- AP2.5 scaling
def days(n, start=D0):
    return np.array([start + timedelta(days=i) for i in range(n)])


def test_reference_is_the_28_days_before_and_excludes_the_day_itself():
    d = days(40)
    x = np.zeros((40, 1))
    x[39, 0] = 100.0
    r = trailing_scale(d, x, floor=1.0, window_days=28, min_days=14)
    assert r["med"][39] == 0.0, "the scored day must not enter its own reference"
    assert r["n_days"][39] == 28
    assert np.isnan(r["med"][0]), "first day: no reference"


def test_window_counts_only_rows_present_valid_days():
    d = np.concatenate([days(10), days(10, D0 + timedelta(days=20))])   # 10 days, a 10-day hole, 10 days
    r = trailing_scale(d, np.ones((20, 1)), floor=1.0, window_days=28, min_days=14)
    assert r["n_days"][-1] == 18 and r["n_days"][12] == 12


def test_floor_replaces_a_tiny_spread():
    r = trailing_scale(days(30), np.full((30, 1), 5.0), floor=0.5, window_days=28, min_days=14)
    assert r["scale"][-1] == 0.5 and r["floor_hit"][-1]


def test_scale_is_iqr_over_1_349_with_linear_quantiles():
    x = np.arange(28.0).reshape(-1, 1)
    x = np.vstack([x, [[0.0]]])
    r = trailing_scale(days(29), x, floor=0.0, window_days=28, min_days=14)
    q75, q25 = np.percentile(np.arange(28.0), [75, 25])
    assert abs(r["scale"][-1] - (q75 - q25) / 1.349) < 1e-12 and r["med"][-1] == 13.5


def feature_frame(n_days, values: dict, unit="u1"):
    idx = pd.MultiIndex.from_arrays([[unit] * n_days, days(n_days)], names=["unit_id", "local_date"])
    return pd.DataFrame(values, index=idx)


def test_warmup_flag_below_14_valid_days():
    F = feature_frame(20, {"ON_hours": np.full(20, 12.0)})
    s, flags, _ = scale_features(F, {"ON_hours": 1.0}, on_only=[], window_days=28, min_days=14)
    assert flags.warmup.iloc[:14].all() and not flags.warmup.iloc[14:].any()
    assert flags.no_reference.iloc[0] and not flags.no_reference.iloc[1:].any()


def test_on_only_reference_uses_running_days_and_flags_warmup_feature():
    on = np.full(40, np.nan)
    on[::2] = 18.0                                   # runs every second day only
    F = feature_frame(40, {"ON_hours": np.where(np.isnan(on), 0.0, 12.0), "SUP_mean_on": on})
    s, flags, _ = scale_features(F, {"ON_hours": 1.0, "SUP_mean_on": 0.5}, on_only=["SUP_mean_on"],
                                 window_days=28, min_days=14)
    assert not flags.warmup.iloc[26] and flags.warmup_feature.iloc[26], "26 valid days but only 13 running days"
    assert not flags.warmup_feature.iloc[30], "14 running days in the 28 before day 30"
    assert not flags.warmup_feature.iloc[27], "a day without running has no on-only features to judge"
    assert np.isnan(s.SUP_mean_on.iloc[27]), "stays undefined until clip_and_fill sets 0"


def test_on_first_scaled_from_few_running_days_counts_as_warmup_feature():
    """Advisor review 11.12, finding 6: ON_first / ON_last take their reference only from running days, so a day
    whose ON_first rests on < 14 running days is flagged warmup_feature, also when it runs < 2 h."""
    n = 40
    runs = np.zeros(n, bool)
    runs[::3] = True                                 # runs every third day: <= 10 running days in any window
    on_first = np.where(runs, 6.0, np.nan)
    short = np.full(n, np.nan)                       # every running day is short (< 2 h): no on-only values
    F = feature_frame(n, {"ON_hours": np.where(runs, 1.0, 0.0), "ON_first": on_first, "SUP_mean_on": short})
    floors = {"ON_hours": 1.0, "ON_first": 1.0, "SUP_mean_on": 0.5}
    _, flags, _ = scale_features(F, floors, on_only=["SUP_mean_on"], running_only=["ON_first"])
    assert flags.warmup_feature.iloc[30] and not flags.warmup.iloc[30], "day 30 runs, ON_first from 10 days"
    assert not flags.warmup_feature.iloc[31], "a day without running has no ON_first to judge"
    _, old, _ = scale_features(F, floors, on_only=["SUP_mean_on"])
    assert not old.warmup_feature.any(), "without running_only only the on-only features count"


def test_warmup_feature_days_after_the_first_window_are_counted_per_unit():
    """Advisor review 11.12, finding 4 (C-2 kept): the AP2 report counts warmup_feature days after each unit's
    first 28 days and the units for which they are more than half of those days."""
    idx = pd.MultiIndex.from_arrays([["u1"] * 40 + ["u2"] * 40, list(days(40)) * 2], names=["unit_id", "local_date"])
    wf = np.zeros(80, bool)
    wf[28:40] = True                                 # u1: all 12 days after its first 28 are warmup_feature
    wf[5] = True                                     # u1: one in the first 28 days, not counted
    wf[40 + 30] = True                               # u2: 1 of 12
    flags = pd.DataFrame({"warmup_feature": wf, "site": ["s1"] * 40 + ["s2"] * 40}, index=idx)
    r = warmup_feature_after_first_window(flags, 28)
    assert r["totals"] == {"units": 2, "unit_days_after_first_window": 24,
                           "warmup_feature_days_after_first_window": 13, "units_over_half": 1}
    assert r["per_site"].loc["s1", "warmup_feature_days_after_first_window"] == 12
    assert r["per_site"].loc["s2", "units_over_half"] == 0


def test_shape_temperatures_while_fan_off_are_left_out_and_zero_after_fill():
    n = 30
    idx = pd.MultiIndex.from_arrays([["u1"] * n, days(n)], names=["unit_id", "local_date"])
    cols = pd.MultiIndex.from_product([["T_sup", "FAN"], range(24)])
    hours = np.arange(24)
    run = (hours >= 8) & (hours < 12)
    t = np.where(run, 18.0, 40.0)                    # static duct air while off would dominate the reference
    rng = np.random.default_rng(0)
    data = np.hstack([np.tile(t, (n, 1)) + rng.normal(0, 0.1, (n, 24)), np.tile(np.where(run, 100.0, 0.0), (n, 1))])
    P = pd.DataFrame(data, index=idx, columns=cols)
    off = pd.DataFrame(np.tile(~run, (n, 1)), index=idx, columns=range(24))
    s, flags, diag = scale_shape(P, off, {"T_sup": 0.5, "FAN": 5.0}, temperature=["T_sup"], window_days=28,
                                 min_days=14)
    assert np.isnan(s.loc[idx[-1], ("T_sup", 0)]), "fan-off temperature hour: NaN before fill"
    assert abs(s.loc[idx[-1], ("T_sup", 10)]) < 2, "reference built from running hours only"
    z, rep = clip_and_fill(s, 8.0)
    assert z.loc[idx[-1], ("T_sup", 0)] == 0.0


def test_clip_reports_share_and_uncapped_tail():
    s = pd.DataFrame({"a": [0.0, 1.0, -20.0, 9.0], "b": [np.nan, 0.0, 0.0, 0.0]})
    z, rep = clip_and_fill(s, 8.0)
    assert z.a.tolist() == [0.0, 1.0, -8.0, 8.0] and z.b.iloc[0] == 0.0
    assert rep.loc["a", "clip_share"] == 0.5 and rep.loc["a", "max_abs_uncapped"] == 20.0


# ---------------------------------------------------------------- AP2.6 Q5, PCA
def test_q5_drops_only_when_redundant_at_every_site():
    rng = np.random.default_rng(1)
    a = rng.normal(size=200)
    sites = np.repeat(["s1", "s2"], 100)
    b_red = a * 2 + 0.01 * rng.normal(size=200)                 # redundant everywhere
    c_mixed = np.where(sites == "s1", a, rng.normal(size=200))   # redundant only at s1
    df = pd.DataFrame({"ON_hours": a, "ON_last": b_red, "SUP_std_on": c_mixed})
    kept, dropped = q5_prune(df, sites, 0.8)
    assert kept == ["ON_hours", "SUP_std_on"] and dropped.feature.tolist() == ["ON_last"]


def test_pca_keeps_smallest_number_reaching_90_percent():
    rng = np.random.default_rng(2)
    base = rng.normal(size=(500, 2)) * [10.0, 8.0]
    X = np.hstack([base, 0.1 * rng.normal(size=(500, 6))])
    Z, k, var, _ = pca_fit(X, 0.90, 10, 0)
    assert k == 2 and var >= 0.90 and Z.shape == (500, 2)



def test_floor_hits_mark_days_whose_scale_sat_at_the_floor_in_a_used_value():
    idx = pd.MultiIndex.from_tuples([("u", date(2026, 6, i)) for i in (1, 2, 3)], names=["unit_id", "local_date"])
    hitA = pd.DataFrame({"f1": [True, False, False], "f2": [False, True, False], "dropped": [False, False, True]},
                        index=idx)
    As = pd.DataFrame({"f1": [1.0, 1.0, 1.0], "f2": [1.0, np.nan, 1.0], "dropped": [1.0, 1.0, 1.0]}, index=idx)
    hitB = pd.DataFrame({"T_sup": [False, False, True], "FAN": [False, False, False]}, index=idx)
    f = floor_hits(hitA, As, ["f1", "f2"], hitB)
    # day 1: f1 at the floor; day 2: f2 at the floor but undefined that day; day 3: only a feature Q5 dropped
    assert f.floor_any_A.tolist() == [True, False, False]
    assert f.floor_any_B.tolist() == [False, False, True]
    assert f.index.equals(idx)


def test_ap2_build_returns_the_floor_hits_per_unit_day():
    import sys as _s
    _s.path.insert(0, str(Path(__file__).resolve().parent))
    from kimbo_ba import ap2
    from test_pipeline import fake_ap1, P, TZ
    R = ap2.build(*fake_ap1(), TZ, P)
    assert R["floor_hits"].index.equals(R["flags"].index)
    assert list(R["floor_hits"].columns) == ["floor_any_A", "floor_any_B"]
    assert R["floor_hits"].dtypes.eq(bool).all()

if __name__ == "__main__":
    tests = [v for k, v in dict(globals()).items() if k.startswith("test_")]
    failed = 0
    for t in tests:
        try:
            t()
            print("ok  ", t.__name__)
        except Exception as e:                       # report every failure, not only the first
            failed += 1
            print("FAIL", t.__name__, "-", type(e).__name__, e)
    print(f"{len(tests) - failed} of {len(tests)} tests passed")
    sys.exit(1 if failed else 0)
