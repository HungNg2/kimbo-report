"""AP6.1-AP6.2: build the expert-review package of one unit class from the locked scores.

Every review parameter comes from config/preregistration_review.yaml (item mode, scale, confidence, numbers per
class, page layout, calibration, seed); the controls rule and number come from the locked scoring file of the class
(review.controls). The grey band is drawn per hour (D-78, hourly_bands): median and IQR / 1.349 of the same unit
at the same hour in the D-29 window, from B_raw; the review file's page.band still reads B_ref (locked 16.12), D-78
records the change. Nothing here is a review parameter of its own; BAND_BOUNDS and MIN_HOUR_VALUES are display rules.

Inputs follow the heating-stage interface contract (11.12.2026):
  scores.parquet    unit_id, local_date, class, site, eligible, <method>..., lof_per_row, iforest_other, cand_<method>
  episodes.parquet  unit_id, class, method, start, end, n_days, score, peak_date, rank_in_method
  scores_meta.json  class, prereg_file, prereg_commit, prereg_sha256, ahu_prereg_sha256, review_sha256, review_commit
  B_raw.parquet     unit_id, local_date, <channel>_00 .. <channel>_23 (uncapped hourly means)
  B_ref.parquet     unit_id, local_date, <channel>_med, <channel>_scale (pooled; no longer drawn since D-78)
  fan_off.parquet   unit_id, local_date, '0' .. '23' (AHU: fan off the whole hour; kept out of the temperature band)

Output (all of it confidential: it shows readings; it belongs under work_data on K:, never in reports/ or Git):
  <out>/rater/review_<class>.xlsx       Instructions + Ratings (Tithi's layout); NO key sheet
  <out>/rater/pages/<Case ID>.png        one plot page per case: equipment code, days, channels, per-hour band
                                         (redraw_pages draws them again without touching anything else)
  <out>/rater/calibration/E-<k>.png      example pages (not rated)
  <out>/organiser/key.csv, key_meta.json Case ID -> unit, days, episode start / end / length, methods, ranks,
                                         control / repeat flags, hashes
build() returns aggregate counts only.
"""
import json
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from . import match

ROOT = Path(__file__).resolve().parents[2]
REVIEW_PATH = ROOT / "config" / "preregistration_review.yaml"
ITEM_MODES = ("peak_day", "episode")
CONTROL_RULES = ("lower_half_mean_rank", "not_in_any_top_n")


# ---------------------------------------------------------------- configuration
def load_review(path: Path = REVIEW_PATH) -> dict:
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def levels(cfg: dict) -> list:
    """The levels of the registered scale: dicts with code, label, class, meaning."""
    return cfg["scales"][cfg["scale"]]


def review_problems(cfg: dict) -> list:
    """Why the review file cannot drive a package (empty list = usable)."""
    out = []
    if cfg.get("item_mode") not in ITEM_MODES:
        out.append(f"item_mode {cfg.get('item_mode')!r} not in {ITEM_MODES}")
    if cfg.get("scale") not in (cfg.get("scales") or {}):
        out.append(f"scale {cfg.get('scale')!r} not defined under scales")
    classes = set(cfg.get("analysis_classes") or [])
    for name, lv in (cfg.get("scales") or {}).items():
        labels = [x.get("label", "") for x in lv]
        if len(set(labels)) != len(labels):
            out.append(f"scale {name}: duplicate labels")
        for x in lv:
            if x.get("class") not in classes:
                out.append(f"scale {name}: level {x.get('label')!r} maps to unknown class {x.get('class')!r}")
            if "," in x.get("label", ""):
                out.append(f"scale {name}: label {x.get('label')!r} has a comma (breaks the dropdown list)")
        if not any(x.get("class") == "strict" for x in lv):
            out.append(f"scale {name}: no level maps to strict")
        if len(",".join(labels)) > 250:
            out.append(f"scale {name}: dropdown list longer than Excel's 255 characters")
    if not cfg.get("methods"):
        out.append("methods is empty")
    for cls, c in (cfg.get("classes") or {}).items():
        for k in ("episodes_per_method", "repeats", "channels"):
            if k not in c:
                out.append(f"classes.{cls}: {k} missing")
        if "controls" in c:
            out.append(f"classes.{cls}: controls belong to the scoring file (review.controls), not here")
    for spec in cfg.get("calibration", {}).get("pages", []):
        if not isinstance(spec, dict) or spec.get("from") not in ("lower_half_mean_rank", "not_in_any_top_n",
                                                                   "top_mean_rank"):
            out.append(f"calibration page {spec!r}: from must be lower_half_mean_rank, not_in_any_top_n or "
                       "top_mean_rank")
    if not set(cfg.get("page", {}).get("context", [])) <= {"T_out", "holiday"}:
        out.append("page.context may hold only T_out and holiday")
    if cfg.get("page", {}).get("band") != "B_ref":
        out.append(f"page.band {cfg.get('page', {}).get('band')!r}: the band is AP2's B_ref")
    ex = cfg.get("explainability", {})
    if ex.get("enabled") and (not ex.get("levels") or any("," in x for x in ex["levels"])):
        out.append("explainability.levels missing or with a comma")
    if cfg.get("page", {}).get("show_method_names") or cfg.get("page", {}).get("show_scores"):
        out.append("page must never show method names or scores")
    return out


def check_review(cfg: dict, cls: str) -> None:
    problems = review_problems(cfg)
    if cls not in cfg.get("classes", {}):
        problems.append(f"class {cls!r} not in the review file")
    elif not cfg["classes"][cls].get("review", True):
        problems.append(f"class {cls!r} is registered without review")
    if problems:
        raise ValueError("preregistration_review.yaml cannot be used: " + "; ".join(problems))


def check_scores_meta(meta: dict, scoring_commit: str, scoring_sha256: str, review_sha256: str,
                      cls: str | None = None, review_commit: str | None = None,
                      scoring_file: str | None = None, ahu_sha256: str | None = None) -> None:
    """Stop unless the scores were made with the locked scoring file (commit and sha256) and the locked review file
    (sha256 and commit, option C: a different current hash means the review file changed between scoring and
    packaging), and are the main lists of this class (not the 56-day sensitivity run)."""
    bad = []
    if review_commit is not None and meta.get("review_commit") != review_commit:
        bad.append(f"review commit {str(meta.get('review_commit'))[:10]} != locked {review_commit[:10]}")
    if scoring_file is not None and Path(str(meta.get("prereg_file"))).name != Path(scoring_file).name:
        bad.append(f"scored with {meta.get('prereg_file')!r}, not {scoring_file!r}")
    if meta.get("prereg_commit") != scoring_commit:
        bad.append(f"scoring commit {str(meta.get('prereg_commit'))[:10]} != locked {scoring_commit[:10]}")
    if meta.get("prereg_sha256") != scoring_sha256:
        bad.append(f"scoring sha256 {str(meta.get('prereg_sha256'))[:12]} != locked {scoring_sha256[:12]}")
    if ahu_sha256 is not None and meta.get("ahu_prereg_sha256") != ahu_sha256:   # heating inherits the AHU file
        bad.append(f"AHU file sha256 {str(meta.get('ahu_prereg_sha256'))[:12]} != locked {ahu_sha256[:12]}")
    if meta.get("review_sha256") != review_sha256:
        bad.append(f"review sha256 {str(meta.get('review_sha256'))[:12]} != locked {review_sha256[:12]}")
    if meta.get("cleaning", "on") != "on" or meta.get("reference", "d29") != "d29":
        bad.append("these are RQ1 branch lists (cleaning-off or reference branch); they never go into the package")
    if meta.get("sensitivity_run"):
        bad.append("these are sensitivity lists (other window or RQ1 branch); they never go into the package")
    if cls is not None and meta.get("class") != cls:
        bad.append(f"scores are for class {meta.get('class')!r}, not {cls!r}")
    if bad:
        raise SystemExit("The scores do not come from the locked pre-registration files (" + "; ".join(bad) + ").\n"
                         "Lock both files, rerun run_scores.py, then run_package.py.")


# ---------------------------------------------------------------- helpers
def _d(x) -> date:
    return pd.Timestamp(x).date()


def _norm(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["local_date"] = [_d(x) for x in out.local_date]
    return out


def hour_cols(channel: str) -> list:
    return [f"{channel}_{h:02d}" for h in range(24)]


# ---------------------------------------------------------------- controls and calibration days
def control_pool(scores: pd.DataFrame, methods: list, rule: str, top_share: float = 0.1) -> pd.DataFrame:
    """Eligible unit-days that are never a candidate of any reviewed method, and
    lower_half_mean_rank: in the lower (more normal) half of the mean rank over the methods (AP6.1 item 5);
    not_in_any_top_n: every such day;
    top_mean_rank (calibration only): among the top_share of all eligible days by mean rank (rank 1 = most
    unusual), i.e. unusual by the methods as a whole but in no method's top-N."""
    s = _norm(scores)
    s = s[s.eligible.astype(bool)]
    cand = np.zeros(len(s), bool)
    for m in methods:
        cand |= s[f"cand_{m}"].astype(bool).to_numpy()
    mr = pd.concat([s[m].rank(ascending=False, method="average") for m in methods], axis=1).mean(axis=1)
    if rule == "lower_half_mean_rank":
        keep = (mr > mr.median()).to_numpy() & ~cand
    elif rule == "not_in_any_top_n":
        keep = ~cand
    elif rule == "top_mean_rank":
        keep = (mr <= mr.quantile(top_share)).to_numpy() & ~cand
    else:
        raise ValueError(f"pool rule {rule!r} not in {CONTROL_RULES + ('top_mean_rank',)}")
    return s.loc[keep, ["unit_id", "local_date"]].reset_index(drop=True)


def _runs(dates: list, length: int, used: set) -> list:
    """Start positions of runs of `length` consecutive calendar days within the sorted dates, none of them used."""
    ds = set(dates) - used
    return [d for d in dates if all(d + timedelta(days=k) in ds for k in range(length))]


def _longest_run(dates: list, used: set) -> int:
    ds, best = set(dates) - used, 0
    for d in ds:
        if d - timedelta(days=1) not in ds:
            n = 1
            while d + timedelta(days=n) in ds:
                n += 1
            best = max(best, n)
    return best


def draw_runs(pool: pd.DataFrame, lengths: list, rng: np.random.Generator, used: set | None = None) -> list:
    """Draw one run of consecutive pool days per requested length, stratified by unit (units in a seeded random
    order, round robin). A length no unit can give is replaced by the longest shorter run (flag shortened).
    Returns dicts unit_id, days, shortened."""
    used = set() if used is None else used        # (unit, day) pairs already taken
    by_unit = {u: sorted(g.local_date) for u, g in pool.groupby("unit_id", sort=True)}
    units = list(by_unit)
    rng.shuffle(units)
    out, turn = [], 0
    for L in lengths:
        got = None
        for k in range(len(units)):
            u = units[(turn + k) % len(units)]
            taken = {d for uu, d in used if uu == u}
            starts = _runs(by_unit[u], L, taken)
            if starts:
                s = starts[int(rng.integers(len(starts)))]
                got = (u, [s + timedelta(days=j) for j in range(L)], False)
                turn = (turn + k + 1) % len(units)
                break
        if got is None:
            best = max(((_longest_run(by_unit[u], {d for uu, d in used if uu == u}), u) for u in units),
                       default=(0, None))
            if best[0] == 0:
                raise ValueError("the controls pool has no day left")
            L2, u = best
            starts = _runs(by_unit[u], L2, {d for uu, d in used if uu == u})
            s = starts[int(rng.integers(len(starts)))]
            got = (u, [s + timedelta(days=j) for j in range(L2)], True)
        used.update((got[0], d) for d in got[1])
        out.append({"unit_id": got[0], "days": got[1], "shortened": got[2]})
    return out


# ---------------------------------------------------------------- plot pages
# Display-only bounds of the band (D-78): the AP1 plausible range of commands (cleaning.yaml command_pct). The
# measured line stays uncapped (page.values: uncapped); only the grey band is kept inside the physical range.
BAND_BOUNDS = {"FAN": (0.0, 100.0)}
# An hour gets a band only when at least this many of the 28 window days have a value at that hour (a quarter of the
# window; AHU temperature hours with the fan off do not count). Fewer -> no band at that hour.
MIN_HOUR_VALUES = 7


def band_spec_for(cls: str) -> dict:
    """What the per-hour band needs from the locked scoring file(s) of the class: the D-29 window, the shape-B
    floors and the temperature channels whose fan-off hours stay out of the reference (AHU only)."""
    from . import prereg
    P = prereg.load_class(cls)
    return {"window_days": int(P["scaling"]["window"]["days"]),
            "floors": {k: float(v) for k, v in P["scaling"]["floors"].items()},
            "temperature": list(P["features"].get("B_temperature_channels") or [])}


def _fan_off_matrix(fan_off_unit: pd.DataFrame | None, dates: list) -> np.ndarray | None:
    """fan_off of one unit as AP2 writes it (unit_id, local_date, hour columns '0'..'23') -> (n, 24) bool, rows in
    the order of dates; a date without a row counts as fan on (not masked)."""
    if fan_off_unit is None:
        return None
    cols = sorted((c for c in fan_off_unit.columns if str(c).isdigit()), key=lambda c: int(c))
    if len(cols) != 24:
        raise ValueError(f"fan_off needs 24 hour columns, found {len(cols)}")
    f = fan_off_unit.set_index("local_date")[cols]
    return f.reindex(dates).fillna(False).to_numpy(dtype=bool)


def hourly_bands(braw_unit: pd.DataFrame, roles: list, spec: dict, fan_off_unit: pd.DataFrame | None = None,
                 days: list | None = None) -> dict:
    """The page band of one unit (D-78): {channel: {date: (centre[24], deviation[24])}}. For every shown day and
    every hour h, the values of the SAME unit at hour h on its valid days in [day - 28, day - 1] (the D-29 window,
    the day itself excluded; B_raw rows = the valid unit-days); centre = median, deviation = max(IQR / 1.349, floor
    of the channel), the D-29 estimator per hour instead of pooled over the 24 hours. AHU temperature hours with
    the fan off stay out (as in D-29). An hour with fewer than MIN_HOUR_VALUES values gets NaN (no band there).
    Channels in BAND_BOUNDS: the band is kept inside the physical range."""
    from .scaling import IQR_TO_SIGMA
    g = braw_unit.sort_values("local_date")
    dates = list(g.local_date)
    t = np.array([pd.Timestamp(x).toordinal() for x in dates], dtype=np.int64)
    off = _fan_off_matrix(fan_off_unit, dates)
    temperature = set(spec.get("temperature", []))
    if temperature & set(roles) and off is None:
        raise ValueError("the band of the temperature channels needs AP2's fan_off (fan-off hours stay out)")
    W = int(spec["window_days"])
    want = dates if days is None else list(days)
    out = {}
    for c in roles:
        cols = hour_cols(c)
        if not set(cols) <= set(g.columns):
            raise ValueError(f"B_raw has no hourly columns of {c}")
        if c not in spec["floors"]:
            raise ValueError(f"no shape-B floor for {c}")
        X = g[cols].to_numpy(dtype=float).copy()
        if c in temperature:
            X[off] = np.nan
        floor = float(spec["floors"][c])
        out[c] = {}
        for d in want:
            k = pd.Timestamp(d).toordinal()
            lo, hi = np.searchsorted(t, k - W, side="left"), np.searchsorted(t, k, side="left")
            V = X[lo:hi]
            med, dev = np.full(24, np.nan), np.full(24, np.nan)
            for h in range(24):
                v = V[:, h]
                v = v[~np.isnan(v)]
                if len(v) >= MIN_HOUR_VALUES:
                    q25, q50, q75 = np.percentile(v, [25, 50, 75])
                    med[h], dev[h] = q50, max((q75 - q25) / IQR_TO_SIGMA, floor)
            out[c][d] = (med, dev)
    out["_bounds"] = {c: BAND_BOUNDS[c] for c in roles if c in BAND_BOUNDS}
    return out


def band_caption(sigmas: list, roles: list = (), temperature: list = ()) -> str:
    """Footnote of every page, generated from page.band_sigmas (and the channels shown) so that it always says
    what the band shows."""
    z = sorted(set(int(s) if float(s).is_integer() else s for s in sigmas))
    if not z:
        return ("Hourly means, values not capped. Dashed line: median of the same unit at the same hour in the "
                "28 days before each day.")
    words = " and ".join(str(x) for x in z)
    noun = "typical deviation" if z == [1] else "typical deviations"
    extra = []
    if any(r in BAND_BOUNDS for r in roles):
        extra.append("fan band kept within 0-100 %")
    if any(r in temperature for r in roles):
        extra.append("air temperature band from hours with the fan on only")
    tail = f"; {'; '.join(extra)}" if extra else ""
    return ("Hourly means, values not capped. Grey band: the same unit at the same hour of day in the 28 days "
            f"before each day (dashed line = median; band = {words} {noun} either side{tail}).")


def day_header(d, ctx, page: dict) -> str:
    """Text above one day: date and weekday (page.show_date) and the AP1 context of that site and day
    (page.context: T_out = daily mean, min, max of the outdoor temperature; holiday = nationwide holiday or a
    possible regional holiday)."""
    lines = [f"{d:%a %d.%m.%Y}"] if page.get("show_date", True) else []
    want = page.get("context", [])
    if ctx is not None and "T_out" in want:
        if pd.notna(ctx.get("T_out_mean")):
            lines.append(f"Outdoor {ctx['T_out_mean']:.1f} °C ({ctx['T_out_min']:.1f} to {ctx['T_out_max']:.1f})")
        else:
            lines.append("Outdoor: no data")
    if ctx is not None and "holiday" in want:
        if bool(ctx.get("is_holiday")):
            lines.append("Public holiday")
        elif bool(ctx.get("possible_regional_holiday")):
            lines.append("Regional holiday in some states")
    return "\n".join(lines)


def band_edges(centre: np.ndarray, dev: np.ndarray, z: float, bounds: tuple | None = None) -> tuple:
    """Lower and upper edge of a band of z deviations, kept inside bounds (BAND_BOUNDS) when given."""
    lo, hi = centre - z * dev, centre + z * dev
    if bounds is not None:
        lo, hi = np.clip(lo, *bounds), np.clip(hi, *bounds)
    return lo, hi


def hour_ticks(n_days: int) -> list:
    """Hour labels of the x axis: every 2 h for one day, every 6 h for 2-3 days, every 12 h for 4-7 days."""
    step = 2 if n_days == 1 else 6 if n_days <= 3 else 12
    return list(range(0, 24, step))


def render_page(path: Path, title: str, unit: str, days: list, braw_unit: pd.DataFrame, bands: dict,
                channels: list, page: dict, context: dict | None = None, temperature: list = ()) -> list:
    """Draw one page and return every text drawn on it (for the blinding test). Same layout for every case:
    one panel per channel, the shown days side by side, each against its own per-hour 28-day band (hourly_bands,
    D-78); above each day its date and AP1 context (context: {date: context_day row as dict})."""
    import textwrap
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    texts = []

    def t(s):
        texts.append(str(s))
        return s

    rows = braw_unit.set_index("local_date")
    n = len(days)
    x = np.arange(24 * n)
    fig, axes = plt.subplots(len(channels), 1, figsize=tuple(page["size_inches"]), sharex=True, squeeze=False)
    sig = sorted(page.get("band_sigmas", [1, 3]), reverse=True)
    bounds = bands.get("_bounds", {})
    for ax, ch in zip(axes[:, 0], channels):
        role = ch["role"]
        for k, d in enumerate(days):
            xs = x[24 * k: 24 * (k + 1)]
            if d in bands[role] and not np.isnan(bands[role][d][0]).all():
                m, s = bands[role][d]
                for j, z in enumerate(sig):
                    ax.fill_between(xs, *band_edges(m, s, z, bounds.get(role)), color="0.88" if j == 0 else "0.72",
                                    lw=0)
                ax.plot(xs, m, color="0.45", lw=0.8, ls="--")
            if d in rows.index:
                ax.plot(xs, rows.loc[d, hour_cols(role)].to_numpy(dtype=float), color="tab:blue", lw=1.4)
            else:
                ax.text(xs.mean(), 0.5, t("no data"), transform=ax.get_xaxis_transform(), ha="center")
            if k:
                ax.axvline(24 * k - 0.5, color="0.3", lw=0.8)
        ax.set_ylabel(t(ch["label"]), fontsize=10)
        ax.tick_params(axis="y", labelsize=9)
        ax.grid(alpha=0.3, lw=0.4)
    ax = axes[-1, 0]
    hs = hour_ticks(n)
    ax.set_xticks([24 * k + h for k in range(n) for h in hs], [t(f"{h:02d}") for _ in range(n) for h in hs],
                  fontsize=9)
    ax.set_xlim(-0.5, 24 * n - 0.5)
    ax.set_xlabel(t("Hour of day"), fontsize=10)
    for k, d in enumerate(days):
        head = day_header(d, (context or {}).get(d), page)
        if head:
            axes[0, 0].text(24 * k + 11.5, 1.02, t(head), transform=axes[0, 0].get_xaxis_transform(),
                            ha="center", va="bottom", fontsize=8)
    fig.suptitle(t(f"Case {title}   ·   Unit {unit}"), fontsize=12, y=0.995)
    cap = band_caption(page.get("band_sigmas", [1]), [c["role"] for c in channels], temperature)
    t(cap)
    fig.text(0.01, 0.005, "\n".join(textwrap.wrap(cap, 150)), fontsize=8, va="bottom")
    fig.tight_layout(rect=(0, 0.04, 1, 0.97))
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=page.get("dpi", 110), metadata={"Software": None})
    plt.close(fig)
    return texts


# ---------------------------------------------------------------- rater workbook
def rating_columns(cfg: dict) -> list:
    """(header, width, dropdown values or None) of the Ratings sheet, from the review file."""
    cols = [("Case ID", 12, None), ("Plot page", 16, None), ("Category", 30, [x["label"] for x in levels(cfg)])]
    if cfg["confidence"]["enabled"]:
        cols.append(("Confidence", 14, list(cfg["confidence"]["levels"])))
    ex = cfg.get("explainability", {})
    if ex.get("enabled"):
        cols.append((ex["column"], 24, list(ex["levels"])))
    return cols + [("Comment", 60, None)]


def instructions(cfg: dict, cls: str, n_pages: int, calib_codes: list | None = None) -> list:
    """(heading, text) rows of the Instructions sheet, generated from the item mode and the scale."""
    I, P = cfg["instructions"], cfg["items"]["page_cap"]
    conf = cfg["confidence"]["enabled"]
    if cfg["item_mode"] == "peak_day":
        unit_txt = (f"This review comprises {n_pages} operating days of {I['class_names'][cls]}, presented as one "
                    "plot page per day (the file name corresponds to the Case ID).")
        rate_txt = "For each day"
    else:
        unit_txt = (f"This review comprises {n_pages} cases of {I['class_names'][cls]}, presented as one plot page "
                    f"per case (the file name corresponds to the Case ID). Each case shows 1 to {P['max_days']} "
                    "consecutive operating days of a single unit; please rate each case as a whole.")
        rate_txt = "For each case"
    fill = ", ".join(h for h, _, _ in rating_columns(cfg)[2:])
    ex = cfg.get("explainability", {})
    rows = [(I["title"], None), (None, None),
            ("What the review involves", f"{unit_txt} {rate_txt}, please select a category"
             + (" and a confidence level" if conf else "") + " in the 'Ratings' sheet. A comment may be added but is "
             f"not required. Please allow approximately {I['minutes_per_page']} minutes per page."),
            ("Important note", I["random_days_note"]),
            ("Reading the plots", I["band_note"]), (None, None), ("Rating categories", None)]
    rows += [(x["label"], x["meaning"]) for x in levels(cfg)]
    if conf:
        rows += [(None, None), ("Confidence", cfg["confidence"]["meaning"])]
    if ex.get("enabled"):
        rows += [(None, None), (ex["column"], "Please select one of: " + " / ".join(ex["levels"]) + ".")]
    rows += [(None, None), ("Cells to be completed", "Please complete only the cells highlighted in yellow in the "
                                                     f"'Ratings' sheet (columns: {fill}).")]
    E = cfg.get("equipment_table", {})
    if cls in E.get("classes", []):
        rows.append(("Equipment table", f"The separate file equipment_table_{cls}.xlsx lists units whose operating "
                                        "mode is notable over the entire review period (for example, operation day "
                                        f"and night). Please answer the question '{E['question']}' in that file "
                                        "for each unit listed."))
    if calib_codes is None:                             # the registered pages (all drawn)
        calib_codes = [f"E-{i + 1}" for i in range(len(cfg.get("calibration", {}).get("pages", [])))]
    if calib_codes:
        one = len(calib_codes) == 1
        ex = calib_codes[0] if one else ", ".join(calib_codes[:-1]) + " and " + calib_codes[-1]
        rows.append(("Calibration", f"Before the review begins, the example page{'' if one else 's'} {ex} will be "
                                    "discussed jointly to ensure that all participants interpret the categories in "
                                    "the same way. " + ("This example page is" if one else "These example pages are")
                                    + " not rated."))
    return rows


def write_rater_workbook(path: Path, cfg: dict, cls: str, codes: list, calib_codes: list | None = None) -> None:
    from openpyxl import Workbook
    from openpyxl.styles import Alignment, Font, PatternFill
    from openpyxl.worksheet.datavalidation import DataValidation

    wb = Workbook()
    wb.properties.creator = "kimbo-ba"
    wb.properties.created = wb.properties.modified = datetime(2026, 1, 1)
    ws = wb.active
    ws.title = "Instructions"
    for r, (a, b) in enumerate(instructions(cfg, cls, len(codes), calib_codes), start=1):
        if a is not None:
            ws.cell(r, 1, a).font = Font(bold=True, size=14 if r == 1 else 11)
        if b is not None:
            ws.cell(r, 2, b).alignment = Alignment(wrap_text=True, vertical="top")
    ws.column_dimensions["A"].width, ws.column_dimensions["B"].width = 26, 95

    rs = wb.create_sheet("Ratings")
    cols = rating_columns(cfg)
    head = [h for h, _, _ in cols]
    for j, (h, w, _) in enumerate(cols, start=1):
        rs.cell(1, j, h).font = Font(bold=True)
        rs.column_dimensions[chr(64 + j)].width = w
    yellow = PatternFill("solid", fgColor="FFF2CC")
    for i, code in enumerate(codes, start=2):
        rs.cell(i, 1, code)
        rs.cell(i, 2, f"{code}.png")
        for j in range(3, len(head) + 1):
            rs.cell(i, j).fill = yellow
    last = len(codes) + 1
    for j, (_, _, values) in enumerate(cols, start=1):
        if values:
            dv = DataValidation(type="list", formula1='"' + ",".join(values) + '"', allow_blank=True)
            dv.add(f"{chr(64 + j)}2:{chr(64 + j)}{last}")
            rs.add_data_validation(dv)
    legend = chr(64 + len(head) + 2)
    rs.cell(1, len(head) + 2, "Legend").font = Font(bold=True)
    rs.cell(2, len(head) + 2, "Yellow = to be completed by the reviewer")
    rs.column_dimensions[legend].width = 30
    rs.freeze_panes = "A2"
    path.parent.mkdir(parents=True, exist_ok=True)
    wb.save(path)


# ---------------------------------------------------------------- the package
def episode_columns(span) -> dict:
    """Key columns of the episode behind a candidate item (Tithi 15.12: note the episode length in the key, since
    peak_day mode shows only the peak day): first and last calendar day and the length in calendar days. For an
    item matched across methods it is the union of the member episodes (match.group_items). Empty for controls and
    calibration pages."""
    if span is None:
        return {"episode_start": "", "episode_end": "", "episode_length_days": ""}
    s, e = span
    return {"episode_start": s.isoformat(), "episode_end": e.isoformat(), "episode_length_days": (e - s).days + 1}


def draw_pages(cases: list, rater: Path, braw: pd.DataFrame, cfg: dict, cls: str, site_of: dict,
               context_day: pd.DataFrame | None = None, fan_off: pd.DataFrame | None = None,
               spec: dict | None = None) -> dict:
    """Draw the page of every case ({code, kind, unit_id, days}) into rater/pages or rater/calibration and return
    {code: texts drawn}. braw / fan_off / context_day as build(); spec: band_spec_for(cls) unless given."""
    spec = spec or band_spec_for(cls)
    channels = cfg["classes"][cls]["channels"]
    roles = [c["role"] for c in channels]
    ctx = {}
    if context_day is not None:
        cd = _norm(context_day)
        ctx = {(str(r["site"]), r["local_date"]): r for r in cd.to_dict("records")}
    braw = _norm(braw)
    fan_off = None if fan_off is None else _norm(fan_off)
    page_texts = {}
    for c in cases:
        u = c["unit_id"]
        bu = braw[braw.unit_id == u]
        fu = None if fan_off is None else fan_off[fan_off.unit_id == u]
        bands = hourly_bands(bu, roles, spec, fu, c["days"])
        day_ctx = {d: ctx.get((site_of.get(u), d)) for d in c["days"]}
        folder = rater / ("calibration" if c["kind"] == "calibration" else "pages")
        page_texts[c["code"]] = render_page(folder / f"{c['code']}.png", c["code"], u, c["days"], bu, bands,
                                            channels, cfg["page"], day_ctx, spec.get("temperature", []))
    return page_texts


def build(scores: pd.DataFrame, eps: pd.DataFrame, braw: pd.DataFrame, bref: pd.DataFrame, cfg: dict,
          P_scoring: dict, cls: str, out_dir: Path, hashes: dict, context_day: pd.DataFrame | None = None,
          fan_off: pd.DataFrame | None = None, band_spec: dict | None = None) -> dict:
    """Write the rater folder and the organiser key of one class; return aggregate counts only.
    hashes: scoring_file, scoring_commit, scoring_sha256, review_commit, review_sha256.
    context_day: AP1 context_day (site, local_date, T_out_mean/min/max, is_holiday, possible_regional_holiday).
    fan_off: AP2 fan_off (AHU: the fan-off hours stay out of the temperature band); band_spec: band_spec_for(cls).
    bref (AP2 B_ref) is no longer drawn: since D-78 the band is per hour (hourly_bands); it stays an input of the
    interface contract."""
    check_review(cfg, cls)
    C, methods, mode = cfg["classes"][cls], list(cfg["methods"]), cfg["item_mode"]
    cap = cfg["items"]["page_cap"]
    G = cfg["items"]["group"]
    rng = np.random.default_rng(int(cfg["seed"]))
    out_dir = Path(out_dir)
    rater, org = out_dir / "rater", out_dir / "organiser"
    if org.resolve().is_relative_to(rater.resolve()):
        raise ValueError("the organiser key must not be inside the rater folder")
    for d in (rater, org):
        if d.exists() and any(d.iterdir()):
            raise SystemExit(f"{d} is not empty: a package exists already; move it away first.")

    scores = _norm(scores)
    if "class" in scores:
        scores = scores[scores["class"] == cls]
    if "class" in eps:
        eps = eps[eps["class"] == cls]
    braw = _norm(braw)
    bref = _norm(bref)

    # candidates: selection, matching, items
    sel, n_used, n_available = match.select_episodes(eps, methods, int(C["episodes_per_method"]))
    items = match.group_items(sel, methods, float(G["match_iou_min"]))
    items["days"] = [match.days_shown(r.start, r.end, r.peak_date, mode, cap["max_days"],
                                      cap["around_representative_peak"]) for r in items.itertuples()]
    cases = [{"kind": "candidate", "item": r.item, "unit_id": r.unit_id, "peak_date": r.peak_date,
              "days": r.days, "ranks": r.ranks, "shortened": False, "episode": (_d(r.start), _d(r.end))}
             for r in items.itertuples()]

    # controls (rule from the locked scoring file; numbers and format from the review file)
    ctrl = P_scoring["review"]["controls"]
    rule = ctrl.get("from") if isinstance(ctrl, dict) else None
    if rule not in CONTROL_RULES:
        raise ValueError(f"review.controls.from in the scoring file is {rule!r}, not one of {CONTROL_RULES}")
    if ctrl.get("stratify") != "unit" or not isinstance(ctrl.get("n"), int) or ctrl["n"] < 1:
        raise ValueError(f"review.controls in the scoring file needs stratify: unit and a whole n >= 1: {ctrl}")
    pool = control_pool(scores, methods, rule)
    cand_lengths = [len(c["days"]) for c in cases]
    n_ctrl = int(ctrl["n"])
    lengths = [1] * n_ctrl if mode == "peak_day" else [int(x) for x in rng.choice(cand_lengths, n_ctrl)]
    used = set()
    for k, r in enumerate(draw_runs(pool, lengths, rng, used)):
        cases.append({"kind": "control", "item": f"K{k + 1:03d}", "unit_id": r["unit_id"],
                      "peak_date": r["days"][len(r["days"]) // 2], "days": r["days"], "ranks": {},
                      "shortened": r["shortened"]})

    # repeats: the same item again under a new code (AP6.1 item 6)
    R = C["repeats"]
    originals = list(cases)
    for kind, n in (("candidate", R.get("candidates", 0)), ("control", R.get("controls", 0))):
        pick = [c for c in originals if c["kind"] == kind]
        for j in sorted(rng.choice(len(pick), min(int(n), len(pick)), replace=False)):
            cases.append({**pick[j], "repeat_of_item": pick[j]["item"]})

    # codes and order
    n = len(cases)
    width = max(2, len(str(n)))
    codes = [f"C-{i:0{width}d}" for i in rng.permutation(np.arange(1, n + 1))]
    for c, code in zip(cases, codes):
        c["code"] = code
    order = [cases[i]["code"] for i in rng.permutation(n)]
    code_of_item = {c["item"]: c["code"] for c in cases if "repeat_of_item" not in c}

    # calibration pages (examples, never rated): eligible days that are neither candidates nor controls; each
    # page has its own pool (E-1 an ordinary day, E-2 a day high in the mean rank), seeded
    # An empty calibration pool skips that page (advisor 11.12): never borrowed from another pool, and the report
    # says "calibration pages: k of K". Controls are different: an empty or short controls pool stops (above).
    calib, cal_used = [], set(used)
    cal_specs = cfg.get("calibration", {}).get("pages", [])
    for k, spec in enumerate(cal_specs):
        cpool = control_pool(scores, methods, spec["from"], spec.get("top_share", 0.1))
        L = [1] if mode == "peak_day" else [int(rng.choice(cand_lengths))]
        try:
            r = draw_runs(cpool, L, rng, cal_used)[0]
        except ValueError:                              # this page's pool has no day left: skip it
            continue
        calib.append({"kind": "calibration", "item": f"E{k + 1}", "code": f"E-{k + 1}", "unit_id": r["unit_id"],
                      "peak_date": r["days"][len(r["days"]) // 2], "days": r["days"], "ranks": {},
                      "shortened": r["shortened"], "calibration_from": spec["from"]})

    # pages, with the AP1 context of the unit's site above each day
    page_texts = draw_pages(cases + calib, rater, braw, cfg, cls, sites_of(scores), context_day, fan_off, band_spec)

    write_rater_workbook(rater / f"review_{cls}.xlsx", cfg, cls, order, [c["code"] for c in calib])

    # organiser key (never inside the rater folder)
    rows = []
    for c in sorted(cases + calib, key=lambda c: c["code"]):
        r = {"case_id": c["code"], "class": cls, "kind": c["kind"], "item": c["item"],
             "repeat_of": code_of_item[c["repeat_of_item"]] if "repeat_of_item" in c else "",
             "unit_id": c["unit_id"], "peak_date": c["peak_date"].isoformat(),
             "first_day": c["days"][0].isoformat(), "last_day": c["days"][-1].isoformat(),
             "n_days_shown": len(c["days"]),
             **episode_columns(c.get("episode")),
             "control_shortened": bool(c["shortened"]),
             "calibration_from": c.get("calibration_from", ""),
             "methods": ";".join(m for m in methods if m in c["ranks"])}
        for m in methods:
            r[f"rank_{m}"] = ";".join(str(x) for x in c["ranks"].get(m, []))
            r[f"n_ep_{m}"] = len(c["ranks"].get(m, []))
        r.update({"item_mode": mode, "scale": cfg["scale"], "seed": int(cfg["seed"]), **hashes})
        rows.append(r)
    org.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(org / "key.csv", index=False, lineterminator="\n")
    summary = {"class": cls, "item_mode": mode, "scale": cfg["scale"], "n_per_method_registered":
               int(C["episodes_per_method"]), "n_per_method_used": int(n_used), "episodes_available": n_available,
               "items": int(len(items)), "items_shared": int((items.n_methods > 1).sum()),
               "controls": n_ctrl, "controls_shortened": int(sum(c["shortened"] for c in cases
                                                                 if c["kind"] == "control")),
               "control_rule": rule, "repeats": int(sum("repeat_of_item" in c for c in cases)),
               "pages": n, "calibration_pages": len(calib),
               "calibration_pages_registered": len(cal_specs), **hashes}
    (org / "key_meta.json").write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")
    control_days = [(c["unit_id"], _d(d)) for c in originals if c["kind"] == "control" for d in c["days"]]
    return {**summary, "_page_texts": page_texts, "_control_days": control_days}


def sites_of(scores: pd.DataFrame) -> dict:
    return scores.drop_duplicates("unit_id").set_index("unit_id").site.astype(str).to_dict() \
        if "site" in scores else {}


def cases_from_key(key: pd.DataFrame) -> list:
    """The pages of an existing package from its organiser key.csv: [{code, kind, unit_id, days}], same codes and
    days (first_day .. last_day, consecutive; must match n_days_shown)."""
    out = []
    for r in key.to_dict("records"):
        a, b = _d(r["first_day"]), _d(r["last_day"])
        days = [a + timedelta(days=j) for j in range((b - a).days + 1)]
        if len(days) != int(r["n_days_shown"]):
            raise ValueError(f"{r['case_id']}: first_day..last_day gives {len(days)} days, key says "
                             f"{r['n_days_shown']}")
        out.append({"code": str(r["case_id"]), "kind": str(r["kind"]), "unit_id": str(r["unit_id"]), "days": days})
    return out


def redraw_pages(out_dir: Path, scores: pd.DataFrame, braw: pd.DataFrame, cfg: dict, cls: str, hashes: dict,
                 context_day: pd.DataFrame | None = None, fan_off: pd.DataFrame | None = None,
                 band_spec: dict | None = None) -> dict:
    """D-78: draw the page images of an EXISTING package again (same case codes, units and days, from its organiser
    key.csv) and touch nothing else: the rater workbook(s), the equipment table, key.csv and key_meta.json stay as
    they are. The old images are moved to organiser/pages_before_redraw/<UTC time>/ first (never to the rater).
    Stops unless key.csv carries the current scoring and review hashes (the package was made from the locked
    files that are in force now) and its class is cls. Returns counts only."""
    import shutil
    out_dir = Path(out_dir)
    rater, org = out_dir / "rater", out_dir / "organiser"
    key_path = org / "key.csv"
    if not key_path.exists():
        raise SystemExit(f"{key_path} not found: no package to redraw.")
    key = pd.read_csv(key_path, keep_default_na=False, dtype=str)
    if set(key["class"]) != {cls}:
        raise SystemExit(f"key.csv is of class {sorted(set(key['class']))}, not {cls!r}.")
    for h in ("scoring_commit", "scoring_sha256", "review_commit", "review_sha256"):
        if set(key[h]) != {str(hashes[h])}:
            raise SystemExit(f"key.csv {h} differs from the locked file in force now: not this package.")
    cases = cases_from_key(key)
    want = {(("calibration" if c["kind"] == "calibration" else "pages"), f"{c['code']}.png") for c in cases}
    have = {(p.parent.name, p.name) for p in rater.glob("*/*.png")}
    if have - want:
        raise SystemExit(f"rater folder holds page images not in key.csv: {sorted(have - want)[:5]}")
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    backup = org / "pages_before_redraw" / stamp
    for folder, name in sorted(have):
        (backup / folder).mkdir(parents=True, exist_ok=True)
        shutil.move(str(rater / folder / name), str(backup / folder / name))
    texts = draw_pages(cases, rater, braw, cfg, cls, sites_of(_norm(scores)), context_day, fan_off, band_spec)
    return {"class": cls, "pages": sum(c["kind"] != "calibration" for c in cases),
            "calibration_pages": sum(c["kind"] == "calibration" for c in cases),
            "old_images_moved": len(have), "backup": str(backup.relative_to(out_dir)), "_page_texts": texts}


def control_activity_counts(control_days: list, flags: pd.DataFrame, below_share: float = 0.05) -> dict:
    """Heating H-13 (reporting only; the draw is unchanged): how many control days come from units with 0 active
    days and from units with an active share < below_share (the 0 ones included). flags: AP2 flags with unit_id and
    the AP1/AP2 'active' flag (mean dT >= 1 K); the share is over the unit's unit-days in the AP2 output."""
    if "active" not in flags.columns:
        raise ValueError("the AP2 flags carry no 'active' column (heating only)")
    act = flags.assign(active=flags["active"].astype(bool)).groupby("unit_id")["active"].agg(["sum", "size"])
    share = act["sum"] / act["size"]
    zero, low = set(share.index[act["sum"] == 0]), set(share.index[share < below_share])
    units = [u for u, _ in control_days]
    return {"control_days": len(units), "from_units_with_0_active_days": sum(u in zero for u in units),
            "from_units_below_share": sum(u in low for u in units),
            "units_with_0_active_days": len(zero), "units_below_share": len(low),
            "below_share": below_share}
