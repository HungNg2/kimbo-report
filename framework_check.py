"""Does the data-agnostic framework survive the new export (Nov 2025 - Aug 2026, monthly zips, more sites)?

Runs the UNCHANGED AP1 adapter rules (roles, unit templates, validity) on every monthly zip that contains data.
Nothing in config/ is changed. Output: reports/framework_check/framework_check.md
Derived data goes to <work>/new_check (drive D only). Plant names are never printed: a plant without an
equipment code in brackets is shown as P<n>.
"""
import json
import re
import sys
import zipfile
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))
from kimbo_ba.config import RAW, WORK, REPORTS, TEMPLATES, require_vault   # noqa: E402
from kimbo_ba import discover, store, units                                 # noqa: E402

require_vault()

NEW = WORK / "new_check"
EXTRACT = NEW / "extracted"
REP = REPORTS / "framework_check"
REP.mkdir(parents=True, exist_ok=True)
EXTRACT.mkdir(parents=True, exist_ok=True)
TRADE_OF = {"heating": "heating", "cooling": "cooling", "air": "ventilation"}
CODE_RE = re.compile(r"^([A-Za-z]{2,4}\d{1,4}|\d{6})$")

# ---------------------------------------------------------------- 1. find monthly zips, extract those with data
rows = []
for z in sorted(RAW.glob("*_nov2025-aug2026/*.zip")):
    _, site, trade, start, end = z.stem.split("_")
    with zipfile.ZipFile(z) as zf:
        mname = [n for n in zf.namelist() if n.endswith("manifest.json")][0]
        head = json.loads(zf.read(mname))
        s = head["series"]
        pts = sum(x["n_points"] for x in s)
        rows.append({"zip": z.name, "site": site, "trade_short": TRADE_OF[trade], "month": start[:6],
                     "series": len(s), "with_data": sum(x["n_points"] > 0 for x in s), "points": pts,
                     "truncated": sum(bool(x.get("truncated")) for x in s),
                     "errors": sum(bool(x.get("error")) for x in s)})
        target = EXTRACT / z.stem
        if pts > 0 and not target.exists():
            zf.extractall(target)
        rows[-1]["dir"] = str(target / Path(mname).parent) if pts > 0 else ""
inv = pd.DataFrame(rows)
print(f"zips: {len(inv)}, with data: {(inv.points > 0).sum()}")

# ---------------------------------------------------------------- 2. adapter layer, unchanged
b = inv[inv.points > 0].copy()
b["bundle"] = b.site + "_" + b.trade_short + "_" + b.month
bundles = b[["bundle", "site", "trade_short", "dir"]]
pq = store.build_parquet(bundles, NEW)
con = store.connect(NEW)
stats = store.datapoint_stats(con)
dp_m = discover.load_datapoints(bundles)                       # one row per datapoint and month
dp = (dp_m.sort_values("bundle").groupby("datapoint_id", as_index=False)
      .agg({**{c: "last" for c in dp_m.columns if c not in ("datapoint_id", "n_points", "has_data", "bundle")},
            "n_points": "sum", "has_data": "any"}))
dp["bundle"] = dp.site + "_" + dp.trade_short
dp = discover.refine_configuration(dp, stats)

# anonymous plant labels
plants = dp[["site", "plant_name"]].drop_duplicates().reset_index(drop=True)
plants["label"] = [pc if CODE_RE.match(str(pc)) else f"P{i}" for i, pc in
                   enumerate(plants.plant_name.str.extract(r"\(([^)]+)\)")[0].fillna(""))]
dp = dp.merge(plants, on=["site", "plant_name"])
dp["plant_code"] = dp.label
has_code = plants.label.str.match(r"^P\d+$").groupby(plants.site).mean().rename("plants_without_code")

lc, lr, l_inc = units.water_loops(dp, stats, TEMPLATES["water_loop"])
ac, ar, v_other = units.air_handling_units(dp, stats, TEMPLATES["ahu"])
cat = pd.concat([lc, ac], ignore_index=True)
roles = pd.concat([lr, ar], ignore_index=True)

# ---------------------------------------------------------------- 3. approximate valid unit-days
# valid ~ every required channel has samples in >= 20 local hours (gap rule not applied here)
hours = con.execute("""
    SELECT datapoint_id,
           CAST(timezone('Europe/Berlin', to_timestamp(timestamp_ms / 1000)) AS DATE) AS d,
           count(DISTINCT hour(timezone('Europe/Berlin', to_timestamp(timestamp_ms / 1000)))) AS h
    FROM obs GROUP BY 1, 2""").df()
REQ = {"ahu": ["T_sup", "T_ext", "FAN"]}
ud = []
for u in cat.itertuples():
    req = REQ.get(u.cls, ["F", "R"])
    ids = roles[(roles.unit_id == u.unit_id) & roles.role.isin(req)].datapoint_id
    if len(ids) < len(req):
        continue
    h = hours[hours.datapoint_id.isin(ids)].groupby("d").h.agg(["min", "size"])
    ok = h[(h["size"] == len(req)) & (h["min"] >= 20)]
    ud.append({"unit_id": u.unit_id, "site": u.site, "cls": u.cls, "valid_days": len(ok),
               "first": ok.index.min(), "last": ok.index.max()})
ud = pd.DataFrame(ud)

# ---------------------------------------------------------------- 4. report
def md(df):
    head = "| " + " | ".join(map(str, df.columns)) + " |"
    return "\n".join([head, "|" + "---|" * len(df.columns)] +
                     ["| " + " | ".join(str(v).replace("|", "\\|") for v in r) + " |" for r in df.itertuples(index=False)])


L = ["# Framework check on the new export (Nov 2025 – Aug 2026)\n",
     "AP1 adapter rules applied unchanged. Valid unit-days are approximate (>= 20 hours with data in every "
     "required channel; the 3-h gap rule is not applied).\n", "## 1. Inventory\n"]
inv_s = inv.groupby(["site", "trade_short"]).agg(
    zips=("zip", "size"), months_with_data=("points", lambda x: int((x > 0).sum())),
    first_month=("month", lambda x: x[inv.loc[x.index, "points"] > 0].min() if (inv.loc[x.index, "points"] > 0).any() else "-"),
    points_M=("points", lambda x: round(x.sum() / 1e6, 2)), truncated=("truncated", "sum"),
    errors=("errors", "sum")).reset_index()
L.append(md(inv_s))

L.append("\n## 2. Layer 2 — semantic roles (populated datapoints)\n")
pdp = dp[dp.has_data].merge(stats[["datapoint_id", "median_gap_s"]], on="datapoint_id", how="left", suffixes=("", "_s"))
gap_col = "median_gap_s_s" if "median_gap_s_s" in pdp.columns else "median_gap_s"
rs = pdp.groupby(["site", "trade_short"]).agg(
    datapoints=("datapoint_id", "size"),
    unknown_share=("role", lambda r: round((r == "unknown").mean(), 3)),
    excluded_share=("role", lambda r: round((r == "excluded").mean(), 3)),
    heartbeat_share=(gap_col, lambda g: round((g <= 960).mean(), 2))).reset_index()
rs = rs.merge(has_code.reset_index(), on="site", how="left")
rs["plants_without_code"] = rs.plants_without_code.round(2)
L.append(md(rs))
unk = pdp[pdp.role == "unknown"].property_type.value_counts().head(10).reset_index()
L.append("\nProperty types with role 'unknown' (top 10):\n")
L.append(md(unk) if len(unk) else "none")

L.append("\n## 3. Layer 3 — unit templates\n")
uc = cat.groupby(["site", "cls"]).size().unstack(fill_value=0).reset_index() if len(cat) else pd.DataFrame()
L.append(md(uc) if len(uc) else "no units")
vo = v_other.groupby("site").agg(non_ahu_plants=("plant_code", "size"),
                                 with_supply_air=("has_supply_air", "sum")).reset_index() if len(v_other) else pd.DataFrame()
L.append("\nVentilation plants that do not match the AHU template:\n")
L.append(md(vo) if len(vo) else "none")
# what do supply-air plants that miss the template contain?
miss = v_other[v_other.has_supply_air] if len(v_other) else pd.DataFrame(columns=["site", "plant_code"])
mk = dp[dp.has_data & dp.set_index(["site", "plant_code"]).index.isin(list(zip(miss.site, miss.plant_code)))]
L.append("\nMost frequent keys in those plants (supply air present, template not met):\n")
L.append(md(mk.key.value_counts().head(15).reset_index()) if len(mk) else "none")

L.append("\n## 4. Rule Q2 — enough data for a quantitative comparison (>= 5 units, >= 100 unit-days)\n")
if len(ud):
    q2 = ud.groupby(["site", "cls"]).agg(units=("unit_id", "size"), valid_unit_days=("valid_days", "sum"),
                                         first=("first", "min"), last=("last", "max")).reset_index()
    q2["Q2_per_site"] = (q2.units >= 5) & (q2.valid_unit_days >= 100)
    L.append(md(q2))
    q2c = ud.groupby("cls").agg(units=("unit_id", "size"), valid_unit_days=("valid_days", "sum"),
                                sites=("site", "nunique")).reset_index()
    q2c["Q2_pooled"] = (q2c.units >= 5) & (q2c.valid_unit_days >= 100)
    L.append("\nPooled over sites:\n")
    L.append(md(q2c))

L.append("\n## 5. Same datapoints as the 30-day export? (sites 10018, 10026)\n")
old = pd.read_parquet(WORK / "meta" / "datapoints.parquet")[["datapoint_id", "site", "trade_short"]]
cmp_ = []
for (s, t), g in dp[dp.site.isin(["10018", "10026"])].groupby(["site", "trade_short"]):
    o = set(old[(old.site == s) & (old.trade_short == t)].datapoint_id)
    n = set(g.datapoint_id)
    cmp_.append({"site": s, "trade": t, "old": len(o), "new": len(n), "common": len(o & n)})
L.append(md(pd.DataFrame(cmp_)))
# ---------------------------------------------------------------- 6. adapter-only fix: normalise module names
# Some sites write the air direction into the module name ("Luftkanal Zuluft"); the medium already carries it.
dp2 = dp.copy()
dp2["mod_t"] = dp2.mod_t.str.replace(r"\s+(Zuluft|Abluft|Fortluft|Außenluft|Umluft)$", "", regex=True)
dp2["key"] = dp2.mod_t + " | " + dp2.med_t + " | " + dp2.agg_t + " | " + dp2.property_type.fillna("")
ac2, ar2, _ = units.air_handling_units(dp2, stats, TEMPLATES["ahu"])
ud2 = []
for u in ac2[ac2.cls == "ahu"].itertuples():
    ids = ar2[(ar2.unit_id == u.unit_id) & ar2.role.isin(REQ["ahu"])].datapoint_id
    h = hours[hours.datapoint_id.isin(ids)].groupby("d").h.agg(["min", "size"])
    ok = h[(h["size"] == 3) & (h["min"] >= 20)]
    ud2.append({"site": u.site, "unit_id": u.unit_id, "valid_days": len(ok),
                "first": ok.index.min(), "last": ok.index.max()})
ud2 = pd.DataFrame(ud2)
L.append("\n## 6. Same AHU template after normalising module names (adapter-only change)\n")
L.append(md(ac2.groupby(["site", "cls"]).size().unstack(fill_value=0).reset_index()))
if len(ud2):
    L.append("\n" + md(ud2.groupby("site").agg(ahu=("unit_id", "size"), valid_unit_days=("valid_days", "sum"),
                                                 first=("first", "min"), last=("last", "max")).reset_index()))
    L.append(f"\nPooled: {len(ud2)} AHUs, {int(ud2.valid_days.sum())} valid unit-days, "
             f"{ud2.site.nunique()} sites.")
inc2 = ac2[ac2.cls == "ahu_incomplete"].groupby(["site", "missing_required"]).size().reset_index(name="plants")
L.append("\nStill incomplete (what is missing):\n")
L.append(md(inc2) if len(inc2) else "none")
(REP / "framework_check.md").write_text("\n".join(L), encoding="utf-8")
print("\n".join(L))
