"""AP1.3: recognise equipment units with content-based templates.

water loop  = a flow/return temperature pair sharing plant, module, primary/secondary side and heat meter
air handling unit (AHU) = supply-air temperature + extract-air temperature + supply-fan command/switch
Everything else is listed for description only.
"""
import re

import numpy as np
import pandas as pd


def _ascii(s: str) -> str:
    for a, b in (("ä", "ae"), ("ö", "oe"), ("ü", "ue"), ("Ä", "Ae"), ("Ö", "Oe"), ("Ü", "Ue"), ("ß", "ss")):
        s = s.replace(a, b)
    return re.sub(r"[^A-Za-z0-9]", "", s)


def _pick(cands: pd.DataFrame, stats: pd.DataFrame):
    """Best datapoint among candidates for one role: most distinct values, then most samples."""
    c = cands.drop(columns=[x for x in ("n", "n_distinct") if x in cands.columns])
    c = c.merge(stats[["datapoint_id", "n", "n_distinct"]], on="datapoint_id", how="left")
    c[["n", "n_distinct"]] = c[["n", "n_distinct"]].fillna(0)
    c = c[c.n > 0].sort_values(["n_distinct", "n"], ascending=False)
    if c.empty:
        return None, 0
    return c.iloc[0], len(c)


def water_loops(dp: pd.DataFrame, stats: pd.DataFrame, tpl: dict):
    f_re, r_re = tpl["flow_property"], tpl["return_property"]
    w = dp[dp.trade_short.isin(["heating", "cooling"])
           & (dp.property_type.fillna("").str.match(f_re) | dp.property_type.fillna("").str.match(r_re))].copy()
    w["kind"] = np.where(w.property_type.str.match(f_re), "F", "R")
    w["side"] = np.select([w.med_t.str.contains("Primär"), w.med_t.str.contains("Sekundär")], ["pri", "sec"], "")
    w["meter"] = w.aggregate_name.fillna("").where(w.aggregate_name.fillna("").str.contains("zähler"), "")
    w["module"] = w.module_name.fillna("")
    keys = ["site", "trade_short", "plant_code", "module", "side", "meter"]
    complete = w.groupby(keys).kind.agg(lambda k: {"F", "R"} <= set(k))
    n_modules = complete[complete].reset_index().groupby(["site", "plant_code"]).module.nunique()
    n_loops = complete[complete].reset_index().groupby(["site", "plant_code"]).size()

    cat, roles, incomplete = [], [], []
    for key, g in w.groupby(keys):
        site, trade, plant, module, side, meter = key
        f, r = g[g.kind == "F"], g[g.kind == "R"]
        fb, nf = _pick(f, stats) if len(f) else (None, 0)
        rb, nr = _pick(r, stats) if len(r) else (None, 0)
        if fb is None or rb is None:
            incomplete.append({"site": site, "trade": trade, "plant_code": plant, "module": module, "side": side,
                               "meter": meter, "flow_series": len(f), "return_series": len(r)})
            continue
        media = f"{fb.med_t} {rb.med_t}"
        if re.search(tpl["transfer_station_module"], module):
            cls = "transfer_station"
        elif re.search(tpl["medium_heating"], media):
            cls = "heating_loop"
        elif re.search(tpl["medium_cooling"], media):
            cls = "cooling_loop"
        else:
            cls = f"{trade}_loop"
        parts = [site, plant]
        if n_modules.get((site, plant), 1) > 1:
            parts.append(_ascii(module))
        if side:
            parts.append(side)
        if meter:
            parts.append("WMZ" + (re.findall(r"\d+", meter) or [""])[0])
        if n_loops.get((site, plant), 1) > 1 and len(parts) == 2:
            parts.append(_ascii(module))
        uid = "_".join(parts)
        cool = bool(re.search(tpl["medium_cooling"], media)) if cls != "heating_loop" else False
        cat.append({"unit_id": uid, "site": site, "trade": trade, "cls": cls, "plant_code": plant,
                    "module": module, "side": side or "single", "meter": meter,
                    "medium": "cooling" if cool else "heating", "dT_sign": -1 if cool else 1, "fan_kind": ""})
        for role, best, n in (("F", fb, nf), ("R", rb, nr)):
            roles.append({"unit_id": uid, "role": role, "datapoint_id": best.datapoint_id, "key": best.key,
                          "property_type": best.property_type, "unit": best.unit, "n_candidates": n})
    return pd.DataFrame(cat), pd.DataFrame(roles), pd.DataFrame(incomplete)


def unit_plant_types(roles: pd.DataFrame, dp: pd.DataFrame) -> pd.Series:
    """plant_type (v2.0 type column) of each unit: the most frequent value over its role datapoints; '(none)'
    when the export has no type columns or the datapoints carry none. Report only (decision 11.12.2026): it never
    changes the template-based classification."""
    units = pd.Index(roles.unit_id.unique(), name="unit_id")
    if "plant_type" not in dp.columns:
        return pd.Series("(none)", index=units, name="plant_type")
    m = roles[["unit_id", "datapoint_id"]].merge(dp[["datapoint_id", "plant_type"]], on="datapoint_id", how="left")
    m = m.dropna(subset=["plant_type"])
    best = m.groupby("unit_id").plant_type.agg(lambda x: x.value_counts().index[0])
    return best.reindex(units).fillna("(none)").rename("plant_type")


def fan_source_table(cat: pd.DataFrame) -> pd.DataFrame:
    """AHUs (cls 'ahu') per site by the source of the FAN role: ControlCommand or the SwitchingCommand fallback
    (binary 0/1 stored as 0/100 %). Counts only."""
    a = cat[cat.cls == "ahu"]
    t = pd.crosstab(a.site, a.fan_kind).reindex(columns=["command", "switch"], fill_value=0)
    t.columns = ["ControlCommand", "SwitchingCommand_fallback"]
    return t.reset_index()


def air_handling_units(dp: pd.DataFrame, stats: pd.DataFrame, tpl: dict):
    v = dp[(dp.trade_short == "ventilation") & dp.has_data]
    cat, roles, others = [], [], []
    for (site, plant), g in v.groupby(["site", "plant_code"]):
        chosen = {}
        fan_kind = ""
        for role, keys in {**tpl["required"], **tpl["optional"]}.items():
            for k in keys:                       # keys are in order of preference
                best, n = _pick(g[g.key == k], stats)
                if best is not None:
                    chosen[role] = (best, n)
                    if role == "FAN":
                        fan_kind = "switch" if k.endswith("SwitchingCommand") else "command"
                    break
        req = list(tpl["required"])
        if all(r in chosen for r in req):
            cls = "ahu"
        elif "T_sup" in chosen or "FAN" in chosen:
            cls = "ahu_incomplete"
        else:
            others.append({"site": site, "plant_code": plant, "datapoints": len(g),
                           "has_supply_air": bool((g.med_t == "Zuluft").any())})
            continue
        uid = f"{site}_{plant}"
        cat.append({"unit_id": uid, "site": site, "trade": "ventilation", "cls": cls, "plant_code": plant,
                    "module": "", "side": "", "meter": "", "medium": "air", "dT_sign": 0, "fan_kind": fan_kind,
                    "missing_required": ",".join(r for r in req if r not in chosen)})
        for role, (best, n) in chosen.items():
            roles.append({"unit_id": uid, "role": role, "datapoint_id": best.datapoint_id, "key": best.key,
                          "property_type": best.property_type, "unit": best.unit, "n_candidates": n})
    return pd.DataFrame(cat), pd.DataFrame(roles), pd.DataFrame(others)


def _meter_number(meter: str) -> int:
    n = re.findall(r"\d+", meter or "")
    return int(n[0]) if n else 10 ** 9


def one_unit_per_circuit(cat: pd.DataFrame):
    """Heating stage (D-44, rule H-7 of config/preregistration_heating.yaml): one scored unit per hydraulic circuit.

    Among the heating loops with status 'ok' only (a flagged circuit never removes its ok meter): group by (site,
    plant_code, module, side). A group with a circuit (empty `meter`) keeps its circuit unit(s) and drops its meter
    units; a meter-only group keeps the meter with the lowest number in its name (then the lowest unit_id). The
    decision uses names only, never data. A plant whose heating loops are all meters (a meter-only plant such as
    10018_MtrH01) is kept whole: the metadata cannot link its meters to the circuits they may measure; it is
    reported as a limitation. Whether a plant is meter-only is read from all its heating loops, whatever their
    status (metadata), so a plant whose circuit is flagged is not a meter-only plant. Pri/sec of one transfer are two
    circuits.
    Returns (kept catalogue rows, info) with info = dropped units per site, meter-only plants (site, plant_code,
    units), the number of units without status ok, and the dropped unit ids."""
    h = cat[cat.cls == "heating_loop"].copy()
    h["meter"] = h["meter"].fillna("").astype(str)
    h["is_meter"] = h.meter != ""
    all_meters = h.groupby(["site", "plant_code"]).is_meter.transform("all")   # over every status: metadata
    n_not_ok = int((h.status != "ok").sum())
    ok = h.status == "ok"
    h, plant_all_meters = h[ok].copy(), all_meters[ok]
    keep = pd.Series(True, index=h.index)
    for _, g in h[~plant_all_meters].groupby(["site", "plant_code", "module", "side"]):
        if (~g.is_meter).any():
            keep[g.index[g.is_meter]] = False
        elif len(g) > 1:
            order = sorted(g.index, key=lambda i: (_meter_number(g.at[i, "meter"]), g.at[i, "unit_id"]))
            keep[order[1:]] = False
    dropped = h[~keep]
    mop = (h[plant_all_meters].groupby(["site", "plant_code"]).size().rename("units").reset_index()
           if plant_all_meters.any() else pd.DataFrame(columns=["site", "plant_code", "units"]))
    info = {"dropped_per_site": dropped.groupby("site").size().rename("dropped"),
            "dropped_units": sorted(dropped.unit_id), "meter_only_plants": mop, "status_not_ok": n_not_ok}
    return h[keep].drop(columns="is_meter"), info
