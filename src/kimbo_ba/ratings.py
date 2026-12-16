"""AP6.5: read the returned Ratings sheet, join the organiser key, and compute aggregates only.

- per method: counts per level and per analysis class over the method's own episodes (rate_once_credit_all: an
  item shared by several methods counts for each of them, once per own episode); strict and broad counts;
  cannot_judge share (in the denominator, counted as not useful); missing ratings;
- controls: counts per class and the control rate (strict / rated controls), descriptive only;
- repeats: pairs rated with the same level and with the same class;
- confidence: counts per kind and class, descriptive only (never in the usefulness count);
- explainability (only with explainability.enabled): (yes + partly) / rated episodes, per method;
- usefulness (classes listed under analysis.usefulness): X is ahead of Y when strict(X) - strict(Y) >= 2; a
  smaller difference is broken by the registered tiebreak in order: the explainability share (if asked), then the
  stability (AP5.3, passed in by the caller); otherwise the pair stays level.
No output carries a Case ID, unit or date.
"""
from pathlib import Path

import pandas as pd

from .package import levels


def load_ratings(path: Path, cfg: dict | None = None) -> pd.DataFrame:
    """The Ratings sheet as a DataFrame with the columns case_id, category, confidence and explainable (if
    present), comment."""
    from openpyxl import load_workbook
    wb = load_workbook(path, read_only=True, data_only=True)
    try:
        rows = list(wb["Ratings"].iter_rows(values_only=True))
    finally:
        wb.close()                                       # read-only mode keeps the file open until closed
    head = [str(h).strip() if h is not None else "" for h in rows[0]]
    df = pd.DataFrame([r[:len(head)] for r in rows[1:]], columns=head)
    ex = ((cfg or {}).get("explainability") or {}).get("column", "")
    names = {"Case ID": "case_id", "Category": "category", "Confidence": "confidence", ex: "explainable",
             "Comment": "comment"}
    df = df[[c for c in names if c and c in df]]
    df = df[df["Case ID"].notna()]
    return df.rename(columns=names)


def _mapped(ratings: pd.DataFrame, key: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    lv = {x["label"]: (x["code"], x["class"]) for x in levels(cfg)}
    cat = ratings.category.map(lambda v: v.strip() if isinstance(v, str) else v)
    unknown = sorted({v for v in cat.dropna() if v not in lv})
    if unknown:
        raise ValueError(f"categories not on the registered scale {cfg['scale']!r}: {unknown}")
    r = ratings.assign(level=cat.map(lambda v: lv[v][0] if v in lv else None),
                       rclass=cat.map(lambda v: lv[v][1] if v in lv else None))
    k = key[key.kind != "calibration"].copy()
    k["repeat_of"] = k.repeat_of.fillna("").astype(str)
    extra = sorted(set(r.case_id) - set(k.case_id))
    if extra:
        raise ValueError(f"{len(extra)} rated Case IDs are not in the key")
    cols = ["case_id", "level", "rclass"] + [c for c in ("confidence", "explainable") if c in r]
    return k.merge(r[cols], on="case_id", how="left")


def usefulness(per_method: pd.DataFrame, cfg: dict, stability: dict | None = None) -> pd.DataFrame:
    """Row method vs column method: ahead / behind (strict difference >= the registered margin), else the
    registered tiebreaks in order ("ahead (explainability)", ...), else level."""
    U = cfg["analysis"]["usefulness"]
    s, d = per_method.strict_count, int(U["ahead_if_difference_ge"])
    methods = list(per_method.index)

    def one(x, y):
        if x == y:
            return "level"
        if s[x] - s[y] >= d:
            return "ahead"
        if s[y] - s[x] >= d:
            return "behind"
        for t in U.get("tiebreak", []):
            if t == "explainability" and "explainable_share" in per_method:
                a, b = per_method.explainable_share[x], per_method.explainable_share[y]
            elif t == "stability" and stability:
                a, b = stability.get(x), stability.get(y)
            else:
                continue
            if a is None or b is None or pd.isna(a) or pd.isna(b) or a == b:
                continue
            return f"{'ahead' if a > b else 'behind'} ({t})"
        return "level"
    return pd.DataFrame({x: {y: one(x, y) for y in methods} for x in methods}).T


def analyse(ratings: pd.DataFrame, key: pd.DataFrame, cfg: dict, cls: str, stability: dict | None = None) -> dict:
    """stability: method -> AP5.3 stability (higher = more stable), only for the usefulness tiebreak."""
    A = cfg["analysis"]
    methods = list(cfg["methods"])
    lv_codes = [x["code"] for x in levels(cfg)]
    classes = list(cfg["analysis_classes"])
    m = _mapped(ratings, key, cfg)
    orig = m[m.repeat_of == ""]

    per_method = []
    cand = orig[orig.kind == "candidate"]
    for meth in methods:
        w = cand[f"n_ep_{meth}"].fillna(0).astype(int)
        g = cand[w > 0].assign(w=w[w > 0])
        row = {"method": meth, "episodes": int(g.w.sum()), "missing": int(g.w[g.level.isna()].sum())}
        row.update({f"level_{c}": int(g.w[g.level == c].sum()) for c in lv_codes})
        row.update({f"class_{c}": int(g.w[g.rclass == c].sum()) for c in classes})
        row["strict_count"] = int(g.w[g.rclass.isin(A["strict_count"])].sum())
        row["broad_count"] = int(g.w[g.rclass.isin(A["broad_count"])].sum())
        row["shared_items"] = int((g.methods.str.count(";") > 0).sum())
        ex = cfg.get("explainability", {})
        if ex.get("enabled") and "explainable" in g:
            asked = g[g.explainable.notna()]
            row["explainable_share"] = (float(asked.w[asked.explainable.isin(ex["counts_as_explainable"])].sum()
                                              / asked.w.sum()) if len(asked) else None)
        per_method.append(row)
    per_method = pd.DataFrame(per_method).set_index("method")

    ctrl = orig[orig.kind == "control"]
    rated = ctrl[ctrl.level.notna()]
    controls = {"controls": int(len(ctrl)), "rated": int(len(rated)),
                **{f"class_{c}": int((rated.rclass == c).sum()) for c in classes},
                "control_rate_strict": (float(rated.rclass.isin(A["strict_count"]).mean()) if len(rated) else None)}

    rep = m[m.repeat_of != ""].merge(m[["case_id", "level", "rclass"]], left_on="repeat_of", right_on="case_id",
                                     suffixes=("", "_orig"))
    both = rep[rep.level.notna() & rep.level_orig.notna()]
    repeats = {"pairs": int(len(rep)), "rated_both": int(len(both)),
               "same_level": int((both.level == both.level_orig).sum()),
               "same_class": int((both.rclass == both.rclass_orig).sum())}

    out = {"class": cls, "scale": cfg["scale"], "per_method": per_method, "controls": controls, "repeats": repeats}
    if "confidence" in m:
        out["confidence"] = (orig[orig.level.notna()].groupby(["kind", "rclass", "confidence"]).size()
                             .rename("n").reset_index())
    U = A.get("usefulness", {})
    if cls in U.get("classes", []):
        out["usefulness"] = usefulness(per_method, cfg, stability)
    return out


def _md(df: pd.DataFrame) -> str:
    head = "| " + " | ".join(map(str, df.columns)) + " |"
    return "\n".join([head, "|" + "---|" * len(df.columns)]
                     + ["| " + " | ".join(map(str, r)) + " |" for r in df.itertuples(index=False)])


def report(res: dict) -> str:
    """Markdown with the aggregates (no Case ID, unit or date)."""
    L = [f"# Ratings — class `{res['class']}`, scale `{res['scale']}`\n", "## Per method\n",
         _md(res["per_method"].reset_index()), "\n## Controls\n",
         "\n".join(f"- {k}: {v}" for k, v in res["controls"].items()), "\n## Repeats\n",
         "\n".join(f"- {k}: {v}" for k, v in res["repeats"].items())]
    if "usefulness" in res:
        L += ["\n## Usefulness (row vs column; strict count, ahead if the difference is >= 2)\n",
              _md(res["usefulness"].rename_axis("method").reset_index())]
    if "confidence" in res:
        L += ["\n## Confidence (descriptive only)\n", _md(res["confidence"])]
    return "\n".join(L) + "\n"
