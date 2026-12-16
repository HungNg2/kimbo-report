"""Write the AHU acceptance baseline (synthetic data only) with the code of the current checkout.

The baseline in tests/baseline/ahu_eb61d7c.pkl was written with this script at commit eb61d7c (Student Datasets
v2.0, before the heating stage). tests/test_ahu_acceptance.py compares the AHU outputs of the current code with it,
with and without a fake heating loop in the input. Rewrite the baseline only on purpose (a decided AHU change):
    python tests/make_ahu_baseline.py
"""
import sys
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent / "src"), str(HERE)]
from kimbo_ba import ap2, scores                 # noqa: E402
from kimbo_ba.select import episodes             # noqa: E402
from test_pipeline import fake_ap1, fast, P, TZ  # noqa: E402

OUT = HERE / "baseline" / "ahu_eb61d7c.pkl"


def ahu_outputs(ap2_out: dict, s: pd.DataFrame, meta: dict) -> dict:
    """The AHU outputs the acceptance test compares."""
    eps = []
    for m in scores.METHODS + ["iforest_other"]:
        c = s[s[f"cand_{m}"]].reset_index()[["unit_id", "local_date", m]].rename(columns={m: "score"})
        eps.append(episodes(c).assign(method=m))
    return {"A_final": ap2_out["A_final"], "B_final": ap2_out["B_final"], "B_pca": ap2_out["B_pca"],
            "flags": ap2_out["flags"], "scores": s, "k": meta["k"], "votes": meta["votes"],
            "per_seed": meta["per_seed"], "episodes": pd.concat(eps, ignore_index=True)}


if __name__ == "__main__":
    R = ap2.build(*fake_ap1(), TZ, P)
    s, meta = scores.run(R, fast(P))
    OUT.parent.mkdir(exist_ok=True)
    pd.to_pickle(ahu_outputs(R, s, meta), OUT)
    print("written:", OUT)
