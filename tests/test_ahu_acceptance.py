"""AHU acceptance test of the heating stage: the AHU outputs are the same as at commit eb61d7c (Student Datasets
v2.0), with and without a fake heating loop in the input. Synthetic data only.
Run with `python tests/test_ahu_acceptance.py`. The baseline is tests/baseline/ahu_eb61d7c.pkl
(tests/make_ahu_baseline.py)."""
import sys
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent / "src"), str(HERE)]
from kimbo_ba import ap2, scores                         # noqa: E402
from make_ahu_baseline import ahu_outputs, OUT           # noqa: E402
from test_pipeline import fake_ap1, fast, P, TZ          # noqa: E402

BASE = pd.read_pickle(OUT)


@lru_cache(maxsize=None)
def current(with_heating: bool) -> dict:
    R = ap2.build(*fake_ap1(heating=with_heating), TZ, P)
    s, meta = scores.run(R, fast(P))
    return ahu_outputs(R, s, meta)


def _sorted(df: pd.DataFrame) -> pd.DataFrame:
    return df.sort_index() if isinstance(df.index, pd.MultiIndex) else df


# Floats are compared with an absolute tolerance: the baseline was written on Windows, and on another platform /
# BLAS the PCA and the detectors drift by up to about 1.5e-5 (advisor 12.12.2026). Flags, k, votes, the candidate
# masks, the episode boundaries and the pick of each k index stay exact.
ATOL = 1e-4


def _compare(with_heating: bool):
    cur = current(with_heating)
    for k in ("A_final", "B_final", "B_pca", "scores"):
        pd.testing.assert_frame_equal(_sorted(cur[k]), _sorted(BASE[k]), check_exact=False, rtol=0, atol=ATOL,
                                      obj=k)
    pd.testing.assert_frame_equal(_sorted(cur["flags"]), _sorted(BASE["flags"]), check_exact=True, obj="flags")
    # votes: the pick of each index exactly; the index values are not compared, because with the fast test setting
    # (n_init = 5) k-means can land in another local optimum at a k nobody picks (seen at k = 5 on Linux)
    pick = lambda v: [(r["k"], r["pick"]) for r in v]                    # noqa: E731
    assert cur["k"] == BASE["k"] and pick(cur["votes"]) == pick(BASE["votes"]) and cur["per_seed"] == BASE["per_seed"]
    e = ["method", "unit_id", "start"]
    pd.testing.assert_frame_equal(cur["episodes"].sort_values(e).reset_index(drop=True),
                                  BASE["episodes"].sort_values(e).reset_index(drop=True), check_exact=False,
                                  rtol=0, atol=ATOL)
    for c in [c for c in BASE["scores"].columns if c.startswith("cand_")]:
        assert np.array_equal(_sorted(cur["scores"])[c].to_numpy(), _sorted(BASE["scores"])[c].to_numpy()), c


def test_ahu_outputs_equal_the_eb61d7c_baseline_without_a_heating_loop():
    _compare(with_heating=False)


def test_ahu_outputs_equal_the_eb61d7c_baseline_with_a_heating_loop_in_the_input():
    _compare(with_heating=True)


if __name__ == "__main__":
    tests = [v for k, v in dict(globals()).items() if k.startswith("test_")]
    failed = 0
    for t in tests:
        try:
            t()
            print("ok  ", t.__name__)
        except Exception as e:                           # report every failure, not only the first
            failed += 1
            print("FAIL", t.__name__, "-", type(e).__name__, str(e)[:500])
    print(f"{len(tests) - failed} of {len(tests)} tests passed")
    sys.exit(1 if failed else 0)
