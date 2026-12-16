"""Smoke test of run_ap2.main and run_scores.main on a synthetic AP1 output in a temporary folder (no real data).
Also checks that both reports carry aggregates only: no calendar date of any unit-day.
Run with `python tests/test_scripts.py`."""
import hashlib
import json
import re
import shutil
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))
import run_ap2                                  # noqa: E402
import run_scores                               # noqa: E402
from kimbo_ba import prereg                     # noqa: E402
from test_pipeline import fake_ap1, fast, P     # noqa: E402

DATE = re.compile(r"20\d\d-\d\d-\d\d")


def test_ap2_and_scores_scripts_write_outputs_and_aggregate_reports():
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        ap1 = tmp / "ap1"
        ap1.mkdir()
        ts, ud, cat = fake_ap1()
        ts.to_parquet(ap1 / "unit_ts.parquet", index=False)
        ud.to_parquet(ap1 / "unit_day.parquet", index=False)
        cat.to_parquet(ap1 / "unit_catalog.parquet", index=False)
        run_ap2.main(ap1, tmp / "ap2", tmp / "rep_ap2", P, 28, "fake")
        for f in ("A_final", "B_pca", "flags", "ap2_meta"):
            assert any((tmp / "ap2").glob(f"{f}.*")), f
        rep = (tmp / "rep_ap2" / "AP2_report.md").read_text(encoding="utf-8")
        assert "Q4" in rep and not DATE.search(rep), "AP2 report must not list unit-days"
        s, eps, meta = run_scores.main(tmp / "ap2", tmp / "scores", tmp / "rep_scores", fast(P), "fake", "0" * 40)
        assert (tmp / "scores" / "scores.parquet").exists() and len(eps) > 0
        rep2 = (tmp / "rep_scores" / "SCORES_report.md").read_text(encoding="utf-8")
        assert "N_stat" in rep2 and not DATE.search(rep2), "scores report must not list unit-days"
        assert "warmup_feature days after the first" in rep and "no_reference" in rep2


def write_fake_ap1(tmp: Path, heating: bool = False) -> Path:
    ap1 = tmp / "ap1"
    ap1.mkdir()
    ts, ud, cat = fake_ap1(heating=heating)
    ts.to_parquet(ap1 / "unit_ts.parquet", index=False)
    ud.to_parquet(ap1 / "unit_day.parquet", index=False)
    cat.to_parquet(ap1 / "unit_catalog.parquet", index=False)
    return ap1


def write_fake_ap1_heating(tmp: Path) -> Path:
    """The synthetic AP1 output with the AHUs plus a heating circuit and its heat meter (heating stage tests)."""
    return write_fake_ap1(tmp, heating=True)


def test_scores_refuse_ap2_output_built_with_another_prereg_file():
    """Advisor review 11.12, finding 2: AP2 runs on the draft; after the lock run_scores.py must not read
    matrices built with other parameters."""
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        ap1 = write_fake_ap1(tmp)
        pre = tmp / "preregistration.yaml"
        shutil.copyfile(ROOT / "config" / "preregistration.yaml", pre)
        run_ap2.main(ap1, tmp / "ap2", tmp / "rep_ap2", P, 28, "fake", prereg_path=pre)
        meta = json.loads((tmp / "ap2" / "ap2_meta.json").read_text(encoding="utf-8"))
        assert meta["prereg_sha256"] == hashlib.sha256(pre.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
        crlf = tmp / "crlf.yaml"
        crlf.write_bytes(pre.read_bytes().replace(b"\r\n", b"\n").replace(b"\n", b"\r\n"))
        prereg.check_ap2_prereg(meta, prereg.file_sha256(crlf))      # line endings alone never stop scoring
        pre.write_text(pre.read_text(encoding="utf-8").replace("status: draft", "status: locked")   # locked and
                       + "\n# edited after run_ap2.py ran\n", encoding="utf-8")                  # always changed
        try:
            run_scores.main(tmp / "ap2", tmp / "scores", tmp / "rep_scores", fast(P), "fake", "0" * 40,
                            prereg_path=pre)
        except SystemExit as e:
            assert "run_ap2.py" in str(e)
        else:
            raise AssertionError("run_scores.py must refuse AP2 output built with another pre-registration")
        assert not (tmp / "scores" / "scores.parquet").exists()


def test_window_56_scores_isolation_forest_only_and_labels_the_report():
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        ap1 = write_fake_ap1(tmp)
        run_ap2.main(ap1, tmp / "ap2_w56", tmp / "rep_ap2", P, 56, "fake")
        s, eps, meta = run_scores.main(tmp / "ap2_w56", tmp / "scores_w56", tmp / "rep_scores", fast(P), "fake",
                                       "0" * 40)
        assert set(eps.method) <= {"iforest", "iforest_other"} and "cand_lof" not in s.columns
        rep = (tmp / "rep_scores" / "SCORES_report.md").read_text(encoding="utf-8")
        assert "appendix only" in rep and not DATE.search(rep)


if __name__ == "__main__":
    tests = [v for k, v in dict(globals()).items() if k.startswith("test_")]
    failed = 0
    for t in tests:
        try:
            t()
            print("ok  ", t.__name__)
        except Exception as e:                           # report every failure, not only the first
            failed += 1
            print("FAIL", t.__name__, "-", type(e).__name__, e)
    print(f"{len(tests) - failed} of {len(tests)} tests passed")
    sys.exit(1 if failed else 0)
