"""Repository checks that need no data: requirements.txt names every package the code imports, and every test file
run as `python tests/<file>.py` exits with a nonzero code when a test fails. Run with `python tests/test_repo_hygiene.py`.
"""
import ast
import contextlib
import io
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

# import name -> distribution name in requirements.txt, where the two differ
DIST = {"sklearn": "scikit-learn", "yaml": "pyyaml"}
# imported directly but installed with a pinned package, and deliberately not pinned on its own, so that
# `pip install -r requirements.txt` keeps resolving the version that the pinned package chooses
TRANSITIVE = {"scipy": "scikit-learn"}


def _requirements() -> set:
    names = set()
    for line in (ROOT / "requirements.txt").read_text(encoding="utf-8").splitlines():
        line = line.split("#", 1)[0].strip()
        if line:
            names.add(re.split(r"[=<>!~\[; ]", line, maxsplit=1)[0].lower())
    return names


def _code_files():
    """The code that the user runs: the scripts at the top of the repo and the package under src/ (not tests/)."""
    return sorted(ROOT.glob("*.py")) + sorted((ROOT / "src").rglob("*.py"))


def _top_level_imports(path: Path) -> set:
    mods = set()
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(node, ast.Import):
            mods.update(a.name.split(".")[0] for a in node.names)
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            mods.add(node.module.split(".")[0])
    return mods


def _local_modules() -> set:
    return {p.stem for p in ROOT.glob("*.py")} | {p.name for p in (ROOT / "src").iterdir() if p.is_dir()}


def missing_requirements() -> dict:
    """Third-party modules imported by the code but not covered by requirements.txt, with the files importing them."""
    req, local, missing = _requirements(), _local_modules(), {}
    for f in _code_files():
        for mod in _top_level_imports(f):
            if mod in sys.stdlib_module_names or mod in local:
                continue
            dist = DIST.get(mod, mod).lower()
            if dist in req or TRANSITIVE.get(mod, "").lower() in req:
                continue
            missing.setdefault(dist, []).append(str(f.relative_to(ROOT)))
    return missing


def test_requirements_cover_every_third_party_import():
    missing = missing_requirements()
    assert not missing, f"requirements.txt lacks {missing}"


def test_openpyxl_is_pinned_for_the_review_package():
    """run_package.py writes the rating workbook with openpyxl (package.py, unit_table.py); ratings.py reads it."""
    assert "openpyxl" in _requirements()
    pinned = [l for l in (ROOT / "requirements.txt").read_text(encoding="utf-8").splitlines()
              if l.strip().lower().startswith("openpyxl")]
    assert pinned and "==" in pinned[0], pinned


def _main_block(path: Path) -> str:
    """Source of the file's `if __name__ == "__main__":` block."""
    text = path.read_text(encoding="utf-8")
    for node in ast.parse(text).body:
        if isinstance(node, ast.If) and "__name__" in ast.unparse(node.test) and "__main__" in ast.unparse(node.test):
            return ast.get_source_segment(text, node)
    raise AssertionError(f"{path.name} has no __main__ block")


def _exit_code(block: str, test_fn) -> int:
    """Run a test file's __main__ block on one test function alone and return the exit code the interpreter would
    give: the code of sys.exit, 1 for an exception that leaves the block, 0 if the block simply ends."""
    g = {"__name__": "__main__", "sys": sys, "test_only": test_fn}
    with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
        try:
            exec(compile(block, "<__main__ block>", "exec"), g)
        except SystemExit as e:
            return 0 if e.code is None else (e.code if isinstance(e.code, int) else 1)
        except Exception:
            return 1
    return 0


def _fails():
    raise AssertionError("synthetic failure")


def _passes():
    pass


def test_every_test_file_exits_nonzero_when_a_test_fails():
    for f in sorted((ROOT / "tests").glob("test_*.py")):
        if f.name == Path(__file__).name:
            continue
        block = _main_block(f)
        assert _exit_code(block, _fails) != 0, f"{f.name}: a failing test leaves exit code 0"
        assert _exit_code(block, _passes) == 0, f"{f.name}: passing tests give a nonzero exit code"


def test_this_file_exits_nonzero_when_a_test_fails():
    block = _main_block(Path(__file__))
    assert _exit_code(block, _fails) != 0 and _exit_code(block, _passes) == 0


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
