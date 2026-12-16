"""Run record: which code, configuration and sources produced a set of results (R-10).

Written next to the report as run_record.json. It holds no measured values: commit, uncommitted changes, hashes
of the config files, source fingerprints (file name, size, modification time), package versions, timings.
"""
import hashlib
import json
import platform
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def _git(*args) -> str:
    try:
        return subprocess.run(["git", "-C", str(ROOT), *args], capture_output=True, text=True,
                              timeout=20).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return ""


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()[:16]


def _versions() -> dict:
    out = {"python": platform.python_version()}
    for name in ["pandas", "numpy", "duckdb", "sklearn", "pyod", "yaml"]:
        mod = sys.modules.get(name)
        if mod is None:
            try:
                mod = __import__(name)
            except ImportError:
                continue
        out[name] = getattr(mod, "__version__", "?")
    return out


def build(run_name: str, argv: list, sources: list, extra: dict | None = None) -> dict:
    status = _git("status", "--porcelain", "--untracked-files=no")
    return {
        "run": run_name,
        "argv": argv,
        "finished_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "git_commit": _git("rev-parse", "HEAD"),
        "git_branch": _git("rev-parse", "--abbrev-ref", "HEAD"),
        "uncommitted_changes": bool(status),
        "changed_files": status.splitlines(),
        "config_sha256": {p.name: _sha256(p) for p in sorted((ROOT / "config").glob("*.yaml"))},
        "sources": sorted(sources),
        "versions": _versions(),
        **(extra or {}),
    }


def write(record: dict, *paths: Path) -> None:
    text = json.dumps(record, indent=2, ensure_ascii=False)
    for p in paths:
        Path(p).parent.mkdir(parents=True, exist_ok=True)
        Path(p).write_text(text, encoding="utf-8")
