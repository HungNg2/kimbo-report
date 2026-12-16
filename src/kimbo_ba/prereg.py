"""Pre-registration files: load them; check that a file is locked, committed and unchanged since its lock commit;
check that the AP2 output was built with the locked files.

Two-stage lock (decision D-44, 11.12.2026): config/preregistration.yaml holds the AHU class and every shared
parameter and locks first; config/preregistration_heating.yaml holds only the heating keys and has its own lock
commit and hash. load_class("heating_loop") merges the heating keys into the AHU parameters. A heating run needs
both files locked and the AHU file unchanged since its lock commit; an AHU run needs only the AHU file.

Review file (user decision 11.12 "C: khoá hai file"): config/preregistration_review.yaml holds the review
presentation (R-2 item, R-3 scale, confidence, repeats, page layout, per-class numbers) and locks right after the
meeting of 16.12. Scoring refuses until the scoring file(s) of its class AND the review file are locked, so no
candidate list exists before any decision that touches the review package (scores_lock_problems).
"""
import copy
import hashlib
import subprocess
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
PATH = ROOT / "config" / "preregistration.yaml"
PATH_HEATING = ROOT / "config" / "preregistration_heating.yaml"
PATH_REVIEW = ROOT / "config" / "preregistration_review.yaml"     # owned by the review stage, not written here
REL = {"ahu": "config/preregistration.yaml", "heating_loop": "config/preregistration_heating.yaml",
       "review": "config/preregistration_review.yaml"}
CLASSES = ("ahu", "heating_loop")
# top-level keys the heating file may hold (everything else is inherited from the AHU file)
HEATING_KEYS = {"version", "status", "parameters_locked_at", "class", "inherits_from", "inherits", "unit_class",
                "units", "activity", "rules", "features", "scaling", "measures", "review", "clarifications",
                "p4_lines_to_add", "deviations_from_P3"}
HEATING_SUBKEYS = {"rules": {"default_representation"}, "scaling": {"floors"}}


def load(path: Path = PATH) -> dict:
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def heating_key_problems(h: dict) -> list:
    """Keys of the heating file that belong to the AHU file (shared parameters are only inherited)."""
    out = [f"top-level key {k!r}" for k in h if k not in HEATING_KEYS]
    for top, allowed in HEATING_SUBKEYS.items():
        out += [f"{top}.{k}" for k in (h.get(top) or {}) if k not in allowed]
    return out


def load_class(cls: str, path: Path = PATH, heating_path: Path = PATH_HEATING) -> dict:
    """Parameters of one scored class in the layout the code reads (features, scaling, rules, ...).
    ahu: the AHU file as it is. heating_loop: the AHU file with the heating keys put in (features, scaling floors,
    activity, Q4 rule; status and lock date of the heating file); the whole heating file under 'heating'. Shared
    parameters (window, clip, PCA, clustering, detectors, selection) keep the AHU values; they are fitted per class."""
    P = load(path)
    if cls == "ahu":
        return P
    if cls != "heating_loop":
        raise ValueError(f"unknown class {cls!r}; known: {CLASSES}")
    H = load(heating_path)
    bad = heating_key_problems(H)
    if bad:
        raise ValueError(f"{Path(heating_path).name} may only hold heating keys; found: {', '.join(bad)}")
    Q = copy.deepcopy(P)
    Q["class"] = "heating_loop"
    Q["status"], Q["parameters_locked_at"] = H.get("status"), H.get("parameters_locked_at")
    Q["features"] = copy.deepcopy(H["features"])
    Q["activity"] = {**P.get("activity", {}), **H.get("activity", {})}
    Q["rules"]["default_representation"] = copy.deepcopy(H["rules"]["default_representation"])
    Q["scaling"]["floors"] = copy.deepcopy(H["scaling"]["floors"])
    for k in ("on_only_features", "shape_B"):            # AHU-only scaling notes
        Q["scaling"].pop(k, None)
    Q["heating"] = H
    return Q


def lock_problems(doc: dict, porcelain_status: str, tracked: bool) -> list:
    """Why the file does not count as locked (empty list = locked). porcelain_status: output of
    `git status --porcelain -- config/preregistration.yaml`; tracked: the file is in HEAD."""
    out = []
    if doc.get("status") != "locked":
        out.append(f"status is {doc.get('status')!r}, not 'locked'")
    if not doc.get("parameters_locked_at"):
        out.append("parameters_locked_at is empty")
    if porcelain_status.strip():
        out.append("the file has uncommitted changes")
    if not tracked:
        out.append("the file is not committed")
    return out


def file_sha256(path: Path = PATH) -> str:
    """sha256 of the file's bytes with CRLF read as LF (a Git checkout on Windows may change line endings, not
    content); run_ap2.py stores it in ap2_meta.json."""
    return hashlib.sha256(Path(path).read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def check_ap2_prereg(ap2_meta: dict, locked_sha256: str) -> None:
    """Stop unless the AP2 output was built with the locked pre-registration file (advisor review 11.12.2026,
    finding 2). AP2 runs on the draft for the lock decision; the lock commit changes the file, so AP2 has to run
    once more after the lock before any scoring."""
    got = ap2_meta.get("prereg_sha256")
    if got != locked_sha256:
        raise SystemExit("The AP2 output was not built with the locked config/preregistration.yaml "
                         f"(ap2_meta.json: {str(got)[:12] if got else 'no hash'}; locked file: {locked_sha256[:12]}).\n"
                         "Rerun run_ap2.py after the lock (same --run and --window), then run_scores.py.")


def check_ap2_class(ap2_meta: dict, cls: str, ahu_sha256: str, heating_sha256: str) -> None:
    """Per class: the AP2 output is of this class and was built with the locked AHU file; a heating output was also
    built with the locked heating file. The heating hash never blocks an AHU run."""
    got_cls = ap2_meta.get("class", "ahu")
    if got_cls != cls:
        raise SystemExit(f"The AP2 output is of class {got_cls!r}, not {cls!r}. Run run_ap2.py --class {cls} first.")
    check_ap2_prereg(ap2_meta, ahu_sha256)
    if cls == "heating_loop":
        got = ap2_meta.get("prereg_heating_sha256")
        if got != heating_sha256:
            raise SystemExit("The heating AP2 output was not built with the locked config/preregistration_heating.yaml "
                             f"(ap2_meta.json: {str(got)[:12] if got else 'no hash'}; locked file: {heating_sha256[:12]}).\n"
                             "Rerun run_ap2.py --class heating_loop after the heating lock, then run_scores.py.")


def _git(*args, root: Path = ROOT) -> subprocess.CompletedProcess:
    # UTF-8, not the locale (cp1252 on Windows): `git show` of a file with non-ASCII text must compare equal to the
    # file read as UTF-8, or every locked file counts as "changed since its lock commit" (integration-e2e, 11.12).
    return subprocess.run(["git", "-C", str(root), *args], capture_output=True, text=True, encoding="utf-8",
                          errors="replace", timeout=20)


def lock_commit(rel: str, root: Path = ROOT):
    """The first commit in which the file has status 'locked' (its lock commit), or None."""
    for h in _git("log", "--reverse", "--format=%H", "--", rel, root=root).stdout.split():
        try:
            if (yaml.safe_load(_git("show", f"{h}:{rel}", root=root).stdout) or {}).get("status") == "locked":
                return h
        except yaml.YAMLError:
            continue
    return None


def _file_problems(rel: str, root: Path) -> list:
    """Why one file does not count as locked: status, lock date, uncommitted changes, not committed, or changed
    since its lock commit. Works for any pre-registration file."""
    path = Path(root) / rel
    if not path.exists():
        return ["the file does not exist yet"]
    status = _git("status", "--porcelain", "--", rel, root=root).stdout
    tracked = _git("cat-file", "-e", f"HEAD:{rel}", root=root).returncode == 0
    out = lock_problems(load(path), status, tracked)
    lc = lock_commit(rel, root) if tracked else None
    if lc:
        then = _git("show", f"{lc}:{rel}", root=root).stdout.replace("\r\n", "\n")
        if then != path.read_bytes().decode("utf-8").replace("\r\n", "\n"):
            out.append(f"the file has changed since its lock commit {lc[:10]}")
    return out


def class_lock_problems(cls: str, root: Path = ROOT, ahu_rel: str = "config/preregistration.yaml",
                        heating_rel: str = "config/preregistration_heating.yaml") -> list:
    """Why a class may not be scored (empty list = it may). ahu: the AHU file is locked, committed and unchanged
    since its lock commit. heating_loop: the same for the AHU file, and for the heating file."""
    if cls not in CLASSES:
        raise ValueError(f"unknown class {cls!r}")
    out = [f"AHU file {ahu_rel}: {p}" for p in _file_problems(ahu_rel, root)]
    if cls == "heating_loop":
        out += [f"heating file {heating_rel}: {p}" for p in _file_problems(heating_rel, root)]
    return out


def scores_lock_problems(cls: str, root: Path = ROOT, review_rel: str = REL["review"]) -> list:
    """Why scoring of the class may not run: class_lock_problems plus the review file (locked, committed and
    unchanged since its lock commit). A missing review file is a problem too: it locks after the meeting of 16.12."""
    out = class_lock_problems(cls, root)
    out += [f"review file {review_rel}: {p}" for p in _file_problems(review_rel, root)]
    return out


def assert_scores_locked(cls: str, root: Path = ROOT) -> dict:
    """Stop unless the class may be scored; return {file key: commit that holds it} for the class file(s) and the
    review file."""
    problems = scores_lock_problems(cls, root)
    if problems:
        raise SystemExit(f"Scoring of class {cls}: pre-registration not locked:\n  - " + "\n  - ".join(problems)
                         + "\nLock first: set status: locked and parameters_locked_at, commit, then run again. "
                         "Scoring needs the scoring file(s) of the class and config/preregistration_review.yaml "
                         "(locked after the meeting of 16.12). No candidate list may exist before the locks.")
    keys = (["ahu"] if cls == "ahu" else ["ahu", "heating_loop"]) + ["review"]
    return _commits(keys, root)


def assert_class_locked(cls: str, root: Path = ROOT) -> dict:
    """Stop unless the class files are locked (the review file is not checked here); return {class file: commit}."""
    problems = class_lock_problems(cls, root)
    if problems:
        raise SystemExit(f"Pre-registration for class {cls} not locked:\n  - " + "\n  - ".join(problems) + "\n"
                         "Lock it first: set status: locked and parameters_locked_at, commit, then run again. "
                         "No candidate list may exist before the lock.")
    return _commits(["ahu"] if cls == "ahu" else ["ahu", "heating_loop"], root)


def _commits(keys: list, root: Path) -> dict:
    """{file key: latest commit that touched the file} plus "lock_commits": {file key: its lock commit, the first
    commit with status locked} (advisor 11.12: the two normally coincide, since a locked file must be unchanged since
    its lock; a change-and-revert would make them differ, and the lock commit is the one the thesis cites)."""
    out = {k: _git("log", "-1", "--format=%H", "--", REL[k], root=root).stdout.strip() for k in keys}
    out["lock_commits"] = {k: lock_commit(REL[k], root) for k in keys}
    return out


def assert_locked(path: Path = PATH) -> str:
    """Stop unless the pre-registration is locked and committed; return the commit that holds it."""
    rel = path.relative_to(ROOT).as_posix()
    status = _git("status", "--porcelain", "--", rel).stdout
    tracked = _git("cat-file", "-e", f"HEAD:{rel}").returncode == 0
    problems = lock_problems(load(path), status, tracked)
    if problems:
        raise SystemExit("Pre-registration not locked (" + "; ".join(problems) + ").\n"
                         "Lock it first (Methodology Plan v2, P3): set status: locked and parameters_locked_at, "
                         "commit, then run again. No candidate list may exist before the lock.")
    return _git("log", "-1", "--format=%H", "--", rel).stdout.strip()
