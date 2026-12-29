#!/usr/bin/env python
"""Health check for the workspace environment — ``make env-check`` (or ``tools/env.sh check``).

Run under the interpreter being checked; imports nothing third-party at module level so it also
diagnoses a broken env. Checks:

* the interpreter is ``./.venv`` and its Python matches the version recorded in
  ``requirements.lock``;
* numpy / numba / llvmlite / matplotlib import and match ``requirements.lock`` — drift is a
  warning because it can change statistics and timings (record it before publishing numbers);
* ``kadane_core`` is importable, installed editable, and resolves to this checkout;
* numba compiles and runs a jitted function;
* pytest / ruff / mypy / ipykernel are present for ``make test|lint|typecheck`` and the notebook.

Exit status 1 if any check fails; ``--strict`` also fails on warnings (use on the timing machine).
"""

from __future__ import annotations

import importlib
import importlib.metadata as md
import json
import platform
import re
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
STRICT = "--strict" in sys.argv[1:]
PINNED = ("numpy", "numba", "llvmlite", "matplotlib")  # results/timing-relevant, from requirements.lock
TOOLING = ("pytest", "ruff", "mypy", "ipykernel")

rows: list[tuple[str, str, str]] = []


def report(level: str, item: str, detail: str = "") -> None:
    rows.append((level, item, detail))


def lock_python() -> str | None:
    """Python version recorded in the requirements.lock header (``Python 3.14.2``)."""
    lock = ROOT / "requirements.lock"
    if not lock.exists():
        return None
    m = re.search(r"Python\s+(\d+\.\d+(?:\.\d+)?)", lock.read_text())
    return m.group(1) if m else None


def lock_pins() -> dict[str, str]:
    lock = ROOT / "requirements.lock"
    if not lock.exists():
        return {}
    pins: dict[str, str] = {}
    for line in lock.read_text().splitlines():
        m = re.match(r"^([A-Za-z0-9_.\-]+)==(\S+)", line)
        if m:
            pins[m.group(1).lower().replace("_", "-")] = m.group(2)
    return pins


def installed(dist: str) -> str | None:
    try:
        return md.version(dist)
    except md.PackageNotFoundError:
        return None


def check_interpreter() -> None:
    prefix = Path(sys.prefix).resolve()
    venv = ROOT / ".venv"
    if venv.exists() and venv.resolve() == prefix:
        report("OK", "venv", f"./.venv  (base interpreter {sys.base_prefix})")
    elif venv.exists():
        report("WARN", "venv", f"running under {prefix}, not ./.venv")
    else:
        report("WARN", "venv", f"./.venv missing — run 'make env' (running under {prefix})")
    want = lock_python()
    have = platform.python_version()
    if want is None:
        report("OK", "python", f"{have} (no Python version recorded in requirements.lock)")
    elif have.split(".")[:2] == want.split(".")[:2]:
        report("OK", "python", f"{have}" + ("" if have == want else f" (requirements.lock: {want})"))
    else:
        report("WARN", "python", f"{have} but requirements.lock was produced with {want}")


def check_pinned() -> None:
    pins = lock_pins()
    if not pins:
        report("WARN", "requirements.lock", "missing or empty — no drift check possible")
    for name in PINNED:
        have = installed(name)
        if have is None:
            report("FAIL", name, "not installed")
            continue
        want = pins.get(name)
        if want is None:
            report("OK", name, f"{have} (not in requirements.lock)")
        elif have == want:
            report("OK", name, have)
        else:
            report("WARN", name, f"{have} — requirements.lock pins {want} (results/timing may differ)")


def check_kadane_core() -> None:
    try:
        mod = importlib.import_module("kadane_core")
    except Exception as exc:  # any import failure is the finding
        report("FAIL", "kadane_core", f"not importable ({exc.__class__.__name__}: {exc}) — run 'make env'")
        return
    where = Path(mod.__file__).resolve().parent
    if where.parent != ROOT:
        report("FAIL", "kadane_core", f"resolves to {where}, not this checkout ({ROOT}) — run 'make env'")
        return
    editable = False
    try:
        raw = md.distribution("kadane-core").read_text("direct_url.json")
        editable = bool(raw) and json.loads(raw).get("dir_info", {}).get("editable", False)
    except md.PackageNotFoundError:
        report("WARN", "kadane_core", f"{where} importable but not installed as a distribution — run 'make env'")
        return
    if editable:
        report("OK", "kadane_core", f"editable -> {where}")
    else:
        report("WARN", "kadane_core", f"{where} is installed non-editable — 'make env' reinstalls editable")


def check_numba_jit() -> None:
    try:
        import numpy as np
        from numba import njit
    except Exception as exc:
        report("FAIL", "numba jit", f"import failed: {exc}")
        return

    @njit(cache=False)
    def _total(a):
        t = 0.0
        for x in a:
            t += x
        return t

    t0 = time.perf_counter()
    try:
        out = _total(np.ones(8, dtype=np.float32))
    except Exception as exc:
        report("FAIL", "numba jit", f"compile/run failed: {exc}")
        return
    dt = time.perf_counter() - t0
    if out == 8.0:
        report("OK", "numba jit", f"compiled and ran a float32 reduction in {dt:.2f}s")
    else:
        report("FAIL", "numba jit", f"wrong result {out!r}")


def check_tooling() -> None:
    for name in TOOLING:
        have = installed(name)
        if have is None:
            uses = {"pytest": "make test", "ruff": "make lint", "mypy": "make typecheck",
                    "ipykernel": "the demonstration notebook"}[name]
            report("WARN", name, f"not installed — needed for {uses}")
        else:
            report("OK", name, have)


def main() -> int:
    print(f"kadane workspace env doctor — {platform.platform()} {platform.machine()}")
    check_interpreter()
    check_pinned()
    check_kadane_core()
    check_numba_jit()
    check_tooling()
    width = max(len(item) for _, item, _ in rows)
    for level, item, detail in rows:
        print(f"  {level:<4} {item:<{width}}  {detail}")
    fails = sum(level == "FAIL" for level, _, _ in rows)
    warns = sum(level == "WARN" for level, _, _ in rows)
    verdict = "FAIL" if fails or (STRICT and warns) else "OK"
    print(f"{verdict}: {fails} failed, {warns} warnings" + (" (strict)" if STRICT else ""))
    return 1 if verdict == "FAIL" else 0


if __name__ == "__main__":
    sys.exit(main())
