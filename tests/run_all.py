"""Unified test runner supporting both unittest TestCases and standalone pytest-style `test_*` functions."""
from __future__ import annotations

import importlib.util
import inspect
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
TESTS_DIR = ROOT / "tests"
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(TESTS_DIR) not in sys.path:
    sys.path.insert(0, str(TESTS_DIR))


def _run_standalone_test_functions(only_core: bool = False) -> bool:
    ok = True
    for p in sorted(TESTS_DIR.glob("test_*.py")):
        if only_core and p.name == "test_studio_e2e.py":
            continue
        spec = importlib.util.spec_from_file_location(p.stem, p)
        if spec is None or spec.loader is None:
            continue
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        fns = [
            (name, fn)
            for name, fn in inspect.getmembers(mod, inspect.isfunction)
            if name.startswith("test_") and fn.__module__ == mod.__name__
        ]
        for name, fn in fns:
            print(f"[fn] {p.name}::{name} ... ", end="", flush=True)
            try:
                fn()
                print("ok")
            except Exception as exc:
                print(f"FAIL ({exc})")
                ok = False
    return ok


if __name__ == "__main__":
    only_core = "--core-only" in sys.argv
    if only_core:
        loader = unittest.TestLoader()
        suite = unittest.TestSuite()
        for mod_name in ("test_scene_loader", "test_lenses", "test_cuda_engine"):
            suite.addTests(loader.loadTestsFromName(mod_name))
    else:
        suite = unittest.defaultTestLoader.discover(str(TESTS_DIR), pattern="test_*.py")
    runner = unittest.TextTestRunner(verbosity=2)
    res = runner.run(suite)
    fn_ok = _run_standalone_test_functions(only_core=only_core)
    sys.exit(0 if (res.wasSuccessful() and fn_ok) else 1)
