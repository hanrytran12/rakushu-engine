"""Deterministic fast test suite runner (excludes live Ollama/Whisper smoke tests)."""
import glob
import importlib.util
import os
import sys
import time
import unittest


ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
TESTS_DIR = os.path.join(ROOT_DIR, "tests")


def _load_module_from_path(file_path: str):
    module_name = f"rakushu_test_{os.path.splitext(os.path.basename(file_path))[0].replace('-', '_')}"
    spec = importlib.util.spec_from_file_location(module_name, file_path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Unable to load test module: {file_path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def main() -> int:
    os.environ.setdefault("RAKUSHU_RUN_LIVE_TESTS", "0")
    if ROOT_DIR not in sys.path:
        sys.path.insert(0, ROOT_DIR)

    patterns = [
        os.path.join(TESTS_DIR, "test-*.py"),
        os.path.join(TESTS_DIR, "test_*.py"),
    ]
    test_files = sorted({path for pat in patterns for path in glob.glob(pat)})
    loader = unittest.TestLoader()

    total_run = 0
    total_skipped = 0
    total_failures = 0
    total_errors = 0
    started = time.perf_counter()

    for file_path in test_files:
        rel_name = os.path.relpath(file_path, ROOT_DIR)
        module = _load_module_from_path(file_path)
        suite = loader.loadTestsFromModule(module)
        runner = unittest.TextTestRunner(verbosity=1, stream=sys.stdout)
        print(f"\n=== Running {rel_name} ===")
        result = runner.run(suite)
        total_run += result.testsRun
        total_skipped += len(result.skipped)
        total_failures += len(result.failures)
        total_errors += len(result.errors)

    elapsed = time.perf_counter() - started
    passed = total_run - total_skipped - total_failures - total_errors
    print(
        f"\n[FAST TEST SUMMARY] files={len(test_files)} run={total_run} "
        f"passed={passed} skipped={total_skipped} failed={total_failures} "
        f"errors={total_errors} elapsed={elapsed:.2f}s"
    )
    return 1 if (total_failures or total_errors) else 0


if __name__ == "__main__":
    raise SystemExit(main())
