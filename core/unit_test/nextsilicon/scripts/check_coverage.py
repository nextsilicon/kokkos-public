#!/usr/bin/env python3
"""Check coverage between NSi test binaries and test_suites.json (nightly suites only).

Reports two things:
  - Tests in binaries not listed in any nightly suite (missing from JSON).
  - Entries in nightly suites that don't exist in any binary (superfluous in JSON).
"""

from __future__ import annotations

import json
import re
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

SCRIPT_DIR = Path(__file__).parent
REPO_ROOT = SCRIPT_DIR.parents[3]
JSON_PATH = SCRIPT_DIR / "test_suites.json"

BINARIES = [
    "Kokkos_CoreUnitTest_NextSilicon1",
    "Kokkos_CoreUnitTest_NextSilicon2",
    "Kokkos_CoreUnitTest_NextSilicon_ViewSupport",
]

NIGHTLY_RE = re.compile(r"^nightly(\d+|_death)$")


def is_nightly(suite_name: str) -> bool:
    return bool(NIGHTLY_RE.match(suite_name))


def list_tests(build_dir: Path, executable: str) -> list[tuple[str, str, str]]:
    binary = build_dir / "core" / "unit_test" / executable
    if not binary.exists():
        print(f"warning: binary not found: {binary}", file=sys.stderr)
        return []
    result = subprocess.run(
        [str(binary), "--gtest_list_tests"],
        capture_output=True, text=True,
    )
    tests = []
    current_suite = None
    for line in result.stdout.splitlines():
        stripped = line.rstrip()
        if stripped.endswith("."):
            current_suite = stripped[:-1].strip()
        elif stripped.startswith("  ") and current_suite:
            test_name = stripped.split("#")[0].strip()
            tests.append((executable, current_suite, test_name))
    return tests


def nightly_entries(json_path: Path) -> tuple[set, list[tuple[str, str, str, str, str]]]:
    """Return (covered_set, annotated_list) for nightly suites only.

    annotated_list entries: (suite_name, proj_name, exe, fixture, test_name)
    """
    with open(json_path) as f:
        data = json.load(f)
    covered: set[tuple[str, str, str]] = set()
    annotated: list[tuple[str, str, str, str, str]] = []
    for suite_name, suite in data.items():
        if not is_nightly(suite_name):
            continue
        for proj_name, proj in suite.items():
            exe = proj.get("executable", "")
            fix = proj.get("fixture", "")
            for test_list in proj.get("tests", {}).values():
                for t in test_list:
                    covered.add((exe, fix, t))
                    annotated.append((suite_name, proj_name, exe, fix, t))
    return covered, annotated


def find_build_dir() -> Path:
    candidate = REPO_ROOT / "build"
    if candidate.is_dir():
        return candidate
    print("error: could not find build/ directory. Pass --build-dir <path>.", file=sys.stderr)
    sys.exit(1)


def main() -> None:
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build-dir", type=Path, default=None,
                        help="Path to the cmake build directory (default: <repo_root>/build)")
    parser.add_argument("--json", type=Path, default=JSON_PATH,
                        help=f"Path to test_suites.json (default: {JSON_PATH})")
    args = parser.parse_args()

    build_dir = args.build_dir or find_build_dir()

    all_tests: list[tuple[str, str, str]] = []
    for exe in BINARIES:
        all_tests.extend(list_tests(build_dir, exe))
    all_tests_set = set(all_tests)

    covered, annotated = nightly_entries(args.json)

    missing = [(e, f, t) for (e, f, t) in all_tests if (e, f, t) not in covered]
    superfluous = [(sn, pn, e, f, t) for (sn, pn, e, f, t) in annotated
                   if (e, f, t) not in all_tests_set]

    print(f"Tests in binaries          : {len(all_tests)}")
    print(f"Nightly JSON entries       : {len(covered)}")
    print(f"Missing from JSON          : {len(missing)}")
    print(f"Superfluous in JSON        : {len(superfluous)}")

    ok = not missing and not superfluous

    if missing:
        print("\n--- In binaries but NOT in any nightly suite ---")
        groups: dict[tuple[str, str], list[str]] = defaultdict(list)
        for exe, fix, test in missing:
            groups[(exe, fix)].append(test)
        for (exe, fix), tests in sorted(groups.items()):
            print(f"  [{exe} / {fix}]")
            for t in tests:
                print(f"    {t}")

    if superfluous:
        print("\n--- In nightly JSON but NOT found in any binary ---")
        for sn, pn, exe, fix, t in superfluous:
            print(f"  {sn}/{pn} [{exe} / {fix}]: {t}")

    if ok:
        print("\nAll good.")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
