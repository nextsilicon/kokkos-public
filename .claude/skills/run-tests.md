---
name: run-tests
description: Run Kokkos NextSilicon unit tests, with or without an attached device
---

## Finding test metadata

Tests are registered in `core/unit_test/nextsilicon/scripts/test_suites.json`. Use this file only to determine which executable a test belongs to and whether it requires a handoff run. Look up a test by name with:

```shell
jq -r --arg t "<TEST_NAME>" '
  to_entries[] | .value | to_entries[] | .value as $g |
  $g.tests | to_entries[] |
  select(.value | if type == "object" then has($t) else index($t) != null end) |
  {executable: $g.executable, fixture: ($g.fixture // "nextsilicon"), handoff: ($g.handoff // false), batch: .key}
' core/unit_test/nextsilicon/scripts/test_suites.json
```

This returns the executable, fixture, whether a handoff run is required, and the batch label.

Batch labels (`passing`, `may-fail`, `failing`, etc.) describe CI scheduling intent, not current pass/fail state — ignore them, **except for `hanging`**: a test in the `hanging` batch will block indefinitely on a host-only run. Warn the user before attempting to run it without a device.

Always run tests via `nextqa_runner.sh`, never the raw gtest binary directly.

After the run completes, report the result to the user and stop. Do not proceed to triage, IR dumping, code reading, or fixes unless the user asks.

**If `handoff: true` and no device is available (hostname does not match `vm[0-9]+`), proceed directly to Case 3 (SLURM via nextrunner) without stopping to report. Never run a handoff test with Case 2 (host-only) — it will silently skip the device execution and produce a false result. Never tell the user "no device available" and stop — always use SLURM.**

---

## Case 1: Device available (hostname matches `vm[0-9]+`)

```shell
./core/unit_test/nextsilicon/scripts/nextqa_runner.sh \
  --type test \
  --name <EXECUTABLE>:<SUITE>.<TEST_NAME> \
  --handoff
```

To run multiple tests, repeat `--name` for each:
```shell
./core/unit_test/nextsilicon/scripts/nextqa_runner.sh \
  --type test \
  --name <EXECUTABLE>:<SUITE>.<TEST1> \
  --name <EXECUTABLE>:<SUITE>.<TEST2> \
  --handoff
```

Example:
```shell
./core/unit_test/nextsilicon/scripts/nextqa_runner.sh \
  --log-systemd \
  --type test \
  --name Kokkos_CoreUnitTest_NextSilicon1:nextsilicon.parallel_scan_range_policy \
  --handoff
```

This runs the binary in training (host) mode first, then handoff (device) mode, and prints results to stdout.

Passing `--log-systemd` gives more information immediately in case the test fails.

**Results are written to `core/unit_test/nextsilicon/test_results/<EXECUTABLE>/test.log` in the repo.** Do not look in the nextrunner results directory for Cases 1 and 2.

---

## Case 2: No device — host-only test

```shell
./core/unit_test/nextsilicon/scripts/nextqa_runner.sh \
  --type test \
  --name <EXECUTABLE>:<SUITE>.<TEST_NAME> \
  --host-only
```

Omit `--handoff` for tests that do not require a device run.

If running on a system without a device, you must also add `--host-only`.

**Results are written to `core/unit_test/nextsilicon/test_results/<EXECUTABLE>/test.log` in the repo.** Do not look in the nextrunner results directory for Cases 1 and 2.

---

## Case 3: No device — handoff required (SLURM via nextrunner)

### Prerequisites

`$NEXTUTILS_PATH` is set in the environment (configured in CLAUDE.md's environment check). It points to the local nextutils repository.

### Steps

**1. Add an alias to `kokkos.toml`**

Open `$NEXTUTILS_PATH/applications/nextrunner/applications/kokkos/kokkos.toml` and append **one stanza** (check whether you already added one for this test in a prior session). For multiple tests, combine them in a single `--gtest_filter` using `:` — do **not** create one alias per test:

```toml
# Temporary alias added by Kokkos Claude skill
[<ALIAS_NAME>]
type = "app"
name = "kokkos"
build_alias = false
skip-build = true
change_path = "<ABSOLUTE_PATH_TO_BUILD_DIR>/core/unit_test"
executable = "<EXECUTABLE>"
cmd_args = [
    "--gtest_filter=<SUITE>.<TEST1>:<SUITE>.<TEST2>"
]
```

Replace:
- `<ALIAS_NAME>` — a short, unique snake_case identifier for this run (e.g. `debug_my_test`)
- `<ABSOLUTE_PATH_TO_BUILD_DIR>` — absolute path to this repo's `build/` directory (e.g. `/space3/users/john/sw/kokkos/build`)
- `<EXECUTABLE>` — the binary name (e.g. `Kokkos_CoreUnitTest_NextSilicon1`)
- `<SUITE>.<TEST_NAME>` — the full gtest filter (e.g. `nextsilicon.parallel_scan_range_policy`); for multiple tests, separate with `:` (e.g. `nextsilicon.test_a:nextsilicon.test_b`)

**2. Enqueue the run**

```shell
$NEXTUTILS_PATH/applications/nextrunner/nextrunner.py \
  -a kokkos -A <ALIAS_NAME> --slurm
```

On success this prints a line like:
```
2026-09-02 15:32:05,729 - cloud-runner - INFO - Job logs output path: /home/<USER>/.nextrunner_cloud/nr-cloud-123456.out
```

**3. Wait for the job to finish**

Wait patiently with a loop — do not use a fixed sleep or read any log prematurely:
```shell
until ! squeue -j <JOB_ID> 2>/dev/null | grep -q <JOB_ID>; do sleep 10; done
```

**4. Read results**

The results directory structure for a completed run:
```
results/<ALIAS_NAME>/
  logs/
    app.log                  ← main log: gtest output wrapped in kokkos - INFO lines
    nextoptd_optimizer.log   ← optimizer decisions (useful for schedule<host> fallbacks)
    nextoptd_errors.log      ← optimizer errors
    nextruntimed_ecore.log   ← ECore runtime log
    nextruntimed_errors.log  ← runtime errors
    nextloader.log           ← loader log
    nextloader_errors.log    ← loader errors
  artifacts/
    verifiers/
      nextrunner_report.json ← top-level pass/fail summary: {"result": true/false, ...}
      did_handoff_correctly.json
      did_system_run_correctly.json
    junit-*.xml              ← JUnit XML test report
  IR/                        ← present only when dump-ir is enabled
    extracted_module_*.bc    ← full LLVM bitcode
    device_module_*.mlir     ← NSi MLIR kernel code
```

**Never `cat` or `tail` the full log** — it is very large. Start with the top-level summary:
```shell
cat $NEXTUTILS_PATH/applications/nextrunner/results/<ALIAS_NAME>/artifacts/verifiers/nextrunner_report.json
```

Then extract gtest output from `app.log` (gtest lines are wrapped in `kokkos - INFO`):
```shell
grep 'kokkos - INFO - \[' \
  $NEXTUTILS_PATH/applications/nextrunner/results/<ALIAS_NAME>/logs/app.log
```

This captures all GoogleTest output: `[==========]`, `[----------]`, `[ RUN      ]`, `[       OK ]`, `[  FAILED  ]`, `[  PASSED  ]`, `[  SKIPPED ]`.

If the grep returns nothing (log not yet written or test crashed before gtest output), check for errors:
```shell
grep -i 'error\|fatal\|traceback' \
  $NEXTUTILS_PATH/applications/nextrunner/results/<ALIAS_NAME>/logs/nextoptd_errors.log \
  $NEXTUTILS_PATH/applications/nextrunner/results/<ALIAS_NAME>/logs/nextruntimed_errors.log \
  2>/dev/null | tail -30
```

As a last resort, check the cloud runner log:
```shell
grep -E 'ERROR|FATAL|Traceback' \
  /home/$USER/.nextrunner_cloud/nr-cloud-<JOB_ID>.out | tail -30
```

Report the grep output to the user and stop. Do not read further into the logs unless the user asks.
