---
name: dump-ir
description: Dump and inspect NSi optimizer IR and Next32 assembly for a Kokkos kernel
---

**Only follow this skill when the user explicitly asks to inspect IR, or when a handoff test failure points to an optimizer or codegen issue and the user confirms they want to dump IR. Do not dump IR speculatively to "understand" a failure — run the test first and report the result.**

This skill requires a nextrunner alias to already exist for the executable (see the `run-tests` skill for how to create one). The alias name is referred to as `<ALIAS_NAME>` throughout.

## Step 1: Check kernel count before enabling telemetry-less

Before creating the config, check how many kernels will be dumped:
```shell
<ABSOLUTE_PATH_TO_BUILD_DIR>/core/unit_test/<EXECUTABLE> --gtest_list_tests | wc -l
```

Always ask the user: "This binary contains X tests. Enable telemetry-less mode? (yes/no)".
- If X ≤ 10, suggest no as default.
- If X > 10, suggest yes as default (telemetry filtering saves time on large runs).

## Step 2: Create a runtime config for IR dumping

Create `$NEXTUTILS_PATH/applications/nextrunner/applications/kokkos/next_runtime_<ALIAS_NAME>.conf`:

```yaml
optimizer-pi:
  mlc:
    acceleration-threshold: 1
  dump-ir-folder: <ABSOLUTE_PATH_TO_BUILD_DIR>/<ALIAS_NAME>_IR
  # Uncomment to project all kernels without a telemetry-collecting training run.
  # Only enable for limited-scope executables (a debug binary or a small reproducer).
  # Do NOT enable for full test suites — it will trigger projection of thousands of kernels.
  # enable-telemetry-less: true
```

Replace:
- `<ALIAS_NAME>` — must match the stanza name in `kokkos.toml`
- `<ABSOLUTE_PATH_TO_BUILD_DIR>` — absolute path to this repo's `build/` directory

## Step 3: Point the TOML alias at the config

Add `next_runtime_file` to the alias stanza in `kokkos.toml`:

```toml
[<ALIAS_NAME>]
type = "app"
name = "kokkos"
build_alias = false
skip-build = true
change_path = "<ABSOLUTE_PATH_TO_BUILD_DIR>/core/unit_test"
executable = "<EXECUTABLE>"
next_runtime_file = "next_runtime_<ALIAS_NAME>.conf"
cmd_args = [
    "--gtest_filter=<SUITE>.<TEST_NAME>"
]
```

## Step 4: Enqueue the run

Follow the `run-tests` skill (Case 3) to enqueue via SLURM. After the run completes, the IR dump directory `<ABSOLUTE_PATH_TO_BUILD_DIR>/<ALIAS_NAME>_IR/` will contain:
- `extracted_module_*.bc` — full host+device LLVM IR (bitcode)
- `device_module_*.mlir` — NSi MLIR kernel code

## Step 5: Lower MLIR → LLVM IR → Next32 assembly

Run these commands in the IR dump directory:

```shell
# Lower through NSi kernel pipeline
"$NEXT_HOME/$(uname -m)/bin/ns-mlc-opt" \
  --ns-kernel-pipeline ./device_module_*.mlir -o ./out_kernel.mlir

# Convert MLIR to LLVM IR
"$NEXT_HOME/$(uname -m)/bin/ns-translate" \
  --mlir-to-llvmir ./out_kernel.mlir -o ./out_kernel.ll

# Strip attribute that llc doesn't understand (NSi-specific workaround)
sed 's/nocreateundeforpoison//g' -i ./out_kernel.ll

# Emit Next32 assembly
"$NEXT_HOME/$(uname -m)/llvm/bin/llc" \
  --march=next32 --mcpu=next32gen2 --filetype=asm \
  -o ./out_kernel.s ./out_kernel.ll
```

## What to look for

### In `device_module_*.mlir` (pre-pipeline)

- **Parallel region scheduling**: `ns_par.for` regions should carry `schedule<grid>` to run on the device. `schedule<host>` means the kernel fell back to host execution — the optimizer decided it cannot run on the accelerator.
  ```
  ns_par.for ... schedule<grid> {   ← correct: runs on the grid
  ns_par.for ... schedule<aux> {   ← correct: runs on ECore
  ns_par.for ... schedule<host> {   ← fallback: runs on host
  ```
