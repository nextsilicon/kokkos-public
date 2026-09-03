---
name: debug-loop
description: Create a minimal single-test binary for a fast edit/compile/test iteration cycle
---

**Only use this skill when multiple edit/compile/test iterations are expected. Do not add a debug target for a one-off run — use the existing binary and the `run-tests` skill instead.**

When you need to recompile and run the same test repeatedly, isolate it into a dedicated binary to avoid rebuilding unrelated code.

## Steps

**1. Identify the source file(s) for your test**

Each Kokkos unit test file is named `Test<FeatureGroupName>.hpp` and is generated into `${CMAKE_CURRENT_BINARY_DIR}/`. Find the file corresponding to your test.

**2. Add a debug target to `core/unit_test/CMakeLists.txt`**

Append after the existing `kokkos_add_executable_and_test(CoreUnitTest_NextSilicon...)` lines:

```cmake
set(NextSilicon_DEBUG_SOURCES
    UnitTestMainInit.cpp
    ${CMAKE_CURRENT_BINARY_DIR}/Test<FeatureGroupName>.hpp
)
kokkos_add_executable_and_test(CoreUnitTest_NextSilicon_Debug
    SOURCES ${NextSilicon_DEBUG_SOURCES})
```

Replace `<FeatureGroupName>` with the actual test feature name (e.g. `ParallelScanRangePolicy`).

**3. Re-run configuration**

```shell
./build.sh --clean --uvm --tests --configure-only --target Kokkos_CoreUnitTest_NextSilicon_Debug
```

**4. Build incrementally**

```shell
cmake --build build --target Kokkos_CoreUnitTest_NextSilicon_Debug
```

Repeat step 4 for every subsequent edit — skip re-configuration unless `CMakeLists.txt` changes again.

**5. Run**

Use `nextqa_runner.sh` or `nextrunner.py` as described in the `run-tests` skill, substituting `Kokkos_CoreUnitTest_NextSilicon_Debug` as the executable name.

## Cleanup

Remove the `set(...)` / `kokkos_add_executable_and_test(...)` block from `CMakeLists.txt` when the debug session is over, and re-run configuration to drop the target.
