---
name: build
description: Build the NextSilicon Kokkos fork using build.sh or cmake directly
---

Use the custom `build.sh` script at the repository root. Always pass `--uvm` unless the user explicitly says otherwise.

## Common invocations

**Full clean build (all tests):**
```shell
./build.sh --clean --uvm --tests
```

**Clean build of specific target(s):**
```shell
./build.sh --clean --uvm --tests --target Kokkos_CoreUnitTest_NextSilicon3
# Pass --target multiple times for multiple targets.
```

**Re-run CMake configuration only (after editing CMakeLists.txt):**
```shell
./build.sh --clean --uvm --tests --configure-only
# Add --target if you only need a subset configured.
```

**Incremental recompile (configuration already up-to-date):**
```shell
cmake --build build --target Kokkos_CoreUnitTest_NextSilicon3
```

## Guidelines

- Prefer incremental builds (`cmake --build`) over full cleans whenever the CMake configuration has not changed.
- A full clean is necessary when CMake files change or build state is suspect.
- Build artifacts land in `./build/`.
- **Do not read the build log output.** If the build exits with an error, report the failure and ask the user before reading any log — build logs are very large and consume significant context. Only parse the log if the user confirms.
