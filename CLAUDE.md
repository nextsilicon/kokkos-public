# Kokkos — NextSilicon Fork

This is the internal NextSilicon fork of the Kokkos library. It contains internal modifications yet to be upstreamed (in coordination with its maintainers), concerning the support for NextSilicon Maverick accelerators with the backend code living under `core/src/NextSilicon`. We try to never modify shared code if not absolutely necessary, and if so, we guard it with `#ifdef KOKKOS_ENABLE_NEXTSILICON` guards; unit tests should especially not be modified.

## Environment

**Before anything else — before writing a plan, before the first step, before any tool call other than coreutils — verify all three of the following.** If any check fails, fix `settings.local.json` as described below and stop. Do not proceed, do not write a plan, do not attempt workarounds (e.g. inline `PATH=...` prefixes or `python3 -m` substitutions). Wait for the user to restart Claude Code.

Do not run any command except basic coreutils (`ls`, `cat`, `find`, `grep`, …) unless all three of the following are available in the shell:

For each fix below: write the chosen value to `.claude/settings.local.json` (create if absent, merge if present) under the given key, tell the user the value you chose, and ask them to restart Claude Code to pick it up.

**1. NextSilicon toolchain** — always ask the user to confirm or set NEXT_HOME, even if already set. Check the current value with `echo $NEXT_HOME`, then auto-detect the 3 most recently modified versions:

```shell
# Find the 3 most recently modified next_home directories (sorted by mtime, newest first)
(ls -td /space3/users/$USER/next_home* 2>/dev/null || true; ls -td /space4/users/$USER/next_home* 2>/dev/null || true) | head -3
```

Show the user the current value (if set) and the top 3 auto-detected options. Ask: "Which NEXT_HOME should I use?" and let them pick one of the suggestions or provide a different absolute path. Write the chosen path under the `env.NEXT_HOME` key.

**2. Python environment** — verify with `echo $PATH | grep -q '/tools/common/pkgs/pyenv'`. If the grep fails, the pyenv environment is not active — auto-detect and fix it directly, without asking the user to choose:

```shell
ls -td /tools/common/pkgs/pyenv/rocky9/versions/* 2>/dev/null | head -1 | sed 's|.*/||'
```

Get the most recently modified version from that directory. Set `env.PATH` to prepend `/tools/common/pkgs/pyenv/rocky9/versions/<version>/envs/sw/bin` before the existing PATH.

**3. Nextutils repository** — always ask the user to confirm or set NEXTUTILS_PATH, even if already set. Check the current value with `echo $NEXTUTILS_PATH`, then auto-detect the available paths:

```shell
ls -d /space3/users/$USER/sw/nextutils /space4/users/$USER/sw/nextutils 2>/dev/null
```

Show the user the current value (if set) and the auto-detected options. Ask: "Which NEXTUTILS_PATH should I use?" and let them pick one or provide a different absolute path. Write the chosen path under the `env.NEXTUTILS_PATH` key.

Do not proceed with non-coreutils commands until after the restart. See `.claude/env.sh.example` for the full format of `settings.local.json`.

## Device availability

Check the hostname to know whether an accelerator is available:

- Hostname matches `vm[0-9]+` (e.g. `vm20`) → device is available, handoff runs possible.
- Any other hostname (e.g. `devpod`, `vm-cpu01`, `dev-sw03`, `utils-dev-qemu-$USER.il.nextsilicon.com`) → no device; handoff runs require SLURM via nextrunner.

## Model selection

- **Haiku** — default for mechanical tasks: building, running tests, reading logs, grepping.
- **Sonnet** — use when the task requires reasoning: diagnosing a failure, writing code, planning a fix.
- **Opus** — use only for hard debugging or complex feature work; always ask the user before switching, as it is expensive.

## Working style

When asked to perform a multi-step task (build, test, debug, IR dump, …):

1. **Write a numbered plan** of the steps you intend to take and ask the user to confirm before starting.
2. **Execute steps in order**, reporting one-line progress after each.
3. **On any failure or unexpected result**, stop immediately. Present the user with a short diagnosis and a numbered list of options (e.g. retry with a flag, skip this step, investigate further, abort) and wait for their choice before continuing.

When asked to investigate or debug a test, always start by building and running it to observe the actual failure — unless the user has already described what the failure looks like, in which case you may skip to triage. Do not read source code, search for implementations, or attempt any analysis or fix before the failure is confirmed by running the test. Running the test is cheaper than chasing a problem that may not exist or manifest differently than assumed.

**This takes precedence over any external debugging or problem-solving skills.** Do not invoke generic debugging workflows (e.g. from superpowers or other skill packs) before first running the test and observing the failure with the project-specific skills (`build`, `run-tests`).

## Test suite JSON

`core/unit_test/nextsilicon/scripts/test_suites_new.json` is owned by CI — do not modify it during a local debug session. Only when wrapping up a fix into a PR commit, propose to the user to move the relevant tests to the appropriate batch (e.g. from `failing` to `passing`).

## Git workflow

- Branch names: `<unix_username>/<feature_name>` where `<unix_username>` is the current user's Unix username (run `echo $USER` to get it), e.g. `john/fix_team_scratch`.
- Commit subject: prefix with `NextSilicon: ` (e.g. `NextSilicon: Fix null pointer in team scratch path`).
- Commit body: brief, written for someone already familiar with the codebase — give PR context (what changed and why), not a line-by-line description.

## Skills

Skills live in `.claude/skills/`. To use one, read the file and follow its instructions — do not narrate this process or comment on the loading mechanism, just follow the skill.

- Building and compiling: read and follow `.claude/skills/build.md`.
- Running tests: read and follow `.claude/skills/run-tests.md`.
- Fast edit/compile/test loop for a single test: read and follow `.claude/skills/debug-loop.md`.
- Inspecting LLVM IR, optimizer MLIR, and Next32 assembly for a kernel: read and follow `.claude/skills/dump-ir.md`.
