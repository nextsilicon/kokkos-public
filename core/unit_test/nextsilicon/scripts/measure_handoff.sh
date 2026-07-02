#!/bin/bash
# ============================================================
# MEASURE HANDOFF SCRIPT
# ============================================================
# For every test in the nightly01-nightly09 suites of test_suites.json,
# run it with `--no-hardware --host-only --log-systemd` appended and collect:
#
#   - Total time [s]            : wall-clock time of the command
#   - Projection time [s]       : from "Finished projection after X seconds."
#   - Mills                     : count of "] Mill " lines
#   - Slots                     : count of "Finished projection for slot" lines
#   - Sysconfig size [MiB]      : du of the printed saved_state directory
#   - Projection cache size[MiB]: du of ~/.cache/nextsilicon/projection
#
# Handed-off tests are those whose JSON command contains `--handoff`.
# Non-handed-off tests get `-` for every column except Total time.
#
# Results are appended row-by-row to handoff_measurements.md (crash-safe),
# and each test's raw stdout/stderr is kept under measure_logs/.
#
# Usage:
#   ./measure_handoff.sh                       # fresh run (truncates the table)
#   ./measure_handoff.sh --resume-from KEY     # resume; keeps existing table
#
#   KEY is either "suite:name" (e.g. nightly03:mdrange_5d) for an exact match,
#   or just "name" to match the first occurrence in file order.
# ============================================================

set -uo pipefail

# ---- Paths (derived from this script's location) -----------
SCRIPTS_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPTS_DIR/../../../.." && pwd)"
SUITES_JSON="$SCRIPTS_DIR/test_suites.json"
TEST_RESULTS_DIR="$REPO_ROOT/core/unit_test/nextsilicon/test_results"
PROJ_CACHE="$HOME/.cache/nextsilicon/projection"
RESULTS_MD="$SCRIPTS_DIR/handoff_measurements.md"
LOG_DIR="$SCRIPTS_DIR/measure_logs"

RESUME_FROM=""

# ---- Argument parsing --------------------------------------
usage() {
    sed -n '2,40p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'
    exit "${1:-0}"
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --resume-from)
            [[ $# -lt 2 ]] && { echo "ERROR: --resume-from requires an argument" >&2; exit 2; }
            RESUME_FROM="$2"; shift 2 ;;
        -h|--help)
            usage 0 ;;
        *)
            echo "ERROR: Unknown option: $1" >&2; usage 2 ;;
    esac
done

command -v jq >/dev/null 2>&1 || { echo "ERROR: jq not found in PATH" >&2; exit 1; }
[[ -f "$SUITES_JSON" ]] || { echo "ERROR: $SUITES_JSON not found" >&2; exit 1; }

mkdir -p "$LOG_DIR"

# ---- Table helpers -----------------------------------------
TABLE_HEADER="| Suite | Test | Total time [s] | Projection time [s] | Mills | Slots | Sysconfig size [MiB] | Projection cache size [MiB] |"
TABLE_DIVIDER="|-------|------|----------------|---------------------|-------|-------|----------------------|-----------------------------|"

write_header() {
    { echo "$TABLE_HEADER"; echo "$TABLE_DIVIDER"; } > "$RESULTS_MD"
}

append_row() {
    # args: suite name total proj mills slots sysconfig cache
    printf '| %s | %s | %s | %s | %s | %s | %s | %s |\n' \
        "$1" "$2" "$3" "$4" "$5" "$6" "$7" "$8" >> "$RESULTS_MD"
}

# ---- Measurement extraction --------------------------------
# Rounded projection time from the log, or "-" if absent.
extract_projection_time() {
    local log="$1" val
    val="$(grep -oE 'Finished projection after [0-9.]+ seconds' "$log" 2>/dev/null \
             | grep -oE '[0-9.]+' | tail -1)"
    if [[ -n "$val" ]]; then
        printf '%.0f' "$val"
    else
        echo "-"
    fi
}

# du in whole MiB for a directory, or "-" if it does not exist / is empty.
du_mib() {
    local dir="$1"
    if [[ -n "$dir" && -d "$dir" ]]; then
        du -sm "$dir" 2>/dev/null | cut -f1
    else
        echo "-"
    fi
}

# ---- Load the test list (nightly01-09, in file order) ------
mapfile -t ROWS < <(jq -r '
    to_entries[]
    | select(.key | test("^nightly0[1-9]$"))
    | .key as $suite
    | .value[]
    | [$suite, .[0], .[1]] | @tsv
' "$SUITES_JSON")

TOTAL=${#ROWS[@]}
[[ $TOTAL -gt 0 ]] || { echo "ERROR: no tests found in nightly01-09" >&2; exit 1; }

is_handoff() { [[ "$1" == *"--handoff"* ]]; }

# ---- Print the plan ----------------------------------------
echo "============================================================"
echo "Discovered $TOTAL tests in nightly01-nightly09:"
echo "============================================================"
idx=0
for row in "${ROWS[@]}"; do
    IFS=$'\t' read -r suite name cmd <<<"$row"
    idx=$((idx + 1))
    if is_handoff "$cmd"; then tag="[handoff]"; else tag="[       ]"; fi
    printf '  %3d) %s %s:%s\n' "$idx" "$tag" "$suite" "$name"
done
echo "============================================================"
if [[ -n "$RESUME_FROM" ]]; then
    echo "Resuming from: $RESUME_FROM (existing table kept, appending)"
else
    echo "Fresh run: writing new table to $RESULTS_MD"
fi
echo "Results table : $RESULTS_MD"
echo "Per-test logs : $LOG_DIR"
echo "============================================================"
echo

# ---- Prepare results file ----------------------------------
if [[ -z "$RESUME_FROM" ]]; then
    write_header
elif [[ ! -f "$RESULTS_MD" ]]; then
    write_header
fi

# ---- Work from the repo root so relative test commands resolve
cd "$REPO_ROOT" || { echo "ERROR: cannot cd to $REPO_ROOT" >&2; exit 1; }

# ---- Main loop ---------------------------------------------
started=1
[[ -n "$RESUME_FROM" ]] && started=0

idx=0
for row in "${ROWS[@]}"; do
    IFS=$'\t' read -r suite name cmd <<<"$row"
    idx=$((idx + 1))
    key="$suite:$name"

    # Resume gating
    if [[ $started -eq 0 ]]; then
        if [[ "$RESUME_FROM" == *:* ]]; then
            [[ "$key" == "$RESUME_FROM" ]] && started=1
        else
            [[ "$name" == "$RESUME_FROM" ]] && started=1
        fi
        [[ $started -eq 0 ]] && { echo "[$idx/$TOTAL] SKIP (resume)  $key"; continue; }
    fi

    log="$LOG_DIR/${suite}__${name}.log"
    handoff="no"
    is_handoff "$cmd" && handoff="yes"

    echo "------------------------------------------------------------"
    echo "[$idx/$TOTAL] RUN ($handoff handoff)  $key"
    echo "  cmd: $cmd --no-hardware --host-only --log-systemd"

    # Clear saved state + projection cache before every test for clean
    # per-test sizes.
    rm -rf "$TEST_RESULTS_DIR"/*/saved_state 2>/dev/null || true
    rm -rf "$PROJ_CACHE" 2>/dev/null || true

    # Run the command, capturing combined output. Disable globbing so gtest
    # filter wildcards (e.g. bit_manip_*) pass through literally.
    start=$SECONDS
    set -f
    eval "$cmd --no-hardware --host-only --log-systemd" > "$log" 2>&1
    rc=$?
    set +f
    total=$((SECONDS - start))

    if [[ $rc -ne 0 ]]; then
        echo "  WARNING: command exited with code $rc (see $log)"
    fi

    # Extract measurements
    if [[ "$handoff" == "yes" ]]; then
        proj="$(extract_projection_time "$log")"
        mills="$(grep -c '] Mill ' "$log" 2>/dev/null || true)"; mills="${mills:-0}"
        slots="$(grep -c 'Finished projection for slot' "$log" 2>/dev/null || true)"; slots="${slots:-0}"

        ss_path="$(sed -n 's/.*Application state saved successfully to \(.*\)/\1/p' "$log" \
                     | tail -1 | tr -d '\r' | sed 's/[[:space:]]*$//')"
        sysconfig="$(du_mib "$ss_path")"
        cache="$(du_mib "$PROJ_CACHE")"
    else
        proj="-"; mills="-"; slots="-"; sysconfig="-"; cache="-"
    fi

    append_row "$suite" "$name" "$total" "$proj" "$mills" "$slots" "$sysconfig" "$cache"
    echo "  total=${total}s proj=${proj} mills=${mills} slots=${slots} sysconfig=${sysconfig} cache=${cache}"
done

echo "============================================================"
echo "Done. Results written to: $RESULTS_MD"
echo "============================================================"
