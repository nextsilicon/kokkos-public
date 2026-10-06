#!/usr/bin/env bash

# Strict mode: exit on error, unset var usage, and pipeline failure
set -euo pipefail
IFS=$'\n\t'

SCRIPTS_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
KOKKOS_ROOT="$(cd "$SCRIPTS_DIR/../../../../" && pwd)"
NEXTQA_RUNNER="$SCRIPTS_DIR/nextqa_runner.sh"
TEST_SUITES_CONFIG="$SCRIPTS_DIR/test_suites_new.json"
REQUIREMENTS_FILE="$(cd "$SCRIPTS_DIR/.." && pwd)/requirements.txt"
VENV_DIR="$KOKKOS_ROOT/kokkos-venv"

# Maps the currently-loaded group's test names to "may_fail"/"failing"/
# "hanging" (populated by load_group(); absent from the map == "passing").
declare -A group_test_class=()

# Collects one entry per FOM mismatch across the whole run, so they can be
# surfaced again in the final suite summary instead of only scrolling by
# inline (where they're easy to miss among per-test log lines).
declare -a fom_warnings=()

# Sum of every group's measured FOM slot count across the whole run (see
# _report_group_fom), reported once on the JUnit <testsuite> element. Stays
# empty if no group reported a FOM (e.g. no passing tests ran).
suite_number_of_slots=""

# Source logging utilities
# shellcheck disable=SC1091
source "$SCRIPTS_DIR/log_utils.sh"
# shellcheck disable=SC2034
LOG_COMPONENT="TEST-SUITE"

# ============================================================
# TOP-LEVEL TEST SUITE RUNNER
# ============================================================
# Orchestrates predefined test suites from test_suites.json via nextqa_runner.sh.
# Entry point for CI and bulk/manual test runs.

# Print script usage
print_usage() {
    cat <<'EOF'
Usage: ./test.sh --suite <suite_name>

Runs predefined test suites via nextqa_runner.sh.

OPTIONS:
    -l, --list-all              List all test suites and groups
    -s, --suite <suite_name>    Run a specific test suite (nightly, pre_merge, smoke...)
    -g, --group <group_name>    Only run a specific test group(s) within a test suite
    -q, --quiet                 Supress nextrunner output if no errors occur
    -o, --output-dir <path>     Base output directory; each test writes to <path>/<suite>/<group>/<test>
    --telemless                 Run in telemless mode (optimize the executable without a training run)
    --serialize                 Serialize test execution in parallel groups
    --never-repeat-serially     Force repeat_serially=false for every parallel group,
                                 regardless of its own JSON setting -- a failed batch's
                                 result is read directly from its GoogleTest output
                                 instead of being re-run serially to identify the
                                 failing test(s)
    --no-handoff                Skip running groups with handed off test execution
    --no-device                 Groups with handed off execution will do the test run only
    --no-systemd                User will provide the nextsystemd instance
    --save-state                Save system configuration state from the test run
    --load-state                Load state from previous execution with --save-state
    --only-passing              Only run each group's "passing" tests
    --only-may-fail             Only run each group's "may_fail" tests
    --only-failing              Only run each group's "failing" (xfail) tests
    --only-hanging              Only run each group's "hanging" tests
    --skip-known-failures       Report may_fail/failing/hanging test failures as
                                 <skipped> in the JUnit XML instead of <failure>.
                                 Without this flag, they're reported as <failure>
                                 (their failure is still tolerated in the suite's
                                 own pass/fail verdict either way).
    -h, --help                  Show this help and exit

EXAMPLES:
    ./test.sh --suite nightly01
    ./test.sh --suite pre_merge --no-device
    ./test.sh --suite smoke --no-handoff
    ./test.sh --suite nightly01 --only-may-fail --only-failing

EXIT CODES:
    0   Success (all tests in suite passed)
    1   Failure (any test in suite failed)
    2   CLI usage error
    3   Suite not found
    4   Configuration file not found
    5   nextqa_runner.sh not found
EOF
}

# Parses CLI arguments into global cfg_* variables.
parse_args() {
    local short_opts="ls:g:qo:h"
    local long_opts="list-all,suite:,group:,quiet,output-dir:,telemless,serialize,never-repeat-serially,no-handoff,no-device,no-systemd,save-state,load-state,only-passing,only-may-fail,only-failing,only-hanging,skip-known-failures,help"
    local parsed

    if ! parsed=$(getopt --options "$short_opts" --longoptions "$long_opts" --name "$(basename "$0")" -- "$@"); then
        print_usage
        exit 2
    fi
    eval set -- "$parsed"

    cfg_list_all=false
    cfg_suite=""
    cfg_group=""
    cfg_quiet=false
    cfg_output_dir=""
    cfg_telemless=false
    cfg_serialize=false
    cfg_never_repeat_serially=false
    cfg_no_handoff=false
    cfg_no_device=false
    cfg_no_systemd=false
    cfg_save_state=false
    cfg_load_state=false
    cfg_only_passing=false
    cfg_only_may_fail=false
    cfg_only_failing=false
    cfg_only_hanging=false
    cfg_skip_known_failures=false

    while true; do
        case "$1" in
            -l|--list-all)
                cfg_list_all=true
                shift
                ;;
            -s|--suite)
                cfg_suite="$2"
                shift 2
                ;;
            -g|--group)
                if [[ -z "$cfg_group" ]]; then
                    cfg_group="$2"
                else
                    cfg_group="$cfg_group
$2"
                fi
                shift 2
                ;;
            -q|--quiet)
                cfg_quiet=true
                shift
                ;;
            -o|--output-dir)
                cfg_output_dir="$2"
                shift 2
                ;;
            --telemless)
                cfg_telemless=true
                shift
                ;;
            --serialize)
                cfg_serialize=true
                shift
                ;;
            --never-repeat-serially)
                cfg_never_repeat_serially=true
                shift
                ;;
            --no-handoff)
                cfg_no_handoff=true
                shift
                ;;
            --no-device)
                cfg_no_device=true
                shift
                ;;
            --no-systemd)
                cfg_no_systemd=true
                shift
                ;;
            --save-state)
                cfg_save_state=true
                shift
                ;;
            --load-state)
                cfg_load_state=true
                shift
                ;;
            --only-passing)
                cfg_only_passing=true
                shift
                ;;
            --only-may-fail)
                cfg_only_may_fail=true
                shift
                ;;
            --only-failing)
                cfg_only_failing=true
                shift
                ;;
            --only-hanging)
                cfg_only_hanging=true
                shift
                ;;
            --skip-known-failures)
                cfg_skip_known_failures=true
                shift
                ;;
            -h|--help)
                print_usage
                exit 0
                ;;
            --)
                shift
                break
                ;;
            *)
                log_error "Unknown option: $1"
                print_usage
                exit 2
                ;;
        esac
    done

    if [[ $# -gt 0 ]]; then
        log_error "Unexpected argument(s): $*"
        print_usage
        exit 2
    fi

    if [[ "$cfg_list_all" != true && -z "$cfg_suite" ]]; then
        log_error "--suite is required"
        print_usage
        exit 2
    fi
}

# Setup Python virtual environment
setup_python_venv() {
    log_info "Setting up Python virtual environment..."

    # Check if python3 is available
    if ! command -v python3 >/dev/null 2>&1; then
        log_error "python3 not found. Please install Python 3."
        exit 1
    fi

    # Create virtual environment if it doesn't exist
    if [[ ! -d "$VENV_DIR" ]]; then
        log_info "Creating virtual environment at $VENV_DIR"
        python3 -m venv "$VENV_DIR"
    fi

    # Activate virtual environment
    log_info "Activating virtual environment"
    # shellcheck disable=SC1091
    source "$VENV_DIR/bin/activate"

    # Configure pip to use the artifactory index if available
    if python3 -m pip config list 2>/dev/null | grep -q "global.extra-index-url"; then
        log_info "Using existing pip configuration"
    else
        log_info "Configuring pip to use NextSilicon artifactory"
        python3 -m pip config --user set global.extra-index-url https://artifactory.k8s.nextsilicon.com/artifactory/api/pypi/virtual-pypi/simple || true
    fi

    # Install requirements if requirements.txt exists
    if [[ -f "$REQUIREMENTS_FILE" ]]; then
        log_info "Installing requirements from $REQUIREMENTS_FILE"
        python3 -m pip --quiet install -r "$REQUIREMENTS_FILE" --index-url https://artifactory.k8s.nextsilicon.com/artifactory/api/pypi/virtual-pypi/simple
    else
        log_warn "requirements.txt not found at $REQUIREMENTS_FILE, skipping package installation"
    fi

    # Export the venv python path for use in child scripts
    export VENV_PYTHON="$VENV_DIR/bin/python3"
    log_success "Python virtual environment ready"
}

# Validate dependencies
validate_dependencies() {
    if [[ ! -f "$TEST_SUITES_CONFIG" ]]; then
        log_error "Test suites configuration file not found: $TEST_SUITES_CONFIG"
        exit 4
    fi

    if [[ ! -x "$NEXTQA_RUNNER" ]]; then
        log_error "nextqa_runner.sh not found or not executable: $NEXTQA_RUNNER"
        exit 5
    fi
}

# Loads a single group's definition from TEST_SUITES_CONFIG into global group_* variables.
# Usage: load_group <suite_name> <group_name>
load_group() {
    local suite="$1"
    local group="$2"

    local group_json
    group_json=$(jq -e --arg s "$suite" --arg g "$group" '.[$s][$g]' "$TEST_SUITES_CONFIG" 2>/dev/null) || {
        log_error "Group '$group' not found in suite '$suite'"
        exit 3
    }

    group_executable=$(jq -r '.executable // empty' <<< "$group_json")
    group_fixture=$(jq -r '.fixture // empty' <<< "$group_json")

    # "tests" is {"passing": [...], "may_fail": [...], "failing": [...],
    # "hanging": [...]}. passing tests must pass; may_fail tests are allowed
    # to fail intermittently; failing (xfail) tests are expected to always
    # fail; hanging tests are known to sometimes never return, so they're
    # always run serially under a timeout (see group_timeout_e2e below) and a
    # timeout there is tolerated rather than treated as a real failure --
    # any other failure on a hanging test is tolerated too, same as
    # may_fail. All four still get run, only how their outcome counts
    # differs. Every bucket is optional (missing == empty), but at least one
    # test somewhere is required.
    group_tests_passing=$(jq -r '.tests.passing[]? // empty' <<< "$group_json")
    group_tests_may_fail=$(jq -r '.tests.may_fail[]? // empty' <<< "$group_json")
    group_tests_failing=$(jq -r '.tests.failing[]? // empty' <<< "$group_json")
    group_tests_hanging=$(jq -r '.tests.hanging[]? // empty' <<< "$group_json")
    group_tests=$(jq -r '[(.tests.passing // []), (.tests.may_fail // []), (.tests.failing // []), (.tests.hanging // [])] | add | .[]?' <<< "$group_json")
    group_test_count_passing=$(jq -r '.tests.passing // [] | length' <<< "$group_json")
    group_test_count_may_fail=$(jq -r '.tests.may_fail // [] | length' <<< "$group_json")

    if [[ -z "$group_executable" || -z "$group_fixture" ]]; then
        log_error "Group '$group' in suite '$suite' is missing a required field (executable, fixture)"
        exit 4
    fi

    # NOTE: jq's `//` treats a literal `false` as missing too, so an explicit
    # "parallel": false would be silently overridden by the `true` default.
    # Use has()-based conditionals instead to preserve explicit false values.
    group_handoff=$(jq -r 'if has("handoff") then .handoff else false end' <<< "$group_json")
    group_parallel=$(jq -r 'if has("parallel") then .parallel else true end' <<< "$group_json")
    group_telemless=$(jq -r 'if has("telemless") then .telemless else false end' <<< "$group_json")
    # When a parallel batch fails, the default is to re-run that subset
    # serially to identify which test(s) failed. "repeat_serially": false
    # skips that re-run and instead determines each test's pass/fail
    # directly from the failed batch's own GoogleTest output (see
    # _run_group_parallel_batch_from_log).
    group_repeat_serially=$(jq -r 'if has("repeat_serially") then .repeat_serially else true end' <<< "$group_json")

    # Per-test timeout budgets (seconds), read from the group's "timeout"
    # object -- {"e2e": N, "overhead": N, "handoff": N}, any field optional.
    # "e2e" bounds the whole nextqa_runner.sh call per test; "overhead" is a
    # fixed allowance added once per call (systemd startup/shutdown etc.);
    # "handoff" bounds just the handoff execution phase per test. For a call
    # covering N tests (a parallel batch, or a single serial test with
    # N=1), the actual budgets passed to nextqa_runner.sh are
    # N*e2e+overhead and N*handoff -- see _group_call_timeouts. 0 is a valid
    # explicit value to jq's `//` (unlike `false`), so plain defaults here
    # are safe.
    group_timeout_e2e=$(jq -r '.timeout.e2e // 900' <<< "$group_json")
    group_timeout_overhead=$(jq -r '.timeout.overhead // 60' <<< "$group_json")
    group_timeout_handoff=$(jq -r '.timeout.handoff // 240' <<< "$group_json")

    # Maps a test name to its class ("may_fail"/"failing"/"hanging"); absent
    # == "passing".
    group_test_class=()
    local test_name
    while IFS= read -r test_name; do
        [[ -z "$test_name" ]] && continue
        group_test_class["$test_name"]="may_fail"
    done <<< "$group_tests_may_fail"
    while IFS= read -r test_name; do
        [[ -z "$test_name" ]] && continue
        group_test_class["$test_name"]="failing"
    done <<< "$group_tests_failing"
    while IFS= read -r test_name; do
        [[ -z "$test_name" ]] && continue
        group_test_class["$test_name"]="hanging"
    done <<< "$group_tests_hanging"

    # Clear FOM variables left over from a previously loaded group
    unset "${!group_fom_@}"

    local fom_key
    while IFS= read -r fom_key; do
        [[ -z "$fom_key" ]] && continue
        printf -v "group_fom_${fom_key}" '%s' "$(jq -r --arg k "$fom_key" '.fom[$k]' <<< "$group_json")"
    done < <(jq -r '.fom // {} | keys[]' <<< "$group_json")
}

# Computes the e2e/handoff timeout budgets for one nextqa_runner.sh call
# covering <test_count> tests (1 for a serial test, N for a parallel batch).
# Usage: _group_call_timeouts <test_count> ; echoes "<e2e_seconds> <handoff_seconds>"
_group_call_timeouts() {
    local test_count="$1"
    echo "$((test_count * group_timeout_e2e + group_timeout_overhead)) $((test_count * group_timeout_handoff))"
}

# Usage: _test_class <test_name> ; echoes "passing", "may_fail", "failing", or "hanging"
_test_class() {
    echo "${group_test_class[$1]:-passing}"
}

# A parallel batch shares one nextqa_runner.sh invocation, so there's no real
# per-test timing -- only the batch's total duration. This splits that total
# evenly across the batch's test count (rounded to the nearest second) so
# per-test reporting (live log lines, JUnit XML, suite summary) shows an
# approximate per-test share instead of duplicating the whole batch's time
# onto every test in it. The batch's own total time is left untouched
# wherever it's reported at the group/batch level (e.g. the
# "passed all tests in..." line and the Groups: summary section).
# Usage: _batch_avg_duration <total_duration> <test_count> ; echoes integer seconds
_batch_avg_duration() {
    local total="$1"
    local count="$2"
    [[ "$count" -gt 0 ]] || { echo "$total"; return; }
    echo $(( (total + count / 2) / count ))
}

# Runs NEXTQA_RUNNER with the given --name value and --output-dir, using the
# caller's runner_args. Without --log-systemd, nextsystemd's own internal
# noise never reaches stdout at all (hw_setup.sh writes it straight to
# output_dir/nextsystemd*.log unconditionally, live-streaming it to the
# terminal only as an extra, separate step gated by --log-systemd) -- so the
# normal live stream is just GoogleTest output plus our own component logs.
# With cfg_quiet, that stream is fully suppressed on success -- our own
# per-test log_success/log_warn/log_error lines already say what ran and
# how it went, so GoogleTest's own banner/status lines would just be noise.
# On failure, the suppressed output is dumped (along with the real
# nextsystemd log path) since it's needed for debugging. Optional
# <e2e_seconds>/<handoff_seconds> are forwarded as
# --e2e-timeout/--handoff-timeout to nextqa_runner.sh, which (via
# run_flow.sh/hw_setup.sh) bounds the whole call and the handoff phase
# respectively; omit/pass 0 for no bound on either. Both parallel batches
# and single serial tests pass these now -- see _group_call_timeouts.
# Always sets last_slots/last_duration/
# last_timed_out (must be declared by the caller): slots come from
# grepping the nextsystemd log file directly (for FOM accumulation),
# duration in whole seconds (for JUnit reporting), timed_out (true/false)
# tells the caller whether the timeout (rather than the test itself) is
# what ended the run.
# Path to the nextsystemd log this invocation actually writes. Matches
# hw_setup.sh's own log-suffix selection (start_systemd(): NO_HARDWARE takes
# precedence over LOAD_STATE there too), so callers read back the right file.
# Usage: _nextsystemd_log_path <output_dir>
_nextsystemd_log_path() {
    local output_dir="$1"
    local suffix=".log"
    [[ "$cfg_save_state" == true ]] && suffix="_no_hw.log"
    [[ "$cfg_load_state" == true ]] && suffix="_load_state.log"
    echo "${output_dir}/nextsystemd${suffix}"
}

# Prints the projection-related lines of the given nextsystemd log's *last*
# projection round, i.e. from its last "Starting projection for N slots" on.
# When some slots fail to converge the orchestrator requests a recompilation
# and projects again, reusing the slot names, and only the last round is what
# gets applied to the device -- counting across rounds would count slots
# twice. Prints nothing if projection never started.
# Usage: _last_projection_round <nextsystemd_log>
_last_projection_round() {
    local log="$1"
    [[ -f "$log" ]] || return 0
    grep -h -E 'Starting projection for |\] Projecting mill [0-9]+/[0-9]+ - Mill |Finished projection for slot "' "$log" 2>/dev/null | awk '
        /Starting projection for / { n = 0 }
        { line[++n] = $0 }
        END { for (i = 1; i <= n; i++) print line[i] }'
}

# Number of slots that finished projection in the log's last projection round
# (see _last_projection_round); 0 if projection never started.
# Usage: _finished_slots <nextsystemd_log>
_finished_slots() {
    local count
    count=$(_last_projection_round "$1" | grep -c 'Finished projection for slot "') || count=0
    echo "$count"
}

# Prints one key per slot that finished projection in the given nextsystemd
# log's last projection round (see _last_projection_round): the debug
# name(s) of the slot's mill(s), each including its trailing
# ":L:C" (e.g. "...::execute_internal_outlined:81:5"), joined by " + " if
# the slot has several. Names come from the
#   [slot_N] Projecting mill i/K - Mill <func>_<bbg> (<name>) (<cg split>) with a total of B BBGs
# lines; a slot counts only once its 'Finished projection for slot "slot_N"'
# line is there too.
# Usage: _slot_keys <nextsystemd_log>
_slot_keys() {
    local log="$1"
    [[ -f "$log" ]] || return 0
    _last_projection_round "$log" | awk '
        /Finished projection for slot "/ {
            s = $0; sub(/^.*Finished projection for slot "/, "", s); sub(/".*$/, "", s)
            finished[s] = 1; next
        }
        match($0, /\[slot_[0-9]+\] Projecting mill /) {
            slot = substr($0, RSTART + 1); sub(/\].*$/, "", slot)
            name = $0
            sub(/ with a total of [0-9]+ BBGs$/, "", name)
            sub(/ \((Single CG( \(with fallback\))?|[0-9]+ CGs|CG Per BBG - [0-9]+ CGs|Optimized CG Split)\)$/, "", name)
            sub(/^.* - Mill [0-9]+_[0-9]+ \(/, "", name)
            sub(/\)$/, "", name)
            key[slot] = (slot in key) ? key[slot] " + " name : name
        }
        END { for (s in finished) print ((s in key) ? key[s] : "<unnamed " s ">") }'
}

# Like _slot_keys, but keyed by the mangled name of the kernel each mill was
# outlined from, so template instances whose debug names are identical (e.g.
# a lambda inside a class template, instantiated by several tests) stay
# distinct. Needs the run's --dump-ir device_module_*.mlir, whose ns.handoff
# functions (one per kernel's execute_internal, in func_idx order) are
# matched in order onto a projection round's mills sorted by func_idx;
# consecutive mills with the same parent debug name but a new suffix -- a
# ":L:C" source location, or ".schedule_region.N" for mills named after their
# function's mangled name -- belong to the same function (e.g. a scan's two
# loops). Per mill the key is "<mangled>|<suffix>" (or the full debug name
# when it has neither suffix); a slot's mills are joined by " + ". Keys are
# printed for the slots that finished in the last round only (see
# _last_projection_round).
#
# A recompilation after slots fail to converge drops those kernels and
# renumbers func_idx, so rounds are matched one after another: after each
# round, the handoff functions of its non-converged slots are removed before
# matching the next round.
#
# Returns 1, printing nothing, if there's no dump or some round's mill
# groups don't line up 1:1 with the (remaining) handoff functions.
# Usage: _slot_keys_mangled <nextsystemd_log> <dump_ir_dir>
_slot_keys_mangled() {
    local log="$1"
    local dump_dir="$2"
    [[ -f "$log" ]] || return 1
    # No mills at all (e.g. a host-only test, or one with nothing
    # projectable): no slots, and nothing to match -- no dump needed either.
    local n_mill_lines
    n_mill_lines=$(grep -c -E '\] Projecting mill [0-9]+/[0-9]+ - Mill ' "$log" 2>/dev/null) || n_mill_lines=0
    [[ "$n_mill_lines" -gt 0 ]] || return 0
    local mlir
    mlir=$(ls "$dump_dir"/device_module_*.mlir 2>/dev/null | head -1)
    [[ -n "$mlir" ]] || return 1

    local handoff_funcs events
    handoff_funcs=$(grep -E '^\s*llvm\.func' "$mlir" | grep 'ns.handoff' | sed -E 's/.*@M[0-9a-f]{32}__([^(]*)\(.*/\1/')
    # One tagged line per event, with r = projection round (1-based):
    #   S <r>                              round start
    #   F <r> <slot>                       slot finished
    #   X <r> <slot>                       slot failed to converge
    #   M <r> <func_idx> <slot> <name>     mill (debug name incl. ":L:C")
    events=$(grep -h -E 'Starting projection for |\] Projecting mill [0-9]+/[0-9]+ - Mill |Finished projection for slot "|Projection failed to converge for slot "' "$log" 2>/dev/null | awk '
        BEGIN { OFS = "\t"; r = 0 }
        /Starting projection for / { print "S", ++r; next }
        /Finished projection for slot "/ {
            s = $0; sub(/^.*Finished projection for slot "/, "", s); sub(/".*$/, "", s); print "F", r, s; next
        }
        /Projection failed to converge for slot "/ {
            s = $0; sub(/^.*failed to converge for slot "/, "", s); sub(/".*$/, "", s); print "X", r, s; next
        }
        match($0, /\[slot_[0-9]+\] Projecting mill /) {
            slot = substr($0, RSTART + 1); sub(/\].*$/, "", slot)
            name = $0
            sub(/ with a total of [0-9]+ BBGs$/, "", name)
            sub(/ \((Single CG( \(with fallback\))?|[0-9]+ CGs|CG Per BBG - [0-9]+ CGs|Optimized CG Split)\)$/, "", name)
            fidx = name; sub(/^.* - Mill /, "", fidx); sub(/_.*$/, "", fidx)
            sub(/^.* - Mill [0-9]+_[0-9]+ \(/, "", name)
            sub(/\)$/, "", name)
            print "M", r, fidx, slot, name
        }')
    # Every "Projecting mill" line must have been parsed, or the mapping is off.
    [[ $(grep -c '^M' <<< "$events") -eq "$n_mill_lines" ]] || return 1

    # Non-mill events first, then mills sorted by round and func_idx.
    { grep -v '^M' <<< "$events"; grep '^M' <<< "$events" | sort -t$'\t' -k2,2n -k3,3n; } | awk -F'\t' -v handoff="$handoff_funcs" '
        # Checks round cur lined up, then drops its non-converged slots
        # handoff functions so the next round matches what is left.
        function close_round(   i, j, n, s, kept, nk, drop) {
            if (g != nh) bad = 1
            nk = 0
            for (i = 1; i <= g; i++) {
                n = split(gslots[i], s, " "); drop = 0
                for (j = 1; j <= n; j++) if ((cur SUBSEP s[j]) in failed) drop = 1
                if (!drop) kept[++nk] = h[i]
            }
            delete h; for (i = 1; i <= nk; i++) h[i] = kept[i]; nh = nk
            delete gslots; delete seen; g = 0; prev_parent = ""
        }
        BEGIN { nh = (handoff == "") ? 0 : split(handoff, h, "\n"); rounds = 0; cur = 0; g = 0; bad = 0 }
        $1 == "S" { rounds = $2; next }
        $1 == "F" { done[$2 SUBSEP $3] = 1; next }
        $1 == "X" { failed[$2 SUBSEP $3] = 1; next }
        $1 == "M" {
            if ($2 != cur) { if (cur) close_round(); cur = $2 }
            slot = $4; name = $5
            if (match(name, /(:[0-9]+:[0-9]+|\.schedule_region\.[0-9]+)$/)) {
                lc = substr(name, RSTART + 1); parent = substr(name, 1, RSTART - 1)
                if (!(g > 0 && parent == prev_parent && !((g SUBSEP lc) in seen))) g++
                seen[g SUBSEP lc] = 1; prev_parent = parent
            } else {
                g++; lc = name; prev_parent = ""
            }
            gslots[g] = gslots[g] " " slot
            if (cur == rounds) {
                k = h[g] "|" lc
                key[slot] = (slot in key) ? key[slot] " + " k : k
            }
        }
        END {
            if (cur == 0 || cur != rounds) exit 0    # last round projected nothing
            if (g != nh || bad) exit 1
            for (d in done) {
                split(d, p, SUBSEP)
                if (p[1] != rounds) continue
                print ((p[2] in key) ? key[p[2]] : "<unnamed " p[2] ">")
            }
        }'
}

# Usage: _run_measured_test <name_arg> <output_dir> [e2e_seconds] [handoff_seconds]
_run_measured_test() {
    local name_arg="$1"
    local output_dir="$2"
    local e2e_seconds="${3:-0}"
    local handoff_seconds="${4:-0}"
    local nextsystemd_log
    nextsystemd_log=$(_nextsystemd_log_path "$output_dir")

    # The actual timeout(1) process handling lives in hw_setup.sh
    # (run_with_timeout, invoked from nextqa_runner.sh/run_flow.sh); this
    # function only ever forwards seconds values as CLI flags.
    local -a cmd=("$NEXTQA_RUNNER" "${runner_args[@]}" --output-dir "$output_dir" --name "$name_arg")
    [[ "$e2e_seconds" -gt 0 ]] && cmd+=(--e2e-timeout "$e2e_seconds")
    [[ "$handoff_seconds" -gt 0 ]] && cmd+=(--handoff-timeout "$handoff_seconds")

    local start_ts
    start_ts=$(date +%s)

    # Suspend errexit so a failing test doesn't abort the script before we
    # can read its real exit code.
    set +e
    local status captured_output
    if [[ "$cfg_quiet" == true ]]; then
        captured_output=$("${cmd[@]}" 2>&1)
        status=$?
    else
        "${cmd[@]}" 2>&1
        status=$?
    fi
    set -e

    last_duration=$(( $(date +%s) - start_ts ))
    last_timed_out=false
    [[ "$e2e_seconds" -gt 0 && "$status" -eq 124 ]] && last_timed_out=true

    if [[ "$status" -ne 0 ]]; then
        # Non-quiet mode already streamed this output live; quiet mode
        # suppressed it, so surface it now since it's needed to debug.
        [[ "$cfg_quiet" == true ]] && echo "$captured_output"
        if [[ "$last_timed_out" == true ]]; then
            log_warn "Timed out after ${e2e_seconds}s"
        fi
        if [[ -f "$nextsystemd_log" ]]; then
            log_warn "nextsystemd log: $nextsystemd_log"
        fi
    fi

    last_slots=$(_finished_slots "$nextsystemd_log")

    return "$status"
}

# Resets the device's application state between two serial test invocations
# in the same group. Only needed with --no-systemd: nextsystemd is then
# externally-managed and stays up across every nextqa_runner.sh call, so
# leftover optimizer/projection state would otherwise carry over into the
# next test. Skipped for telemless groups (no optimizer state to reset) and
# when systemd is managed normally, since each invocation already boots and
# tears down its own fresh nextsystemd instance.
_reset_hardware_state_between_tests() {
    [[ "$cfg_no_systemd" == true && "$group_telemless" != true ]] || return 0
    log_info "🔄 Resetting device application state before next test..."
    "$NEXTQA_RUNNER" --reset-only
}

# Checks a test's nextsystemd.log for "cannot inline call" warnings.
# Usage: check_inline_warnings <output_dir> ; echoes 1 or 0
check_inline_warnings() {
    local output_dir="$1"
    local log_file
    log_file=$(_nextsystemd_log_path "$output_dir")

    if [[ -f "$log_file" ]] && grep -q "warning: cannot inline call" "$log_file" 2>/dev/null; then
        echo "1"
    else
        echo "0"
    fi
}

# Checks a single log file for the GoogleTest "[ RUN ]" line for one test.
# Building block for check_test_actually_ran (which requires this across
# every log a handed-off group's test is expected to appear in) and for
# _diagnose_test_result (which needs the per-log, per-phase answer).
# Usage: _test_ran_in_single_log <test_name> <test_fixture> <log_file> ; echoes 1 or 0
_test_ran_in_single_log() {
    local test_name="$1"
    local test_fixture="$2"
    local log_file="$3"

    [[ -f "$log_file" ]] || { echo "0"; return; }
    local run_count
    run_count=$(grep -c "^\[ RUN      \] $test_fixture\.$test_name$" "$log_file" 2>/dev/null) || run_count=0
    [[ "$run_count" -ge 1 ]] && echo "1" || echo "0"
}

# Checks a single log file for the GoogleTest "[  FAILED  ]" line for one
# test. Building block for check_test_failed_in_log (which checks across
# every log a handed-off group's test could have failed in) and for
# _diagnose_test_result (which needs the per-log, per-phase answer).
# Usage: _test_failed_in_single_log <test_name> <test_fixture> <log_file> ; echoes 1 or 0
_test_failed_in_single_log() {
    local test_name="$1"
    local test_fixture="$2"
    local log_file="$3"

    [[ -f "$log_file" ]] || { echo "0"; return; }
    local failed_count
    failed_count=$(grep -c "^\[  FAILED  \] $test_fixture\.$test_name " "$log_file" 2>/dev/null) || failed_count=0
    [[ "$failed_count" -ge 1 ]] && echo "1" || echo "0"
}

# Checks a test's test.log for the GoogleTest "[ RUN ]" line to confirm the
# named test was actually invoked (a stale/mistyped gtest filter can
# otherwise exit 0 having run nothing). Says nothing about pass/fail/skip --
# that's test_status's and check_test_skipped's job respectively. A
# handed-off group runs every test twice -- once during the training run
# (test.log), once during the handoff run (test_handoff.log) -- so the line
# is expected in each of those two files there.
# Usage: check_test_actually_ran <test_name> <test_fixture> <output_dir> ; echoes 1 or 0
check_test_actually_ran() {
    local test_name="$1"
    local test_fixture="$2"
    local output_dir="$3"

    local -a log_files=("${output_dir}/test.log")
    [[ "$group_handoff" == true ]] && log_files+=("${output_dir}/test_handoff.log")

    local log_file
    for log_file in "${log_files[@]}"; do
        if [[ "$(_test_ran_in_single_log "$test_name" "$test_fixture" "$log_file")" != "1" ]]; then
            echo "0"
            return
        fi
    done

    echo "1"
}

# Checks a test's test.log for the GoogleTest "[  SKIPPED ]" line to detect a
# GTEST_SKIP() call -- distinct from both "never ran" (check_test_actually_ran)
# and "ran and failed" (test_status), since a skipped test prints its "[ RUN ]"
# line and exits 0 without ever printing "[       OK ]" or "[  FAILED  ]".
# Checked only in the log(s) where the test actually ran, so callers should
# call this after confirming check_test_actually_ran == 1.
# Usage: check_test_skipped <test_name> <test_fixture> <output_dir> ; echoes 1 or 0
check_test_skipped() {
    local test_name="$1"
    local test_fixture="$2"
    local output_dir="$3"

    local -a log_files=("${output_dir}/test.log")
    [[ "$group_handoff" == true ]] && log_files+=("${output_dir}/test_handoff.log")

    local log_file skipped_count
    for log_file in "${log_files[@]}"; do
        [[ -f "$log_file" ]] || continue
        skipped_count=$(grep -c "^\[  SKIPPED \] $test_fixture\.$test_name " "$log_file" 2>/dev/null) || skipped_count=0
        if [[ "$skipped_count" -ge 1 ]]; then
            echo "1"
            return
        fi
    done

    echo "0"
}

# Checks a test's test.log for the GoogleTest "[  FAILED  ]" line to
# determine pass/fail directly from a batch's shared log, without re-running
# the test on its own -- used when a parallel batch fails and the group has
# "repeat_serially": false (see _run_group_parallel_batch_from_log). Checked
# only in the log(s) where the test actually ran, so callers should call
# this after confirming check_test_actually_ran == 1.
# Usage: check_test_failed_in_log <test_name> <test_fixture> <output_dir> ; echoes 1 or 0
check_test_failed_in_log() {
    local test_name="$1"
    local test_fixture="$2"
    local output_dir="$3"

    local -a log_files=("${output_dir}/test.log")
    [[ "$group_handoff" == true ]] && log_files+=("${output_dir}/test_handoff.log")

    local log_file
    for log_file in "${log_files[@]}"; do
        if [[ "$(_test_failed_in_single_log "$test_name" "$test_fixture" "$log_file")" == "1" ]]; then
            echo "1"
            return
        fi
    done

    echo "0"
}

# Checks whether GoogleTest itself reached its own end-of-run banner
# ("[==========] N tests from M test suites ran.") in a single log file --
# i.e. the test binary executed properly and exited on its own terms,
# regardless of which individual tests it ran. Building block for
# check_test_binary_completed (all logs a group is expected to appear in)
# and for _diagnose_test_result (one phase's log at a time).
# Usage: _log_reached_completion_banner <log_file> ; echoes 1 or 0
_log_reached_completion_banner() {
    local log_file="$1"

    if [[ -f "$log_file" ]] && grep -Eq '^\[==========\] [0-9]+ tests? from [0-9]+ test suites? ran\.' "$log_file" 2>/dev/null; then
        echo "1"
    else
        echo "0"
    fi
}

# Checks whether GoogleTest reached its own end-of-run banner in every log
# a test's group is expected to appear in. Used to tell "the binary ran fine
# but this test's filter just didn't match" (a benign skip) apart from "the
# harness never got this far" (e.g. the handoff run's nextloader invocation
# was never reached because optimization/projection crashed first) -- the
# latter is a real failure, not a skip, even though neither one has a
# "[ RUN ]" line for the test.
# Usage: check_test_binary_completed <output_dir> ; echoes 1 or 0
check_test_binary_completed() {
    local output_dir="$1"

    local -a log_files=("${output_dir}/test.log")
    [[ "$group_handoff" == true ]] && log_files+=("${output_dir}/test_handoff.log")

    local log_file
    for log_file in "${log_files[@]}"; do
        if [[ "$(_log_reached_completion_banner "$log_file")" != "1" ]]; then
            echo "0"
            return
        fi
    done

    echo "1"
}

# Builds a one-line, human-readable explanation of *why* a test's run ended
# up the way it did, beyond the bare pass/fail exit code -- for JUnit
# failure/skipped messages and the terminal summary. Checked in priority
# order: an e2e timeout outranks everything else (the run never got a
# chance to tell us anything more specific); then whether the training run
# itself even completed (a crash there, e.g. during IR
# extraction/optimization/projection, taints everything downstream); then,
# for handed-off groups, whether the handoff run completed (a
# HANDOFF_TIMEOUT marker means it specifically timed out; otherwise
# training's own pass/fail tells us whether handoff was skipped as a direct
# consequence of a training failure, or crashed independently after a clean
# training pass); finally, once both phases are confirmed complete, a
# side-by-side comparison of which phase(s) actually failed. Echoes "" when
# there's nothing more useful to say than the plain pass/fail verdict.
# Usage: _diagnose_test_result <test_name> <test_fixture> <output_dir> <timed_out:true|false>
_diagnose_test_result() {
    local test_name="$1"
    local test_fixture="$2"
    local output_dir="$3"
    local timed_out="$4"

    if [[ "$timed_out" == true ]]; then
        echo "Timed out: the run exceeded its configured E2E time budget"
        return
    fi

    local training_log="${output_dir}/test.log"
    local training_completed
    training_completed="$(_log_reached_completion_banner "$training_log")"

    if [[ "$training_completed" != "1" ]]; then
        echo "Crashed before the training run completed (likely during IR extraction/optimization/projection)"
        return
    fi

    local training_failed
    training_failed=$(_test_failed_in_single_log "$test_name" "$test_fixture" "$training_log")

    if [[ "$group_handoff" != true ]]; then
        echo ""
        return
    fi

    local handoff_log="${output_dir}/test_handoff.log"
    local handoff_completed
    handoff_completed="$(_log_reached_completion_banner "$handoff_log")"

    if [[ "$handoff_completed" != "1" ]]; then
        if grep -q "HANDOFF_TIMEOUT:" "$handoff_log" 2>/dev/null; then
            echo "Handoff timed out before completing"
        elif [[ "$training_failed" == "1" ]]; then
            echo "Failed during training; handoff was never attempted for this batch as a result"
        else
            echo "Passed during training, but the handoff run crashed before completing"
        fi
        return
    fi

    local handoff_failed
    handoff_failed=$(_test_failed_in_single_log "$test_name" "$test_fixture" "$handoff_log")

    if [[ "$training_failed" == "1" && "$handoff_failed" == "1" ]]; then
        echo "Failed in both the training run and the handoff run"
    elif [[ "$training_failed" == "1" ]]; then
        echo "Failed during training"
    elif [[ "$handoff_failed" == "1" ]]; then
        echo "Passed during training but failed during handoff"
    else
        echo ""
    fi
}

# Appends one row to RESULTS_FILE for generate_junit_xml/generate_csv_from_xml.
# timed_out (default false, pass the caller's last_timed_out) feeds
# _diagnose_test_result's e2e-timeout check. contaminated is derived here
# (not passed in) from check_test_binary_completed -- true whenever this
# test's own run never reached a clean GoogleTest completion in every log
# it's expected to appear in, regardless of why. The test still counts as a
# normal pass/fail/tolerated result based on exit_code/class as usual;
# contaminated and the diagnosis message are purely annotations on top of
# that verdict, surfaced in JUnit/summary output. batch_size (default 1) is
# the number of tests <duration> was split across via _batch_avg_duration --
# 1 means <duration> is this test's own real measurement (a serial run);
# >1 flags it as a divided average share of a parallel batch's total time,
# so JUnit/summary consumers can annotate it accordingly.
# Usage: _record_test_result <test_name> <duration> <exit_code> <output_dir> [timed_out] [batch_size]
_record_test_result() {
    local name="$1"
    local duration="$2"
    local exit_code="$3"
    local output_dir="$4"
    local timed_out="${5:-false}"
    local batch_size="${6:-1}"

    local test_failed=0
    [[ "$exit_code" -ne 0 ]] && test_failed=1

    local has_inline_warnings actually_ran skipped
    has_inline_warnings=$(check_inline_warnings "$output_dir")
    actually_ran=$(check_test_actually_ran "$name" "$group_fixture" "$output_dir")
    skipped=0
    [[ "$actually_ran" == "1" ]] && skipped=$(check_test_skipped "$name" "$group_fixture" "$output_dir")

    local contaminated=0
    [[ "$batch_size" -gt 1 && "$(check_test_binary_completed "$output_dir")" != "1" ]] && contaminated=1

    local diagnosis=""
    [[ "$test_failed" -eq 1 ]] && diagnosis=$(_diagnose_test_result "$name" "$group_fixture" "$output_dir" "$timed_out")

    local class
    class=$(_test_class "$name")

    # output_dir is carried as an extra trailing field so generate_junit_xml
    # can find each row's timing_data.txt directly, since our directory
    # layout is nested (suite/group[/test]) rather than test.sh's flat one.
    # class ("passing"/"may_fail"/"failing"/"hanging") lets consumers tell a
    # tolerated failure apart from a real one. skipped (distinct from
    # actually_ran) flags a GTEST_SKIP() -- the test ran but never reached
    # OK/FAILED. contaminated (see above), batch_size, and diagnosis are
    # purely annotations on top of the real pass/fail/tolerated verdict.
    # diagnosis is the last field since it's free-form text (may itself
    # contain '|'); `read` assigns all trailing input to the last requested
    # variable, so as long as no field is read after it, that's safe.
    echo "${name}|${duration}|${exit_code}|1|${test_failed}|${has_inline_warnings}|${actually_ran}|${output_dir}|${class}|${skipped}|${contaminated}|${batch_size}|${diagnosis}" >> "$RESULTS_FILE"
}

# Appends one row to GROUP_RESULTS_FILE for print_summary's Groups: section.
# slots/serial_slots are the group's FOM slot count and, for a serially run
# group, the plain per-test sum it was reconstructed from (see
# _report_group_fom); either is empty when not measured.
# Usage: _record_group_result <group_name> <duration> <had_real_failure:true|false> <had_tolerated_event:true|false> [slots] [serial_slots]
_record_group_result() {
    local name="$1"
    local duration="$2"
    local had_failure="$3"
    local had_tolerated="$4"
    local slots="${5:-}"
    local serial_slots="${6:-}"
    echo "${name}|${duration}|${had_failure}|${had_tolerated}|${slots}|${serial_slots}" >> "$GROUP_RESULTS_FILE"
}

# Prints a group's measured FOMs and warns if they don't match the JSON's
# declared group_fom_slots (when present). Also remembers them for the
# Groups: summary (group_measured_slots/group_serial_slots, reset per group
# by run_test_group).
# Usage: _report_group_fom <group_name> <slots> [serial_slots]
_report_group_fom() {
    local group="$1"
    local slots="$2"

    log_info "📊 Group '$group' FOM: slots=$slots"
    suite_number_of_slots=$(( ${suite_number_of_slots:-0} + slots ))
    group_measured_slots="$slots"
    group_serial_slots="${3:-}"

    if [[ -n "${group_fom_slots:-}" && "$slots" != "$group_fom_slots" ]]; then
        log_warn "🚩 Group '$group' slot count mismatch: measured $slots, expected $group_fom_slots"
        fom_warnings+=("Group '$group': slot count mismatch (measured $slots, expected $group_fom_slots)")
    fi
}

# Loads and runs a single group via NEXTQA_RUNNER.
# Usage: run_test_group <suite_name> <group_name>
run_test_group() {
    local suite="$1"
    local group="$2"

    load_group "$suite" "$group"

    if [[ "$cfg_serialize" == true ]]; then
        group_parallel=false
    fi

    if [[ "$cfg_never_repeat_serially" == true ]]; then
        group_repeat_serially=false
    fi

    if [[ "$cfg_telemless" == true ]]; then
        group_telemless=true
    fi

    if [[ "$cfg_no_handoff" == true && "$group_handoff" == true ]]; then
        log_info "🚫 Skipping group '$group' in suite '$suite' (handed off, --no-handoff specified)"
        return 0
    fi

    local runner_args=(--type test)
    [[ "$group_handoff" == true ]] && runner_args+=(--handoff --dump-ir) || runner_args+=(--host-only)
    [[ "$group_telemless" == true ]] && runner_args+=(--telemless)
    [[ "$cfg_no_device" == true ]] && runner_args+=(--host-only)
    [[ "$cfg_no_systemd" == true ]] && runner_args+=(--no-systemd)
    [[ "$cfg_load_state" == true ]] && runner_args+=(--load-state)
    [[ "$cfg_save_state" == true ]] && runner_args+=(--no-hardware)

    # Give each group its own loader state file so groups sharing the same
    # executable don't overwrite each other's --save-state/--load-state data.
    export NEXT_SAVED_STATE_SUFFIX=".${suite}.${group}.next-saved-state"

    local last_slots last_duration last_timed_out

    # --only-* flags restrict which of a group's declared test classes run.
    # With none set (the default), every class the group declares runs as
    # usual; with one or more set, only those classes run.
    local run_passing=true run_may_fail=true run_failing=true run_hanging=true
    if [[ "$cfg_only_passing" == true || "$cfg_only_may_fail" == true || "$cfg_only_failing" == true || "$cfg_only_hanging" == true ]]; then
        run_passing="$cfg_only_passing"
        run_may_fail="$cfg_only_may_fail"
        run_failing="$cfg_only_failing"
        run_hanging="$cfg_only_hanging"
    fi

    local tests_passing="" tests_may_fail="" tests_failing="" tests_hanging=""
    local test_count_passing=0 test_count_may_fail=0
    if [[ "$run_passing" == true ]]; then
        tests_passing="$group_tests_passing"
        test_count_passing="$group_test_count_passing"
    fi
    if [[ "$run_may_fail" == true ]]; then
        tests_may_fail="$group_tests_may_fail"
        test_count_may_fail="$group_test_count_may_fail"
    fi
    [[ "$run_failing" == true ]] && tests_failing="$group_tests_failing"
    [[ "$run_hanging" == true ]] && tests_hanging="$group_tests_hanging"

    if [[ -z "$tests_passing$tests_may_fail$tests_failing$tests_hanging" ]]; then
        if [[ -z "$group_tests" ]]; then
            log_info "⏭️  Skipping group '$group' in suite '$suite' (all tests are skipped)"
        else
            log_info "⏭️  Skipping group '$group' in suite '$suite' (no tests match --only-* filter)"
        fi
        return 0
    fi

    # Set by _run_group_serially as it goes (dynamic scoping -- it doesn't
    # declare its own locals of these names): group_real_failure means a
    # passing-class test actually failed; group_tolerated_event means a
    # may_fail test failed or a failing (xfail) test ran at all, neither of
    # which counts against the suite but is still worth flagging in the
    # Groups: summary below.
    local group_real_failure=false
    local group_tolerated_event=false
    # Set by _report_group_fom, same dynamic scoping.
    local group_measured_slots=""
    local group_serial_slots=""
    local group_start_ts
    group_start_ts=$(date +%s)
    local group_status=0

    if [[ "$group_parallel" == true ]]; then
        local overall_status=0

        # Passing tests are batched together; any failure is real, so a
        # failed batch falls back to a serial re-run (of just this subset) to
        # identify the culprit(s).
        if [[ -n "$tests_passing" ]]; then
            if ! _run_group_parallel_batch "$suite" "$group" "$tests_passing" "$test_count_passing" ""; then
                overall_status=1
            fi
        fi

        # may_fail tests are batched together separately from passing tests,
        # so a may_fail failure never taints the passing batch's result (and
        # vice versa). Their failures never count against the group/suite --
        # _run_group_parallel_batch/_run_group_serially already know that via
        # each test's class -- so its return status is irrelevant here.
        if [[ -n "$tests_may_fail" ]]; then
            _run_group_parallel_batch "$suite" "$group" "$tests_may_fail" "$test_count_may_fail" "may_fail" || true
        fi

        # failing (xfail) tests are already known/expected to fail, so
        # there's no point batching them just to immediately fall back to a
        # serial re-run every time -- run them serially straight away.
        if [[ -n "$tests_failing" ]]; then
            _run_group_serially "$suite" "$group" true " (failing, serial)" "$tests_failing" || true
        fi

        # hanging tests may never return control on their own, so they're
        # never batched (a hang in a batch would take the whole batch down
        # with it) -- always run serially, one at a time, under a timeout.
        if [[ -n "$tests_hanging" ]]; then
            _run_group_serially "$suite" "$group" true " (hanging, serial)" "$tests_hanging" || true
        fi

        group_status="$overall_status"
    else
        # Non-parallel groups run every selected class as one flat serial
        # list; each test's own class is still looked up individually via
        # _test_class for pass/fail/FOM accounting.
        local combined_tests="" part
        for part in "$tests_passing" "$tests_may_fail" "$tests_failing" "$tests_hanging"; do
            [[ -n "$part" ]] || continue
            combined_tests="${combined_tests}${combined_tests:+$'\n'}${part}"
        done
        _run_group_serially "$suite" "$group" false "" "$combined_tests" || group_status=1
    fi

    local group_duration
    group_duration=$(( $(date +%s) - group_start_ts ))
    # Host-only groups never project anything, so there's no slot count to show
    if [[ "$group_handoff" != true ]]; then
        group_measured_slots=""
        group_serial_slots=""
    fi
    _record_group_result "$group" "$group_duration" "$group_real_failure" "$group_tolerated_event" "$group_measured_slots" "$group_serial_slots"

    return "$group_status"
}

# Runs a subset of a group's tests together in one parallel nextqa_runner.sh
# invocation. On failure, re-runs just that subset serially (via
# _run_group_serially) to identify which test(s) actually failed -- unless
# the group has "repeat_serially": false, in which case each test's
# pass/fail is instead read directly off the failed batch's own GoogleTest
# output (via _run_group_parallel_batch_from_log), with no re-run. Returns 0
# iff every passing-class test in the subset ultimately passed.
# Usage: _run_group_parallel_batch <suite> <group> <test_list> <test_count> <batch_label>
# batch_label tags log lines, e.g. "may_fail"; "" (passing batch) displays as "passing".
_run_group_parallel_batch() {
    local suite="$1"
    local group="$2"
    local test_list="$3"
    local test_count="$4"
    local batch_label="$5"

    local name_arg="$group_executable"
    local test_name
    while IFS= read -r test_name; do
        [[ -z "$test_name" ]] && continue
        name_arg+=":$group_fixture.$test_name"
    done <<< "$test_list"

    local group_output_dir="$TEST_RESULTS_DIR/$suite/$group"

    local label_suffix=", ${batch_label:-passing} batch"

    local e2e_seconds handoff_seconds
    IFS=' ' read -r e2e_seconds handoff_seconds <<< "$(_group_call_timeouts "$test_count")"

    log_info "⚡ Running group '$group' in suite '$suite' (parallel${label_suffix})"
    pushd "$KOKKOS_ROOT" >/dev/null
    if _run_measured_test "$name_arg" "$group_output_dir" "$e2e_seconds" "$handoff_seconds"; then
        popd >/dev/null

        # One nextqa_runner invocation covered the whole batch, so every
        # test in it shares the same duration and artifact directory --
        # there's only one real timing_data.txt/nextsystemd.log for the
        # whole batch, not one per test. generate_junit_xml's per-testcase
        # <properties> (startup/shutdown/IR/optimizer/projection/handoff
        # times) will therefore come out identical across every test in a
        # given batch: that's the batch's shared measurement duplicated
        # onto each row, not a genuine per-test breakdown. Only
        # _run_group_serially's tests get real individual timing data. Per-
        # test durations reported below (live log, JUnit XML, summary) are
        # therefore the batch's total time divided evenly across its tests
        # (see _batch_avg_duration), not a real measurement -- the batch's
        # own total is still reported as-is further down and in the
        # Groups: summary section.
        local avg_duration
        avg_duration=$(_batch_avg_duration "$last_duration" "$test_count")
        while IFS= read -r test_name; do
            [[ -z "$test_name" ]] && continue

            if [[ "$(check_test_actually_ran "$test_name" "$group_fixture" "$group_output_dir")" == "1" ]]; then
                if [[ "$(check_test_skipped "$test_name" "$group_fixture" "$group_output_dir")" == "1" ]]; then
                    log_warn "⏭️  Test '$test_name' was skipped (parallel${label_suffix})"
                else
                    log_success "✅ Test '$test_name' passed in $(format_duration "$avg_duration") (parallel${label_suffix}, divided average of ${test_count}-test batch)"
                fi
                _record_test_result "$test_name" "$avg_duration" 0 "$group_output_dir" "false" "$test_count"
            else
                log_error "❓ Test '$test_name' did not get executed (parallel${label_suffix})"
                _record_test_result "$test_name" 0 0 "$group_output_dir" "false" "$test_count"
            fi

        done <<< "$test_list"

        log_success "☑️ Group '$group' passed all tests in $(format_duration "$last_duration") (parallel${label_suffix})"
        # FOM is only meaningful for the passing batch -- this whole batch is
        # non-passing (e.g. may_fail) when batch_label is set, so its cost
        # isn't representative of the group's declared expectation.
        [[ -z "$batch_label" ]] && _report_group_fom "$group" "$last_slots"

        # Every test in the batch passed, so it all adds to the total with
        # nothing added to the failure count.
        suite_total_tests=$((suite_total_tests + test_count))

        return 0
    fi
    popd >/dev/null

    if [[ "$group_repeat_serially" == false ]]; then
        log_warn "⚠️ Group '$group' batch failed while parallel${label_suffix}; reading individual result(s) from the batch's GoogleTest output instead of re-running serially (repeat_serially=false)"
        _run_group_parallel_batch_from_log "$suite" "$group" "$test_list" "$batch_label" "$group_output_dir"
        return $?
    fi

    log_warn "⚠️ Group '$group' batch failed while parallel${label_suffix}; re-running serially to identify which test(s) failed"
    _run_group_serially "$suite" "$group" true " (serial re-run${label_suffix})" "$test_list"
}

# Determines each test's real pass/fail outcome from a failed parallel
# batch's own GoogleTest logs (test.log / test_handoff.log), instead of
# re-running the subset serially -- for groups with "repeat_serially":
# false. Reuses the same per-test log checks _run_group_serially uses
# (actually-ran, binary-completed, skipped), plus check_test_failed_in_log
# for the raw pass/fail verdict, and shares _account_test_outcome for
# class-based counting. All tests in the batch share last_duration/
# last_slots from the one nextqa_runner.sh invocation that
# already ran (set by the caller's _run_measured_test), same caveat as the
# success path re: per-testcase timing not being a real breakdown.
#
# If the batch's own harness never reached GoogleTest's completion banner at
# all (check_test_binary_completed == 0 -- e.g. optimization/projection
# crashed before the handoff run's test binary could even start), there is
# no per-test log data to read for ANY test in the batch: every test in it
# is marked failed and flagged contaminated (its verdict rides along with
# the batch-level crash rather than reflecting its own run) instead of being
# individually inspected.
# Usage: _run_group_parallel_batch_from_log <suite> <group> <test_list> <batch_label> <output_dir>
_run_group_parallel_batch_from_log() {
    local suite="$1"
    local group="$2"
    local test_list="$3"
    local batch_label="$4"
    local output_dir="$5"

    local label_suffix=", ${batch_label:-passing} batch"
    local overall_status=0

    # Same caveat as _run_group_parallel_batch: there's only one real
    # duration for the whole batch, so per-test durations reported below are
    # last_duration divided evenly across the batch's test count (see
    # _batch_avg_duration), not a genuine per-test measurement.
    local test_count=0
    local test_name
    while IFS= read -r test_name; do
        [[ -z "$test_name" ]] && continue
        test_count=$((test_count + 1))
    done <<< "$test_list"
    local avg_duration
    avg_duration=$(_batch_avg_duration "$last_duration" "$test_count")

    while IFS= read -r test_name; do
        [[ -z "$test_name" ]] && continue

        if [[ "$(check_test_actually_ran "$test_name" "$group_fixture" "$output_dir")" != "1" ]]; then
            if [[ "$(check_test_binary_completed "$output_dir")" == "1" ]]; then
                log_error "❓ Test '$test_name' did not get executed (parallel${label_suffix})"
                _record_test_result "$test_name" 0 0 "$output_dir" "false" "$test_count"
                continue
            fi
            # The batch's own harness never reached a clean GoogleTest
            # completion (e.g. optimization/projection/handoff crashed) --
            # every test sharing this output_dir hits this same branch, so
            # _diagnose_test_result's message (via _record_test_result) is
            # what actually distinguishes them (e.g. "passed training, but
            # handoff crashed" vs "crashed before training completed").
            log_warn "⚠️  Test '$test_name' never got a chance to run to completion -- harness did not complete (check nextsystemd.log) (parallel${label_suffix})"
            _account_test_outcome "$test_name" 1 "$avg_duration" "$output_dir" " (parallel${label_suffix})" "$last_timed_out" "" "$test_count" || overall_status=1
            continue
        fi

        if [[ "$(check_test_skipped "$test_name" "$group_fixture" "$output_dir")" == "1" ]]; then
            log_warn "⏭️  Test '$test_name' was skipped (parallel${label_suffix})"
            _record_test_result "$test_name" "$avg_duration" 0 "$output_dir" "false" "$test_count"
            suite_total_tests=$((suite_total_tests + 1))
            continue
        fi

        local test_status=0
        [[ "$(check_test_failed_in_log "$test_name" "$group_fixture" "$output_dir")" == "1" ]] && test_status=1
        _account_test_outcome "$test_name" "$test_status" "$avg_duration" "$output_dir" " (parallel${label_suffix})" "$last_timed_out" "" "$test_count" || overall_status=1
    done <<< "$test_list"

    # FOM is only meaningful for the passing batch, same as the success path.
    [[ -z "$batch_label" ]] && _report_group_fom "$group" "$last_slots"

    return "$overall_status"
}

# Applies a test's class (passing/may_fail/failing/hanging) to its raw
# pass/fail outcome: logs the right message, records the result row, and
# updates the group/suite-level counters (dynamic scoping -- reads/writes
# group_real_failure/group_tolerated_event/suite_total_tests/
# suite_failed_tests from the caller, same as _run_group_serially always
# has). Shared between _run_group_serially (per-test runs) and
# _run_group_parallel_batch_from_log (reading outcomes off a failed batch's
# shared log instead of re-running). test_status is the test's raw exit
# status (0 pass, nonzero fail) regardless of class; log_suffix tags log
# lines with context (e.g. ", parallel batch"); timed_out/e2e_seconds are
# only meaningful for the "hanging" class's own timeout message.
# Returns 1 (via exit code, for the caller's `|| counts_as_failure=1`) if
# this outcome counts as a real (passing-class) failure, 0 otherwise.
# timed_out is also forwarded to _record_test_result (see
# there) so _diagnose_test_result's e2e-timeout check applies; it doesn't
# change any of the class-based accounting here. batch_size (default 1, see
# _record_test_result) is forwarded verbatim and, when >1, also appended to
# the live log line so it's clear <duration> is a divided average share of a
# parallel batch's total time rather than a real per-test measurement.
# Usage: _account_test_outcome <test_name> <test_status> <duration> <output_dir> [log_suffix] [timed_out] [e2e_seconds] [batch_size]
_account_test_outcome() {
    local test_name="$1"
    local test_status="$2"
    local duration="$3"
    local output_dir="$4"
    local log_suffix="${5:-}"
    local timed_out="${6:-false}"
    local e2e_seconds="${7:-0}"
    local batch_size="${8:-1}"

    local time_note=""
    [[ "$batch_size" -gt 1 ]] && time_note=" (in $(format_duration "$duration"), divided average of ${batch_size}-test batch)"

    local class
    class=$(_test_class "$test_name")
    local counts_as_failure=0
    if [[ "$test_status" -eq 0 ]]; then
        if [[ "$class" == "failing" ]]; then
            log_warn "👀  Test '$test_name' unexpectedly passed (declared 'failing' -- consider promoting it to 'may_fail')${time_note}$log_suffix"
        elif [[ "$class" == "hanging" ]]; then
            log_warn "👀  Test '$test_name' finished without hanging (declared 'hanging' -- consider promoting it to 'may_fail')${time_note}$log_suffix"
        else
            log_success "✅ Test '$test_name' passed${time_note}$log_suffix"
        fi
    else
        case "$class" in
            may_fail)
                log_warn "⚠️  Test '$test_name' failed but is marked may_fail — not counting as a failure${time_note}$log_suffix"
                ;;
            failing)
                log_warn "⚠️  Test '$test_name' failed as expected (declared 'failing')${time_note}$log_suffix"
                ;;
            hanging)
                if [[ "$timed_out" == true ]]; then
                    log_warn "⏱️  Test '$test_name' hung and was killed after ${e2e_seconds}s (declared 'hanging' -- not counting as a failure)${time_note}$log_suffix"
                else
                    log_warn "⚠️  Test '$test_name' failed but is marked hanging — not counting as a failure${time_note}$log_suffix"
                fi
                ;;
            *)
                log_error "🛑 Test '$test_name' failed${time_note}$log_suffix"
                counts_as_failure=1
                ;;
        esac
    fi

    [[ "$counts_as_failure" -eq 1 ]] && group_real_failure=true
    if [[ "$class" == "failing" ]] || { [[ "$class" == "may_fail" || "$class" == "hanging" ]] && [[ "$test_status" -ne 0 ]]; }; then
        group_tolerated_event=true
    fi

    _record_test_result "$test_name" "$duration" "$test_status" "$output_dir" "$timed_out" "$batch_size"
    suite_total_tests=$((suite_total_tests + 1))
    [[ "$counts_as_failure" -eq 1 ]] && suite_failed_tests=$((suite_failed_tests + 1))

    return "$counts_as_failure"
}

# Runs every test in the given list one at a time via nextqa_runner.sh,
# resetting hardware state between tests as needed, accumulating FOM totals,
# recording each test's result, and reporting the group's FOM. Returns 0 iff
# every passing-class test in the list passed.
# Usage: _run_group_serially <suite> <group> <reset_before_first:true|false> <log_context_suffix> <test_list>
_run_group_serially() {
    local suite="$1"
    local group="$2"
    local reset_before_first="$3"
    local log_context_suffix="$4"
    local test_list="$5"

    local test_name
    local status=0
    # FOM (slots) is only ever compared against a group's declared
    # expectation using passing-class measurements -- may_fail/failing tests
    # aren't representative of the group's expected steady-state cost.
    #
    # The group's slot count must match what one parallel batch of the same
    # tests projects, so per-test counts can't simply be summed: a kernel
    # shared by several tests gets a slot in each serial run but only one in
    # the batch. Per slot key take the most slots any single test projected
    # with it, and sum those. Keys are mangled-name based (see
    # _slot_keys_mangled) when every passing test has a usable --dump-ir
    # dump; otherwise the whole group falls back to debug-name keys (see
    # _slot_keys) -- mixing the two would count shared kernels twice. The
    # debug-name fallback undercounts when template instances sharing a debug
    # name (e.g. lambdas in a class template) are split across tests.
    local total_slots_passing=0
    local passing_test_count=0
    local slot_counts_file mangled_counts_file
    slot_counts_file=$(mktemp)
    mangled_counts_file=$(mktemp)
    local mangled_keys_ok=true mangled_keys
    local -a mangled_missing=()
    local is_first_test=true
    while IFS= read -r test_name; do
        [[ -z "$test_name" ]] && continue
        [[ "$is_first_test" == true && "$reset_before_first" != true ]] || _reset_hardware_state_between_tests
        is_first_test=false

        log_info "⚡ Running test '$test_name' from group '$group' in suite '$suite'${log_context_suffix}"
        local test_output_dir="$TEST_RESULTS_DIR/$suite/$group/$test_name"
        local test_status=0
        local e2e_seconds handoff_seconds
        IFS=' ' read -r e2e_seconds handoff_seconds <<< "$(_group_call_timeouts 1)"
        pushd "$KOKKOS_ROOT" >/dev/null
        # Every serially-run test is bounded by the group's e2e budget
        # (default 1800s+300s overhead, see load_group) -- not just hanging
        # ones. For hanging tests a timeout is the expected/tolerated
        # outcome; for every other class it's just an extra safety net
        # against an unexpected hang.
        _run_measured_test "$group_executable:$group_fixture.$test_name" "$test_output_dir" "$e2e_seconds" "$handoff_seconds" || test_status=1
        popd >/dev/null

        # Check if the test actually ran according to the GoogleTest output
        if [[ "$(check_test_actually_ran "$test_name" "$group_fixture" "$test_output_dir")" != "1" ]]; then
            if [[ "$(check_test_binary_completed "$test_output_dir")" == "1" ]]; then
                # GoogleTest itself ran fine to its own completion banner in
                # every expected log -- this test's filter just never
                # matched (stale/mistyped name), so it's neither a pass nor
                # a failure.
                log_error "❓ Test '$test_name' did not get executed"
                _record_test_result "$test_name" 0 0 "$test_output_dir"
                continue
            fi
            # The harness itself didn't reach a clean GoogleTest completion
            # (e.g. a handoff group's optimization/projection crashed before
            # the handoff run's test binary could even start) -- that's a
            # real failure, not a benign skip, so fall through into the
            # normal class-based accounting below (which logs the actual
            # verdict) with a forced failure.
            log_warn "⚠️  Test '$test_name' never got a chance to run to completion -- harness did not complete (check nextsystemd.log)"
            test_status=1
        fi

        # A GTEST_SKIP() prints its "[ RUN ]" line but never reaches
        # OK/FAILED -- distinct from both "never ran" (above) and a real
        # pass/fail, so it's neither a pass nor a failure here.
        if [[ "$(check_test_skipped "$test_name" "$group_fixture" "$test_output_dir")" == "1" ]]; then
            log_warn "⏭️  Test '$test_name' was skipped"
            _record_test_result "$test_name" "$last_duration" "$test_status" "$test_output_dir"
            suite_total_tests=$((suite_total_tests + 1))
            continue
        fi

        # test_status always reflects the test's real, raw outcome -- only
        # whether it counts against the group/suite (and how it's logged)
        # depends on its declared class, handled by _account_test_outcome.
        local class
        class=$(_test_class "$test_name")
        local counts_as_failure=0
        _account_test_outcome "$test_name" "$test_status" "$last_duration" "$test_output_dir" "" "$last_timed_out" "$e2e_seconds" || counts_as_failure=1

        [[ "$counts_as_failure" -eq 1 ]] && status=1
        if [[ "$class" == "passing" ]]; then
            total_slots_passing=$((total_slots_passing + last_slots))
            passing_test_count=$((passing_test_count + 1))
            local test_log
            test_log=$(_nextsystemd_log_path "$test_output_dir")
            _slot_keys "$test_log" | sort | uniq -c >> "$slot_counts_file"
            if mangled_keys=$(_slot_keys_mangled "$test_log" "$test_output_dir/dump_ir"); then
                [[ -n "$mangled_keys" ]] && sort <<< "$mangled_keys" | uniq -c >> "$mangled_counts_file"
            else
                mangled_keys_ok=false
                mangled_missing+=("$test_name")
            fi
        fi
    done <<< "$test_list"

    # Nothing to compare against expected FOM if this list had no passing
    # tests at all (e.g. the always-serial "failing" tests).
    if [[ "$passing_test_count" -gt 0 ]]; then
        local counts_file="$mangled_counts_file" key_kind="mangled names"
        if [[ "$mangled_keys_ok" != true ]]; then
            counts_file="$slot_counts_file"
            key_kind="debug names"
            log_warn "⚠️  Group '$group': no usable IR dump for ${#mangled_missing[@]} test(s) (${mangled_missing[*]}); deduplicating serial slots by debug name, which can undercount template instances"
        fi
        local batch_equivalent_slots
        batch_equivalent_slots=$(awk '{ n = $1; $1 = ""; if (n > max[$0]) max[$0] = n }
                                      END { for (k in max) s += max[k]; print s + 0 }' "$counts_file")
        log_info "📊 Group '$group' serial slots: ${total_slots_passing} projected across ${passing_test_count} test(s), ${batch_equivalent_slots} with kernels shared between tests counted once (by ${key_kind})"
        _report_group_fom "$group" "$batch_equivalent_slots" "$total_slots_passing"
    fi
    rm -f "$slot_counts_file" "$mangled_counts_file"
    return "$status"
}

# Prints the group names to run for a suite, one per line.
# Uses cfg_group if set; otherwise loads every group defined for the suite.
# Usage: load_suite_groups <suite_name>
load_suite_groups() {
    local suite="$1"

    if ! jq -e --arg s "$suite" 'has($s)' "$TEST_SUITES_CONFIG" >/dev/null 2>&1; then
        log_error "Suite '$suite' not found in $TEST_SUITES_CONFIG"
        exit 3
    fi

    if [[ -n "$cfg_group" ]]; then
        printf '%s\n' "$cfg_group"
        return 0
    fi

    jq -r --arg s "$suite" '.[$s] | keys[]' "$TEST_SUITES_CONFIG"
}

# Format duration in seconds to human-readable format
format_duration() {
    local total_seconds=$1
    local hours=$((total_seconds / 3600))
    local minutes=$(((total_seconds % 3600) / 60))
    local seconds=$((total_seconds % 60))

    if [[ $hours -gt 0 ]]; then
        printf "%dh %dm %ds" "$hours" "$minutes" "$seconds"
    elif [[ $minutes -gt 0 ]]; then
        printf "%dm %ds" "$minutes" "$seconds"
    else
        printf "%ds" "$seconds"
    fi
}

# Escapes XML special characters in free-form text for safe use inside XML
# attributes/text nodes (test names, diagnosis messages, property values).
# Usage: _xml_escape <text> ; echoes the escaped text
_xml_escape() {
    echo "$1" | sed 's/&/\&amp;/g; s/</\&lt;/g; s/>/\&gt;/g; s/"/\&quot;/g; s/'"'"'/\&apos;/g'
}

# Generate JUnit XML for the test suite
# Uses a temporary file to pass arrays between functions
generate_junit_xml() {
    local suite_name="$1"
    local suite_duration="$2"
    local suite_total_tests="$3"
    local suite_failed_tests="$4"
    local results_file="$5"

    local xml_file="${TEST_RESULTS_DIR}/${suite_name}_results.xml"
    local timestamp
    timestamp="$(date -u +"%Y-%m-%dT%H:%M:%S")"

    # Ensure test_results directory exists
    mkdir -p "$(dirname "$xml_file")"

    # Calculate total tests and failures
    local total_tests=$suite_total_tests
    local total_errors=0
    local total_disabled=0

    # Failures on a may_fail/failing/hanging test are tolerated in the
    # suite's own pass/fail verdict either way (suite_failed_tests never
    # counts them) -- but whether they're rendered here as <skipped> or
    # <failure> depends on --skip-known-failures (cfg_skip_known_failures):
    # with it, they're <skipped> so JUnit-consuming CI dashboards that count
    # <failure> elements directly don't go red over a known issue; without
    # it (the default), they're rendered as genuine <failure> elements. Both
    # total_skipped/total_failures below are recomputed from the results
    # file (rather than trusting suite_total_tests/suite_failed_tests
    # as-is) so the header attributes stay consistent with which element
    # each per-testcase block below actually emits.
    local total_skipped total_failures
    if [[ "$cfg_skip_known_failures" == true ]]; then
        total_skipped=$(awk -F'|' '($7 == "0" && $3 == 0) || $10 == "1" || ($3 != 0 && $9 != "passing")' "$results_file" | wc -l)
        total_failures=$suite_failed_tests
    else
        total_skipped=$(awk -F'|' '($7 == "0" && $3 == 0) || $10 == "1"' "$results_file" | wc -l)
        total_failures=$(awk -F'|' '$3 != 0 && $10 != "1" && !($7 == "0" && $3 == 0)' "$results_file" | wc -l)
    fi

    # Total of every group's FOM slot count (see _report_group_fom): what the
    # groups' parallel batches project, or for serially run groups the same
    # number reconstructed from their per-test runs. A parallel batch's slots
    # aren't attributable to any one of its tests, so its testcases carry no
    # number_of_slots property; serially run testcases still do.
    local slots_attr=""
    [[ -n "$suite_number_of_slots" ]] && slots_attr=" number_of_slots=\"$suite_number_of_slots\""

    # Write XML header
    cat > "$xml_file" <<EOF
<?xml version="1.0" encoding="UTF-8"?>
<testsuites tests="$total_tests" failures="$total_failures" disabled="$total_disabled" errors="$total_errors" time="$suite_duration" timestamp="$timestamp" name="$suite_name">
  <testsuite name="$suite_name" tests="$total_tests" failures="$total_failures" disabled="0" skipped="$total_skipped" errors="0"${slots_attr} time="$suite_duration" timestamp="$timestamp">
EOF

    # Read test results from file and write test cases
    # Format: name|duration|exit_code|total|failed|has_inline_warnings|actually_ran|output_dir|class|skipped|contaminated|batch_size|diagnosis
    # diagnosis is last and free-form (see _record_test_result) -- `read`
    # dumps all remaining fields into it uninterpreted, so it's safe even if
    # it contains '|'.
    while IFS='|' read -r name duration result _ _ has_inline_warnings actually_ran output_dir class skipped contaminated batch_size diagnosis; do
        # Escape XML special characters in test name
        local escaped_name
        escaped_name="$(_xml_escape "$name")"

        # Read timing data for this test and build properties section.
        # For a passing/may_fail parallel batch, output_dir is the whole
        # batch's shared directory (see _run_group_parallel_batch), so every
        # test in that batch reads the same timing_data.txt here -- the
        # resulting <properties> are the batch's aggregate measurement, not
        # a real per-test breakdown.
        local timing_data_file="${output_dir}/timing_data.txt"
        local properties_section=""

        # diagnosis is plain text built by _diagnose_test_result -- escape
        # it the same way escaped_name/property values are escaped, since
        # it can embed a log path and ends up inside XML attributes/text.
        local escaped_diagnosis=""
        [[ -n "${diagnosis:-}" ]] && escaped_diagnosis="$(_xml_escape "$diagnosis")"

        # batch_size > 1 means <duration> (a.k.a "time" below), as well as
        # every "*_time" property read from timing_data.txt further down,
        # aren't real per-test measurements -- they're the parallel batch's
        # shared totals divided evenly across its tests (see
        # _batch_avg_duration and the timing-property division below). Note
        # that plainly so JUnit consumers don't mistake them for isolated
        # measurements; the batch's own real totals are reported separately
        # at the group level.
        local batch_note_section=""
        if [[ "${batch_size:-1}" -gt 1 ]]; then
            batch_note_section="
      <system-out>Note: time and *_time properties are divided averages across ${batch_size} tests in this parallel batch (batch totals split evenly), not individually measured values</system-out>"
        fi

        # Check if we have timing data or inline warnings or zero tests warning
        if [[ -f "$timing_data_file" ]] || [[ "${has_inline_warnings:-0}" == "1" ]] || [[ "${actually_ran:-1}" == "0" ]]; then
            properties_section="
      <properties>"

            # Add inline warning property if present
            if [[ "${has_inline_warnings:-0}" == "1" ]]; then
                properties_section="${properties_section}
        <property name=\"warning\" value=\"cannot inline some calls\" />"
            fi

            # Add timing data properties
            if [[ -f "$timing_data_file" ]]; then
                while IFS='=' read -r key value; do
                    # Skip empty lines and comments
                    [[ -z "$key" || "$key" =~ ^[[:space:]]*# ]] && continue
                    # In a parallel batch the slot count belongs to the whole
                    # batch, not to this test -- it's reported once on
                    # <testsuite> instead (see the header above). A serially
                    # run test had its own projection, so it keeps its own.
                    [[ "$key" == "number_of_slots" && "${batch_size:-1}" -gt 1 ]] && continue

                    # timing_data.txt is per-batch, not per-test (see the
                    # comment on timing_data_file above), so a "*_time"
                    # property here is the batch's shared measurement --
                    # divide it the same way _batch_avg_duration divides the
                    # testcase's own "time" attribute. Any other non-"_time"
                    # key is left as-is.
                    if [[ "$key" == *_time && "${batch_size:-1}" -gt 1 ]]; then
                        value=$(awk -v v="$value" -v n="$batch_size" 'BEGIN { printf "%.3f", v / n }')
                    fi

                    # Escape XML special characters in value
                    local escaped_value
                    escaped_value="$(_xml_escape "$value")"
                    properties_section="${properties_section}
        <property name=\"${key}\" value=\"${escaped_value}\" />"
                done < "$timing_data_file"
            fi

            properties_section="${properties_section}
      </properties>"
        fi

        if [[ "${actually_ran:-1}" == "0" && "$result" == "0" ]]; then
            # gtest filter matched nothing and exited clean -- never actually
            # ran, so it's neither a pass nor a failure. (When actually_ran
            # is 0 *and* result is non-zero, the harness itself didn't
            # complete -- e.g. a handoff run crashed before its test binary
            # could start -- and that's a real failure, handled by the
            # passed/tolerated/failed branches below instead.)
            cat >> "$xml_file" <<EOF
    <testcase name="$escaped_name" status="run" result="skipped" time="$duration" timestamp="$timestamp" classname="$suite_name">${properties_section}
      <skipped message="Test did not actually execute" />${batch_note_section}
    </testcase>
EOF
        elif [[ "${skipped:-0}" == "1" ]]; then
            # GTEST_SKIP() -- the test ran but never reached OK/FAILED, so
            # it's neither a pass nor a failure either.
            cat >> "$xml_file" <<EOF
    <testcase name="$escaped_name" status="run" result="skipped" time="$duration" timestamp="$timestamp" classname="$suite_name">${properties_section}
      <skipped message="Test was skipped (GTEST_SKIP)" />${batch_note_section}
    </testcase>
EOF
        elif [[ "$result" == "0" ]]; then
            # Test passed. A pass on a failing/hanging-declared test is
            # itself noteworthy (it's expected to fail/hang), so call it out
            # rather than silently reporting a plain green testcase.
            local system_out_section=""
            if [[ "$class" == "failing" || "$class" == "hanging" ]]; then
                system_out_section="
      <system-out>Note: unexpectedly passed (declared '$class' -- consider promoting it)</system-out>"
            fi
            if [[ "${contaminated:-0}" == "1" ]]; then
                system_out_section="${system_out_section}
      <system-out>Note: contaminated -- the batch crashed before completing; this result may not be reliable</system-out>"
            fi
            cat >> "$xml_file" <<EOF
    <testcase name="$escaped_name" status="run" result="completed" time="$duration" timestamp="$timestamp" classname="$suite_name">${properties_section}${system_out_section}${batch_note_section}
    </testcase>
EOF
        elif [[ "$class" != "passing" && "$cfg_skip_known_failures" == true ]]; then
            # Failed, but tolerated (may_fail/failing/hanging) and
            # --skip-known-failures was passed -- skipped, not failed.
            # Without that flag, a failure here falls through to the
            # <failure> branch below instead (see cfg_skip_known_failures).
            local tolerated_message="Test failed but is declared '$class' -- not counted as a failure"
            [[ "${contaminated:-0}" == "1" ]] && tolerated_message="${tolerated_message} (contaminated: batch crashed before completing)"
            [[ -n "$escaped_diagnosis" ]] && tolerated_message="${tolerated_message}. ${escaped_diagnosis}"
            cat >> "$xml_file" <<EOF
    <testcase name="$escaped_name" status="run" result="skipped" time="$duration" timestamp="$timestamp" classname="$suite_name">${properties_section}
      <skipped message="$tolerated_message" />${batch_note_section}
    </testcase>
EOF
        else
            # Test failed. diagnosis (see _diagnose_test_result) explains
            # *why* when we could determine more than the bare exit code --
            # e.g. which of training/handoff actually failed, a timeout, or
            # a batch-level crash (contaminated) -- falling back to a plain
            # exit-code message when there's nothing more specific to say.
            # A may_fail/failing/hanging test lands here (instead of the
            # tolerated <skipped> branch above) whenever
            # --skip-known-failures was NOT passed -- its failure still
            # doesn't count against the suite's own pass/fail verdict, but
            # is reported here as a genuine JUnit <failure> regardless.
            local failure_message="Test group failed"
            local failure_body="Test group '$escaped_name' failed with exit code $result"
            if [[ -n "$escaped_diagnosis" ]]; then
                failure_body="$escaped_diagnosis"
            fi
            if [[ "$class" != "passing" ]]; then
                failure_message="Test group failed (declared '$class')"
                failure_body="${failure_body} -- declared '$class'; reported as a failure because --skip-known-failures was not set (this test's failure still isn't counted against the suite's own pass/fail verdict)"
            fi
            if [[ "${contaminated:-0}" == "1" ]]; then
                failure_message="${failure_message} (contaminated)"
            fi
            cat >> "$xml_file" <<EOF
    <testcase name="$escaped_name" status="run" result="failed" time="$duration" timestamp="$timestamp" classname="$suite_name">${properties_section}
      <failure message="$failure_message" type="test_failure">
        $failure_body
      </failure>${batch_note_section}
    </testcase>
EOF
        fi
    done < <(sort -t'|' -k1,1 "$results_file")

    # Write XML footer
    cat >> "$xml_file" <<EOF
  </testsuite>
</testsuites>
EOF

    log_info "JUnit XML report generated: $xml_file"
}

# Convert JUnit XML to CSV format
generate_csv_from_xml() {
    local suite_name="$1"
    local xml_file="${TEST_RESULTS_DIR}/${suite_name}_results.xml"
    local csv_file="${TEST_RESULTS_DIR}/${suite_name}_results.csv"

    if [[ ! -f "$xml_file" ]]; then
        log_warn "XML file not found: $xml_file, skipping CSV generation"
        return 0
    fi

    # Use Python for reliable XML parsing
    if command -v python3 >/dev/null 2>&1; then
        python3 <<EOF
import xml.etree.ElementTree as ET
import csv
import sys

try:
    tree = ET.parse("$xml_file")
    root = tree.getroot()

    with open("$csv_file", 'w', newline='') as csvfile:
        fieldnames = [
            'name', 'status', 'result', 'time', 'timestamp', 'classname',
            'nextsystemd_startup_time', 'ir_extraction_time', 'optimizer_time',
            'projection_time', 'handoff_time', 'system_shutdown_time',
            'number_of_slots', 'failure_message'
        ]
        writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
        writer.writeheader()

        for testsuite in root.findall('.//testsuite'):
            for testcase in testsuite.findall('.//testcase'):
                # Timing/slot values are <property> children, not testcase
                # attributes. number_of_slots is absent (left empty) for a
                # test from a parallel batch -- see generate_junit_xml.
                props = {p.get('name'): p.get('value', '')
                         for p in testcase.findall('./properties/property')}
                row = {
                    'name': testcase.get('name', ''),
                    'status': testcase.get('status', ''),
                    'result': testcase.get('result', ''),
                    'time': testcase.get('time', ''),
                    'timestamp': testcase.get('timestamp', ''),
                    'classname': testcase.get('classname', ''),
                    'nextsystemd_startup_time': props.get('nextsystemd_startup_time', ''),
                    'ir_extraction_time': props.get('ir_extraction_time', ''),
                    'optimizer_time': props.get('optimizer_time', ''),
                    'projection_time': props.get('projection_time', ''),
                    'handoff_time': props.get('handoff_time', ''),
                    'system_shutdown_time': props.get('system_shutdown_time', ''),
                    'number_of_slots': props.get('number_of_slots', ''),
                    'failure_message': ''
                }

                # Extract failure message if present
                failure = testcase.find('failure')
                if failure is not None:
                    row['failure_message'] = failure.get('message', '')

                writer.writerow(row)
except Exception as e:
    print(f"Error converting XML to CSV: {e}", file=sys.stderr)
    sys.exit(1)
EOF
        log_info "CSV report generated: $csv_file"
    else
        log_warn "Python3 not available, skipping CSV generation"
    fi
}

# Print execution summary for all tests (terminal + log file).
# Usage: print_summary <suite> <total_groups> <failed_groups> <formatted_duration> <suite_total_tests> <suite_failed_tests>
print_summary() {
    local suite="$1"
    local total_groups="$2"
    local failed_groups="$3"
    local formatted_duration="$4"
    local suite_total_tests="$5"
    local suite_failed_tests="$6"

    local summary_log_file="${TEST_RESULTS_DIR}/${suite}_summary.log"

    # Print comprehensive suite summary (both to terminal and log file)
    # Redirect stderr to stdout to capture log_error output as well
    {
        section_separator "Suite Summary: $suite"
        echo ""
        echo "Suite Test Summary:"
        echo "==================="
        echo "Total test groups: $total_groups"
        echo "Failed test groups: $failed_groups"
        echo "Total execution time: $formatted_duration"
        echo ""
        echo "Aggregated Test Results:"
        echo "Total individual tests: $suite_total_tests"
        echo "Failed individual tests: $suite_failed_tests"

        if [[ $suite_total_tests -gt 0 ]]; then
            local success_rate=$(( (suite_total_tests - suite_failed_tests) * 100 / suite_total_tests ))
            echo "Success rate: ${success_rate}%"
        fi
        echo ""

        # List every group with its execution time and outcome: fully
        # clean, tolerated (may_fail/failing) event(s) only, a
        # passing-class test actually failed.
        echo "Groups:"
        echo "-------"
        while IFS='|' read -r name duration had_failure had_tolerated slots serial_slots; do
            local group_duration_int
            local group_duration_formatted
            local group_status_icon="✅"
            local slots_info=""

            group_duration_int="${duration%.*}"
            group_duration_formatted="$(format_duration "${group_duration_int:-0}")"

            if [[ "$had_failure" == true ]]; then
                group_status_icon="❌"
            elif [[ "$had_tolerated" == true ]]; then
                group_status_icon="⚠️ "
            fi

            # Serially run groups also show the plain per-test sum their slot
            # count was reconstructed from (kernels shared between tests are
            # projected once per test there, but only once in a batch).
            if [[ -n "${slots:-}" ]]; then
                slots_info=" — slots: ${slots}"
                [[ -n "${serial_slots:-}" ]] && slots_info="${slots_info} (serial: ${serial_slots} projected across tests)"
            fi

            echo "  $group_status_icon $name (${group_duration_formatted})${slots_info}"
        done < "$GROUP_RESULTS_FILE"
        echo ""

        # List every individual test with its execution time and any warnings
        echo "Tests:"
        echo "------"
        while IFS='|' read -r name duration result _ _ has_inline_warnings actually_ran output_dir class skipped contaminated batch_size diagnosis; do
            # Convert duration to integer (remove any decimal part)
            local duration_int
            local test_duration_formatted
            local status_icon=""
            local warning_text=""
            local class_tag=""

            duration_int="${duration%.*}"
            test_duration_formatted="$(format_duration "${duration_int:-0}")"

            # A test run on its own (serial group, or a serial re-run) had
            # its own projection, so show how many slots it finished. Not for
            # a parallel batch's tests (the batch's slots are on the group
            # line), nor when projection never started (host-only groups, or
            # a run that died before reaching it).
            if [[ "${batch_size:-1}" -le 1 ]]; then
                local test_log
                test_log=$(_nextsystemd_log_path "$output_dir")
                if [[ -f "$test_log" ]] && grep -q 'Starting projection for ' "$test_log" 2>/dev/null; then
                    local test_slots
                    test_slots=$(_finished_slots "$test_log")
                    local slots_word="slots"
                    [[ "$test_slots" -eq 1 ]] && slots_word="slot"
                    test_duration_formatted="${test_duration_formatted}, ${test_slots} ${slots_word}"
                fi
            fi

            if [[ "${skipped:-0}" == "1" ]]; then
                status_icon="⏭️ "
                warning_text="${warning_text} skipped (GTEST_SKIP)"
            elif [[ "$result" == "0" ]]; then
                if [[ "$class" == "failing" || "$class" == "hanging" ]]; then
                    status_icon="👀 "
                    warning_text="${warning_text} unexpectedly passed"
                elif [[ "$class" == "may_fail" ]]; then
                    status_icon="☑️"
                else
                    status_icon="✅"
                fi
            elif [[ "$class" != "passing" ]]; then
                # Tolerated failure -- doesn't count against the suite.
                status_icon="⚠️ "
            else
                status_icon="❌"
            fi

            # Tag the test with its class when it's not the (default) passing one
            [[ "$class" != "passing" ]] && class_tag=" (${class})"

            # Add inline warning indicator if present
            if [[ "${has_inline_warnings:-0}" == "1" ]]; then
                warning_text="${warning_text} 🚨  cannot inline some calls"
            fi

            # Add did-not-run warning indicator if present. A non-zero
            # result alongside actually_ran==0 means the harness itself
            # didn't complete (handled as a real failure above via
            # status_icon/class), not a benign "filter never matched" skip.
            if [[ "${actually_ran:-1}" == "0" && "$result" == "0" ]]; then
                warning_text="${warning_text} 🚨  test did not actually get executed"
            fi

            # Contaminated -- this verdict rode along with a parallel batch
            # that crashed before completing, rather than an isolated run.
            if [[ "${contaminated:-0}" == "1" ]]; then
                warning_text="${warning_text} ☣️  contaminated (batch crashed before completion)"
            fi

            # diagnosis (see _diagnose_test_result) explains *why* a failure
            # happened -- e.g. which of training/handoff actually failed, or
            # a timeout -- when there's more to say than the bare verdict.
            [[ -n "${diagnosis:-}" ]] && warning_text="${warning_text} — ${diagnosis}"

            # batch_size > 1 (see _batch_avg_duration) means this isn't a
            # real per-test measurement -- it's the parallel batch's total
            # time divided evenly across its tests. The batch/group's own
            # real total is still reported as-is in the Groups: section above.
            if [[ "${batch_size:-1}" -gt 1 ]]; then
                warning_text="${warning_text} ⚖️"
            fi

            echo "  $status_icon $name${class_tag} (${test_duration_formatted})${warning_text}"
        done < "$RESULTS_FILE"
        echo ""

        if [[ ${#fom_warnings[@]} -gt 0 ]]; then
            echo "FOM Warnings:"
            echo "-------------"
            local fom_warning
            for fom_warning in "${fom_warnings[@]}"; do
                echo "  🚩  $fom_warning"
            done
            echo ""
        else
            echo "No FOM mismatches occurred"
            echo ""
        fi
    } 2>&1 | tee -a "$summary_log_file"

    # Final status (also append to log file)
    {
        if [[ $failed_groups -eq 0 && $suite_failed_tests -eq 0 ]]; then
            log_success "All test groups and individual tests in suite '$suite' completed successfully"
        elif [[ $failed_groups -eq 0 ]]; then
            log_warn "All test groups completed, but $suite_failed_tests individual test(s) failed"
        else
            log_error "$failed_groups test group(s) failed in suite '$suite'"
        fi
    } 2>&1 | tee -a "$summary_log_file"

}

# Main function
main() {
    # Check for help first
    if [[ $# -gt 0 && ("$1" == "-h" || "$1" == "--help") ]]; then
        print_usage
        exit 0
    fi

    # Parse arguments
    parse_args "$@"

    # Setup Python virtual environment (needed for merge_runtime_conf.py)
    setup_python_venv

    # Validate dependencies
    validate_dependencies

    TEST_RESULTS_DIR="${cfg_output_dir:-$KOKKOS_ROOT/core/unit_test/nextsilicon/test_results}"
    mkdir -p "$TEST_RESULTS_DIR"

    RESULTS_FILE=$(mktemp)
    GROUP_RESULTS_FILE=$(mktemp)
    trap 'rm -f "$RESULTS_FILE" "$GROUP_RESULTS_FILE"' EXIT

    # Individual-test counters: _run_group_parallel_batch/_run_group_serially
    # accumulate into these directly (a whole batch's worth at once on a
    # successful parallel batch, one test at a time otherwise), already
    # excluding may_fail/failing tests' tolerated failures from the count.
    local suite_total_tests=0
    local suite_failed_tests=0

    local suite_start_time
    suite_start_time=$(date +%s)

    # Run the test suite: every group if no --group was specified, otherwise
    # every --group given
    local overall_status=0
    local total_groups=0
    local failed_groups=0
    local group
    while IFS= read -r group; do
        [[ -z "$group" ]] && continue
        total_groups=$((total_groups + 1))
        if ! run_test_group "$cfg_suite" "$group"; then
            overall_status=1
            failed_groups=$((failed_groups + 1))
        fi
    done < <(load_suite_groups "$cfg_suite")

    local suite_end_time
    local suite_duration
    local formatted_duration
    suite_end_time="$(date +%s)"
    suite_duration="$((suite_end_time - suite_start_time))"
    formatted_duration="$(format_duration "$suite_duration")"

    generate_junit_xml "$cfg_suite" "$suite_duration" "$suite_total_tests" "$suite_failed_tests" "$RESULTS_FILE"
    generate_csv_from_xml "$cfg_suite"
    print_summary "$cfg_suite" "$total_groups" "$failed_groups" "$formatted_duration" \
        "$suite_total_tests" "$suite_failed_tests"

    log_info "Suite '$cfg_suite' finished in $formatted_duration: $((total_groups - failed_groups))/$total_groups group(s) passed"

    exit "$overall_status"
}

# Run main if script is executed directly
if [[ "${BASH_SOURCE[0]}" == "${0}" ]]; then
    main "$@"
fi
