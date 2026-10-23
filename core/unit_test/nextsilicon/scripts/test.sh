#!/usr/bin/env bash

# Strict mode: exit on error, unset var usage, and pipeline failure
set -euo pipefail
IFS=$'\n\t'

SCRIPTS_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
KOKKOS_ROOT="$(cd "$SCRIPTS_DIR/../../../../" && pwd)"
NEXTQA_RUNNER="$SCRIPTS_DIR/nextqa_runner.sh"
TEST_SUITES_CONFIG="$SCRIPTS_DIR/test_suites.json"
# Per-test kernel baseline of handoff tests: {"<test>": {"slots": N,
# "kernels": ["<hash> <description>", ...]}}, written by --record-slots.
SLOTS_CONFIG="$SCRIPTS_DIR/slots.json"
REQUIREMENTS_FILE="$(cd "$SCRIPTS_DIR/.." && pwd)/requirements.txt"
VENV_DIR="$KOKKOS_ROOT/kokkos-venv"

# Maps the currently-loaded group's test names to "may_fail"/"failing"/
# "hanging" (populated by load_group(); absent from the map == "passing").
declare -A group_test_class=()
# Maps the currently-loaded group's test names to their "comment" (tests
# listed as {"<name>": {"comment": "..."}}; see load_group()).
declare -A group_test_comment=()

# Fields of a RESULTS_FILE row, one per test (see _record_test_result).
# diagnosis is free-form and may contain '|', so it must stay last: `read`
# puts all remaining input into the last variable.
# slot_note warns of kernels slots.json doesn't list (see _extra_kernels);
# details is the file with the failure's details for the JUnit report (see
# _failure_details), or empty.
RESULT_FIELDS=(name duration result has_inline_warnings actually_ran output_dir class skipped contaminated batch_size slot_note details diagnosis)

# jq: the test names of a "tests" class, a list of names or a map of them to
# {"comment": "..."}.
JQ_TEST_NAMES='def names: if type == "object" then keys_unsorted[] else .[]? end;'
# The classes a group runs ("skipped" tests never run).
JQ_RUN_CLASSES='(.passing, .may_fail, .failing, .hanging)'

# Sum of the groups' slot counts, for the JUnit <testsuite> element.
suite_number_of_slots=""

# Kernel hashes of the run in slot_fingerprints_dir (see
# _cache_slot_hashes), "?" without a usable IR dump.
slot_fingerprints_dir=""
slot_fingerprints=""
# Diagnosis of a test failed for missing kernels, for _record_test_result.
missing_kernels_diagnosis=""
# Warning about a passed test's kernels slots.json doesn't list, for
# _record_test_result.
extra_kernels_note=""
# The "<hash> <description>" lines of those missing or extra kernels, for the
# report (see _record_test_result).
slot_kernel_list=""

# Source logging utilities
# shellcheck disable=SC1091
source "$SCRIPTS_DIR/log_utils.sh"
# shellcheck disable=SC2034
LOG_COMPONENT="TEST-SUITE"

# ============================================================
# TOP-LEVEL TEST SUITE RUNNER
# ============================================================
# Runs a suite of test_suites.json via nextqa_runner.sh; the entry point
# for CI and manual runs.
#
# Flow: main -> run_test_group per group -> passing and may_fail tests in one
# parallel batch each (_run_group_parallel_batch; a failed batch is re-run
# serially, or read from its logs with "repeat_serially": false), failing
# and hanging tests one at a time (_run_group_serially). Every test's outcome
# goes through _evaluate_test -> _account_test_outcome -> _record_test_result,
# which appends a RESULTS_FILE row; generate_reports and print_summary turn
# those rows into the XML/CSV reports and the summary.
#
# A group's run state (group_real_failure, group_tolerated_event, its slot
# counting files and counters) lives in run_test_group's locals, which the
# functions it calls update (dynamic scoping).

# Print script usage
print_usage() {
    cat <<'EOF'
Usage: ./test.sh --suite <suite_name> | --test <test_name>

Runs predefined test suites via nextqa_runner.sh.

OPTIONS:
    -s, --suite <suite_name>    Run a specific test suite (nightly, pre_merge, smoke...)
    -g, --group <group_name>    Only run a specific test group(s) within a test suite
    -t, --test <test_name>      Only run this test (repeatable), in every group of
                                 the suite that runs it; without --suite, the suite
                                 is the one that runs it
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
    --record-slots              Record each serially run, passed handoff test's
                                 projected kernels in slots.json instead of
                                 checking them against it (use with --serialize)
    -h, --help                  Show this help and exit

EXAMPLES:
    ./test.sh --suite nightly01
    ./test.sh --suite pre_merge --no-device
    ./test.sh --test view_shmem_size_on_device
    ./test.sh --suite smoke --no-handoff
    ./test.sh --suite nightly01 --only-may-fail --only-failing

EXIT CODES:
    0   Success (all tests in suite passed)
    1   Failure (any test in suite failed)
    2   CLI usage error
    3   Suite, group or test not found
    4   Configuration file not found
    5   nextqa_runner.sh not found
EOF
}

# Parses CLI arguments into global cfg_* variables.
parse_args() {
    local short_opts="s:g:t:qo:h"
    local long_opts="suite:,group:,test:,quiet,output-dir:,telemless,serialize,never-repeat-serially,no-handoff,no-device,no-systemd,save-state,load-state,only-passing,only-may-fail,only-failing,only-hanging,skip-known-failures,record-slots,help"
    local parsed

    if ! parsed=$(getopt --options "$short_opts" --longoptions "$long_opts" --name "$(basename "$0")" -- "$@"); then
        print_usage
        exit 2
    fi
    eval set -- "$parsed"

    cfg_suite=""
    cfg_group=""
    cfg_tests=""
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
    cfg_record_slots=false

    while true; do
        case "$1" in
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
            -t|--test)
                cfg_tests="${cfg_tests}${cfg_tests:+$'\n'}$2"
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
            --record-slots)
                cfg_record_slots=true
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

    if [[ -z "$cfg_suite" && -z "$cfg_tests" ]]; then
        log_error "--suite or --test is required"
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

    # "tests": {"passing", "may_fail", "failing", "hanging"}, each optional,
    # a list of test names or a map of them to {"comment": "..."}. Only a
    # passing test's failure counts against the suite; failing (xfail) and
    # hanging tests always run serially, hanging ones under the e2e timeout.
    group_tests_passing=$(jq -r "$JQ_TEST_NAMES"' .tests.passing // [] | names' <<< "$group_json")
    group_tests_may_fail=$(jq -r "$JQ_TEST_NAMES"' .tests.may_fail // [] | names' <<< "$group_json")
    group_tests_failing=$(jq -r "$JQ_TEST_NAMES"' .tests.failing // [] | names' <<< "$group_json")
    group_tests_hanging=$(jq -r "$JQ_TEST_NAMES"' .tests.hanging // [] | names' <<< "$group_json")
    group_tests_skipped=$(jq -r "$JQ_TEST_NAMES"' .tests.skipped // [] | names' <<< "$group_json")
    group_test_comment=()
    local name comment
    while IFS=$'\t' read -r name comment; do
        [[ -n "$name" ]] && group_test_comment["$name"]="$comment"
    done < <(jq -r '.tests // {} | .[] | objects | to_entries[]
                    | select(.value | type == "object" and has("comment"))
                    | "\(.key)\t\(.value.comment | gsub("[\t\n|]"; " "))"' <<< "$group_json")
    group_tests=$(jq -r "$JQ_TEST_NAMES"' .tests | '"$JQ_RUN_CLASSES"' // [] | names' <<< "$group_json")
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
    # "repeat_serially": false reads a failed batch's results from its own
    # GoogleTest output instead of re-running it serially.
    group_repeat_serially=$(jq -r 'if has("repeat_serially") then .repeat_serially else true end' <<< "$group_json")

    # Per-test timeout budgets in seconds, "timeout": {"e2e", "overhead",
    # "handoff"}: a call covering N tests gets N*e2e+overhead for the whole
    # call and N*handoff for the handoff run (see _group_call_timeouts).
    group_timeout_e2e=$(jq -r '.timeout.e2e // 900' <<< "$group_json")
    group_timeout_overhead=$(jq -r '.timeout.overhead // 60' <<< "$group_json")
    group_timeout_handoff=$(jq -r '.timeout.handoff // 360' <<< "$group_json")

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

# A parallel batch has only its total duration; its tests are each reported
# with an even share of it (rounded to the nearest second).
# Usage: _batch_avg_duration <total_duration> <test_count> ; echoes integer seconds
_batch_avg_duration() {
    local total="$1"
    local count="$2"
    [[ "$count" -gt 0 ]] || { echo "$total"; return; }
    echo $(( (total + count / 2) / count ))
}

# Path of the nextsystemd log a run writes, with hw_setup.sh's suffix for
# --save-state/--load-state runs.
# Usage: _nextsystemd_log_path <output_dir>
_nextsystemd_log_path() {
    local output_dir="$1"
    local suffix=".log"
    [[ "$cfg_save_state" == true ]] && suffix="_no_hw.log"
    [[ "$cfg_load_state" == true ]] && suffix="_load_state.log"
    echo "${output_dir}/nextsystemd${suffix}"
}

# Prints the projection lines of the log's last projection round. Slots that
# fail to converge make the orchestrator recompile and project again with
# the same slot names; only the last round is applied.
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

# Prints one key per slot that finished projection in the last round: the
# debug names (with ":L:C") of its mills, joined by " + ", from the
#   [slot_N] Projecting mill i/K - Mill <func>_<bbg> (<name>) (<cg split>) with a total of B BBGs
# lines.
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

# Like _slot_keys, but keyed by the mangled name of each mill's kernel, so
# template instances sharing a debug name stay distinct. The --dump-ir
# device_module_*.mlir's ns.handoff functions are matched in order onto a
# round's mills sorted by func_idx; consecutive mills with the same parent
# name but a new ":L:C" or ".schedule_region.N" suffix belong to one
# function (e.g. a scan's two loops). A mill's key is "<mangled>|<rank>",
# its suffix's rank among its function's mills (by line, or region number),
# so moving the backend code doesn't change it.
# Rounds are matched one after another, dropping the handoff functions of
# each round's non-converged slots. Returns 1, printing nothing, if there's
# no dump or the mills don't line up with the handoff functions. With
# with_names=true, each key is followed by a tab and its slot's first mill's
# debug name.
# Usage: _slot_keys_mangled <nextsystemd_log> <dump_ir_dir> [with_names]
_slot_keys_mangled() {
    local log="$1"
    local dump_dir="$2"
    local with_names="${3:-false}"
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
    { grep -v '^M' <<< "$events"; grep '^M' <<< "$events" | sort -t$'\t' -k2,2n -k3,3n; } | awk -F'\t' -v handoff="$handoff_funcs" -v with_names="$with_names" '
        # Checks round cur lined up, then drops its non-converged slots
        # handoff functions so the next round matches what is left. Handoff
        # functions past the last mill group (e.g. nextblas library routines
        # that never became mills) are kept as they are.
        function close_round(   i, j, n, s, kept, nk, drop) {
            if (g > nh) bad = 1
            nk = 0
            for (i = 1; i <= nh; i++) {
                drop = 0
                if (i <= g) {
                    n = split(gslots[i], s, " ")
                    for (j = 1; j <= n; j++) if ((cur SUBSEP s[j]) in failed) drop = 1
                }
                if (!drop) kept[++nk] = h[i]
            }
            delete h; for (i = 1; i <= nk; i++) h[i] = kept[i]; nh = nk
            delete gslots; delete seen; delete checked; g = 0; prev_parent = ""
        }
        # Orders two ":L:C" or ".schedule_region.N" suffixes
        function suffix_before(a, b,   x, y) {
            numbers(a, x); numbers(b, y)
            return (x[1] != y[1]) ? (x[1] < y[1]) : (x[2] < y[2])
        }
        function numbers(s, out,   k) {
            delete out; out[1] = out[2] = 0; k = 0
            while (match(s, /[0-9]+/)) { out[++k] = substr(s, RSTART, RLENGTH) + 0; s = substr(s, RSTART + RLENGTH) }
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
            # Sanity check of the in-order match: the kernel kind in the debug
            # name must also appear in the mangled name it was matched to.
            if (!(g in checked)) {
                checked[g] = 1
                if (match(name, /(ParallelFor|ParallelScanNextSilicon|NextSiliconParallelReduceImpl)</) &&
                    index(h[g], substr(name, RSTART, RLENGTH - 1)) == 0) bad = 1
            }
            gslots[g] = gslots[g] " " slot
            if (cur == rounds) {
                nm[slot]++; mg[slot, nm[slot]] = g; mlc[slot, nm[slot]] = lc
                if (!((g SUBSEP lc) in suffixes)) { suffixes[g SUBSEP lc] = 1; gsfx[g] = gsfx[g] SUBSEP lc }
                if (!(slot in first_name)) first_name[slot] = name
            }
        }
        END {
            if (cur == 0 || cur != rounds) exit 0    # last round projected nothing
            if (g > nh || bad) exit 1
            # The rank of each mill among the suffixes of its function
            for (gi in gsfx) {
                n = split(substr(gsfx[gi], 2), sf, SUBSEP)
                for (i = 1; i <= n; i++) {
                    r = 1
                    for (j = 1; j <= n; j++) if (j != i && suffix_before(sf[j], sf[i])) r++
                    rank[gi SUBSEP sf[i]] = r
                }
            }
            for (s in nm)
                for (i = 1; i <= nm[s]; i++) {
                    k = h[mg[s, i]] "|" rank[mg[s, i] SUBSEP mlc[s, i]]
                    key[s] = (s in key) ? key[s] " + " k : k
                }
            for (d in done) {
                split(d, p, SUBSEP)
                if (p[1] != rounds) continue
                print ((p[2] in key) ? key[p[2]] : "<unnamed " p[2] ">") (with_names == "true" ? "\t" first_name[p[2]] : "")
            }
        }'
}

# Prints one fingerprint per slot of the run that finished projection,
#   <8 hex of the SHA-1 of its _slot_keys_mangled key> <description>
# sorted. The description says what the kernel runs (see
# kernel_descriptions.py), e.g. "ParallelFor MDRange TestLocalDeepCopy.hpp:433"
# or "ParallelReduce TestAtomicOperations.hpp:390 [AddAtomicTest, float]",
# telling apart kernels of the run that would otherwise read the same.
# With hashes_only=true, just the hashes, without describing the kernels.
# Returns 1 without a usable IR dump (see _slot_keys_mangled).
# Usage: _slot_fingerprints <run_output_dir> [hashes_only]
_slot_fingerprints() {
    local output_dir="$1" hashes_only="${2:-false}"
    local lines key desc
    lines=$(_slot_keys_mangled "$(_nextsystemd_log_path "$output_dir")" "$output_dir/dump_ir" true) || return 1
    [[ -n "$lines" ]] || return 0
    local described=""
    # Without the descriptions (no python3), the hashes still do
    [[ "$hashes_only" == true ]] || described=$(python3 "$SCRIPTS_DIR/kernel_descriptions.py" <<< "$lines") || described=""
    if [[ -n "$described" ]]; then echo "$described"; else cut -f1 <<< "$lines"; fi |
    while IFS=$'\t' read -r key desc; do
        [[ -z "$key" ]] && continue
        printf '%s%s\n' "$(printf '%s' "$key" | sha1sum | cut -c1-8)" "${desc:+ $desc}"
    done | sort -u
}

# Prints the fingerprints (see _slot_fingerprints) slots.json lists for the
# test that its run in <output_dir> didn't project, e.g. a kernel run on the
# host because a parallel batch dropped it. Prints nothing when there's
# nothing to check: not a handoff group, no slots.json entry for the test,
# or no usable IR dump. The run's fingerprints are computed once for all of
# a batch's tests.
# Usage: _missing_kernels <test_name> <output_dir>
_missing_kernels() {
    local test_name="$1"
    local output_dir="$2"
    [[ "$group_handoff" == true && "$cfg_no_device" != true && "$cfg_record_slots" != true && -f "$SLOTS_CONFIG" ]] || return 0
    local expected
    expected=$(jq -r --arg t "$test_name" '.[$t].kernels[]?' "$SLOTS_CONFIG")
    [[ -n "$expected" ]] || return 0
    _cache_slot_hashes "$output_dir"
    [[ "$slot_fingerprints" != "?" ]] || return 0
    awk 'NR == FNR { have[$1] = 1; next } !($1 in have)' <(echo "$slot_fingerprints") <(echo "$expected")
}

# Prints the fingerprints of the kernels the run in <output_dir> projected
# that slots.json lists for none of <test_list>'s tests: new kernels the
# baseline doesn't know about yet. Prints nothing when there's nothing to
# check (see _missing_kernels) or a test of the list has no slots.json
# entry, since its kernels would all look new.
# Usage: _extra_kernels <output_dir> <test_list>
_extra_kernels() {
    local output_dir="$1" test_list="$2"
    [[ "$group_handoff" == true && "$cfg_no_device" != true && "$cfg_record_slots" != true && -f "$SLOTS_CONFIG" ]] || return 0
    local tests_json expected
    tests_json=$(grep . <<< "$test_list" | jq -R . | jq -s .)
    expected=$(jq -r --argjson ts "$tests_json" \
        '. as $all | if all($ts[]; . as $t | $all | has($t)) then ([$ts[] as $t | $all[$t].kernels[]] | unique[]) else "-" end' "$SLOTS_CONFIG")
    [[ "$expected" != "-" ]] || return 0
    _cache_slot_hashes "$output_dir"
    [[ "$slot_fingerprints" != "?" ]] || return 0
    local extra
    extra=$(awk 'NR == FNR { have[$1] = 1; next } NF && !($1 in have)' <(echo "#"; echo "$expected") <(echo "$slot_fingerprints"))
    [[ -n "$extra" ]] || return 0
    # Only now describe the run's kernels, to say which these are
    awk 'NR == FNR { want[$1] = 1; next } $1 in want' <(echo "$extra") <(_slot_fingerprints "$output_dir")
}

# Caches the hashes of the kernels the run in <output_dir> projected (see
# _slot_fingerprints) in slot_fingerprints, "?" without a usable IR dump,
# once for all of a batch's tests.
# Usage: _cache_slot_hashes <output_dir>
_cache_slot_hashes() {
    if [[ "$slot_fingerprints_dir" != "$1" ]]; then
        slot_fingerprints_dir="$1"
        slot_fingerprints=$(_slot_fingerprints "$1" true) || slot_fingerprints="?"
    fi
    return 0
}

# The descriptions (without hashes) of the first two of some "<hash>
# <description>" kernel lines, for a one-line message; "…" if there are more.
# Usage: _kernel_descriptions <kernel_lines>
_kernel_descriptions() {
    local descriptions
    descriptions=$(cut -d' ' -f2- <<< "$1" | head -2 | paste -sd ';' | sed 's/;/, /g' | tr '|' '/')
    [[ $(grep -c . <<< "$1") -gt 2 ]] && descriptions="$descriptions, …"
    echo "$descriptions"
}

# One line on the kernels _extra_kernels found.
# Usage: _extra_kernels_note <extra_kernels>
_extra_kernels_note() {
    echo "$(grep -c . <<< "$1") kernel(s) projected that slots.json doesn't list ($(_kernel_descriptions "$1"))"
}

# Succeeds if the run in <output_dir> applied its projected system config,
# with every slot of the last projection round finished.
# Usage: _projection_completed <output_dir>
_projection_completed() {
    local dlog requested
    dlog=$(_nextsystemd_log_path "$1")
    [[ "$(_daemon_phase_reached "$dlog")" == applied ]] || return 1
    requested=$(grep -oE 'Starting projection for [0-9]+ slots' "$dlog" 2>/dev/null | tail -1 | grep -oE '[0-9]+')
    [[ -n "$requested" && "$(_finished_slots "$dlog")" -eq "$requested" ]]
}

# Writes the test's entry in slots.json from its serial run in <output_dir>:
# its slot count and kernel fingerprints (see _slot_fingerprints); <note>
# goes at the end of the log line.
# Usage: _record_test_kernels <test_name> <output_dir> [note]
_record_test_kernels() {
    local test_name="$1"
    local output_dir="$2"
    local note="${3:-}"
    local fingerprints slots tmp
    if ! fingerprints=$(_slot_fingerprints "$output_dir"); then
        log_warn "⚠️  Test '$test_name': no usable IR dump, kernels not recorded in $(basename "$SLOTS_CONFIG")"
        return 0
    fi
    slots=$(_finished_slots "$(_nextsystemd_log_path "$output_dir")")
    [[ -f "$SLOTS_CONFIG" ]] || echo '{}' > "$SLOTS_CONFIG"
    tmp=$(mktemp "$SLOTS_CONFIG.XXXXXX")
    jq --arg t "$test_name" --argjson slots "$slots" --arg k "$fingerprints" \
        '.[$t] = {slots: $slots, kernels: ($k | split("\n") | map(select(. != "")))} | to_entries | sort_by(.key) | from_entries' \
        "$SLOTS_CONFIG" > "$tmp" && cat "$tmp" > "$SLOTS_CONFIG"
    rm -f "$tmp"
    if [[ "$slots" -eq 0 ]]; then
        log_warn "⚠️  Test '$test_name' projected no kernels, recorded with 0 slots in $(basename "$SLOTS_CONFIG")"
    else
        log_info "📝 Test '$test_name': recorded $slots slot(s) in $(basename "$SLOTS_CONFIG")$note"
    fi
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

# Resets the device's application state between two serial tests. Only
# needed with --no-systemd, where nextsystemd stays up across runs (and not
# for telemless groups).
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

# Whether a GoogleTest log has the given line: "BANNER" for the end-of-run
# "[==========] N tests from M test suites ran." banner (the binary ran to
# completion), or the test's own RUN/OK/FAILED/SKIPPED line.
# Usage: _gtest_log_has <log_file> <BANNER|RUN|OK|FAILED|SKIPPED> [test_fixture test_name]
_gtest_log_has() {
    local log="$1" re
    case "$2" in
        BANNER) re='^\[==========\] [0-9]+ tests? from [0-9]+ test suites? ran\.' ;;
        RUN) re="^\\[ RUN +\\] $3\\.$4\$" ;;
        *) re="^\\[ +$2 +\\] $3\\.$4 " ;;
    esac
    [[ -f "$log" ]] && grep -Eq -- "$re" "$log" 2>/dev/null
}

# The GoogleTest logs a test of the current group appears in: test.log (the
# training run), plus test_handoff.log for a handed-off group.
# Usage: _gtest_logs <output_dir>
_gtest_logs() {
    echo "$1/test.log"
    [[ "$group_handoff" == true ]] && echo "$1/test_handoff.log"
    return 0
}

# _gtest_log_has over all ("all") or any ("any") of the test's GoogleTest
# logs (see _gtest_logs).
# Usage: _gtest_logs_have <all|any> <output_dir> <BANNER|RUN|OK|FAILED|SKIPPED> [test_fixture test_name]
_gtest_logs_have() {
    local mode="$1" output_dir="$2" log
    shift 2
    for log in $(_gtest_logs "$output_dir"); do
        if _gtest_log_has "$log" "$@"; then
            [[ "$mode" == any ]] && return 0
        else
            [[ "$mode" == all ]] && return 1
        fi
    done
    [[ "$mode" == all ]]
}

# Last value of KEY in the run's flow_status.txt (see run_flow.sh's
# record_flow_status); empty if the file or key is missing.
# Usage: _flow_status <output_dir> <key>
_flow_status() {
    local file="$1/flow_status.txt"
    [[ -f "$file" ]] || return 0
    awk -F= -v k="$2" '$1 == k { v = substr($0, length(k) + 2) } END { print v }' "$file"
}

# Exit code of a test run: flow_status.txt's KEY, else the last
# "Process returned with non-zero code: N" line of its log (runs from before
# flow_status.txt existed); empty if neither says.
# Usage: _run_exit_code <output_dir> <TRAINING_EXIT|HANDOFF_EXIT> <log_file>
_run_exit_code() {
    local code
    code=$(_flow_status "$1" "$2")
    if [[ -z "$code" && -f "$3" ]]; then
        code=$(grep -oE 'Process returned with non-zero code: [0-9]+' "$3" 2>/dev/null | tail -1 | grep -oE '[0-9]+$')
    fi
    echo "$code"
}

# Describes a process exit code: a signal by name (exit code 128+N), else
# the plain code; empty for an unknown code.
# Usage: _describe_exit_code <code>
_describe_exit_code() {
    local code="$1"
    [[ "$code" =~ ^[0-9]+$ ]] || return 0
    if ((code > 128)); then
        local sig
        sig=$(kill -l $((code - 128)) 2>/dev/null)
        echo "SIG${sig:-$((code - 128))}"
    else
        echo "exit code $code"
    fi
}

# First GoogleTest assertion failure reported for the test in a log, as
# "<file>:<line>: <first line of the message>" (just the message for an
# uncaught exception), cut to 160 characters; empty if there's none.
# Usage: _gtest_failure_detail <test_name> <test_fixture> <log_file>
_gtest_failure_detail() {
    [[ -f "$3" ]] || return 0
    awk -v run="[ RUN      ] $2.$1" '
        $0 == run { in_test = 1; next }
        in_test && /^\[ +(OK|FAILED) +\]/ { exit }
        in_test && want_msg && NF { print (loc == "" ? "" : loc ": ") $0; exit }
        in_test && /: Failure$/ {
            loc = $0; sub(/: Failure$/, "", loc); sub(/^.*\//, "", loc); want_msg = 1
            # An uncaught exception has no source location
            if (loc == "unknown file") loc = ""
        }' "$3" 2>/dev/null | cut -c1-160
}

# Describes a test GoogleTest reported as FAILED in the given phase's log:
# "Exception occurred in <phase> (<what>)" for an uncaught C++ exception,
# else "Incorrect result in <phase> (<first assertion failure>)".
# Usage: _describe_gtest_failure <phase> <test_name> <test_fixture> <log_file>
_describe_gtest_failure() {
    local detail
    detail=$(_gtest_failure_detail "$2" "$3" "$4")
    if [[ "$detail" =~ ^C\+\+\ exception\ with\ description\ \"(.*)\"\ thrown ]]; then
        echo "Exception occurred in $1 (${BASH_REMATCH[1]})"
    else
        echo "Incorrect result in $1${detail:+ ($detail)}"
    fi
}

# The test that was running when a GoogleTest binary died: the last
# "[ RUN ]" in the log without an OK/FAILED after it; empty if none.
# Usage: _gtest_crashed_test <log_file>
_gtest_crashed_test() {
    [[ -f "$1" ]] || return 0
    awk '/^\[ RUN      \] / { t = $4; next }
         /^\[ +(OK|FAILED|SKIPPED) +\] / { t = "" }
         END { print t }' "$1" 2>/dev/null
}

# The first assertion a daemon died on, from its
#   @@@@@@@@@ <path>:<line> <function> Assertion `...' failed. @@@@@@@@@
# line and the reason line that may follow it, as "<file>:<line>: <reason,
# else the assertion>", cut to 160 characters; empty if there's none.
# Usage: _daemon_assertion <nextsystemd_log>
_daemon_assertion() {
    [[ -f "$1" ]] || return 0
    awk '/^@@@@@@@@@ / {
            s = $0; sub(/^@@@@@@@@@ /, "", s); sub(/ @@@@@@@@@$/, "", s)
            if (loc == "") { loc = s; sub(/ .*$/, "", loc); sub(/^.*\//, "", loc); first = s; next }
            print loc ": " s; done = 1; exit
         }
         END { if (loc != "" && !done) { sub(/^[^ ]+ [^ ]+ /, "", first); print loc ": " first } }' "$1" 2>/dev/null | cut -c1-160
}

# Prints the reason a GTEST_SKIP() gave the test, the message lines between
# its "<file>:<line>: Skipped" and "[  SKIPPED ] <fixture>.<test>" joined into
# one; nothing if it gave none.
# Usage: _gtest_skip_reason <output_dir> <test_fixture> <test_name>
_gtest_skip_reason() {
    local output_dir="$1" id="$2.$3" log reason
    for log in $(_gtest_logs "$output_dir"); do
        [[ -f "$log" ]] || continue
        reason=$(awk -v id="$id" '
            $0 ~ /^\[ RUN +\] / && $NF == id { in_test = 1; grab = 0; r = ""; next }
            in_test && /: Skipped$/ { grab = 1; next }
            in_test && $0 ~ /^\[ +SKIPPED +\] / && $4 == id { if (r != "") { print r; exit } in_test = 0; next }
            in_test && grab { gsub(/^[ \t]+|[ \t]+$/, ""); if ($0 != "") r = (r == "") ? $0 : r " " $0 }
        ' "$log" | tr '|\t' '  ')
        [[ -n "$reason" ]] && { echo "$reason"; return 0; }
    done
    return 0
}

# How far the daemons got, from the phase markers run_flow.sh's timing
# breakdown also uses: none, ir (IR extraction started), optimizer,
# projection, or applied (projection applied; the handoff run can start).
# Usage: _daemon_phase_reached <nextsystemd_log>
_daemon_phase_reached() {
    local log="$1" phase=none
    [[ -f "$log" ]] || { echo "$phase"; return; }
    grep -q 'Started IR extraction' "$log" 2>/dev/null && phase=ir
    grep -q 'Started the DeviceCodeScheduler' "$log" 2>/dev/null && phase=optimizer
    grep -q 'Starting projection for ' "$log" 2>/dev/null && phase=projection
    grep 'Applied system config successfully' "$log" 2>/dev/null | grep -vq 'region init only' && phase=applied
    echo "$phase"
}

# The daemons' errors in a nextsystemd log, without ANSI colors: every
# [error]/[critical] line with the untimestamped lines that continue it (MLIR
# "note: called from", Python tracebacks; at most 15 each) and every "@@@"
# assertion with its stack trace, in order, each repeat of a component's
# file:line counted once ("(×N)"). A device firmware abort's "@@" notice box
# shrinks to one line under the error above it. Errors that are just
# consequences -- broken connections and daemons killed at shutdown, or
# anything after the final SIGTERM -- and ones that also show up in passing
# runs come last, under "During shutdown or known noise:".
# With mode=first, prints just the first real (not shutdown or noise) error,
# as "<file>:<line>: <message>"; with after=<regex>, only looks past the last
# line matching it.
# Usage: _daemon_errors <nextsystemd_log> [all|first] [after_regex]
_daemon_errors() {
    local log="$1" mode="${2:-all}" after="${3:-}"
    [[ -f "$log" ]] || return 0
    awk -v mode="$mode" -v after="$after" '
        function shorten(line) { return length(line) > 300 ? substr(line, 1, 300) "…" : line }
        function add_entry(kind, key, text, late) {
            if (key in seen) { count[seen[key]]++; cur = 0; return }
            n++; seen[key] = n; count[n] = 1; ekind[n] = kind; etext[n] = text; elate[n] = late; ncont[n] = 0
            cur = n
        }
        function add_cont(line) {
            if (!cur) return
            if (++ncont[cur] <= 15) cont[cur, ncont[cur]] = shorten(line)
        }
        # "<file>:<line>: <message>" of an error line past its "[time] [component] [level] "
        function short_error(rest,   loc) {
            if (match(rest, /^\[[^]]+\] /)) {
                loc = substr(rest, 2, RLENGTH - 3); rest = substr(rest, RLENGTH + 1)
            } else if (match(rest, /^[^ ]+:[0-9]+:[0-9]+: (error|warning): /)) {
                loc = substr(rest, 1, RLENGTH); rest = substr(rest, RLENGTH + 1)
                sub(/:[0-9]+: (error|warning): $/, "", loc)
            }
            sub(/^.*\//, "", loc)
            sub(/^(\[[^]]*\] ?)+: */, "", rest); sub(/^ +/, "", rest); sub(/[ :]+$/, "", rest)
            return (loc == "" ? "" : loc ": ") rest
        }
        NR == FNR {
            if ($0 ~ /SIGTERM received[,;] nextsystemd stopping/) stop = FNR
            if (after != "" && $0 ~ after) start = FNR
            next
        }
        FNR <= start { next }
        /^@@@@@@@@@ / {
            if (cur && ekind[cur] == "assert" && prev_assert) { add_cont($0); next }
            prev_assert = 1
            add_entry("assert", $0, $0, stop && FNR > stop)
            next
        }
        { prev_assert = 0 }
        /^\[[0-9][0-9][0-9][0-9]-[0-9][0-9]-[0-9][0-9] [0-9:.]+\] / {
            if (!match($0, /\] \[(error|critical)\] /)) { cur = 0; next }
            time = substr($0, 13, 12)
            head = substr($0, 1, RSTART); comp = head; sub(/^\[[^]]*\] \[/, "", comp); sub(/\].*$/, "", comp)
            level = substr($0, RSTART + 3, RLENGTH - 5)
            rest = substr($0, RSTART + RLENGTH)
            # A firmware abort notice box: the reason is the error above it
            if (rest ~ /\]: @@/) {
                if (cur && !fw_noted[cur]) { add_cont("    (device firmware abort: ECore panic, core dump follows)"); fw_noted[cur] = 1 }
                next
            }
            key = comp " " (match(rest, /^\[[^]]+\]/) ? substr(rest, 1, RLENGTH) : substr(rest, 1, 80))
            late = (stop && FNR > stop) ||
                   rest ~ /protobuf_client_endpoint|uv_helpers|influx_launcher|child_processes_mgmt/ ||
                   rest ~ /pcache_lru\.py|projection_flow_executor\.py:556|optimizer_projection_nxt009\.cpp:2158/
            add_entry("error", key, time " [" comp "] [" level "] " rest, late)
            if (mode == "first" && !late && first == "") first = short_error(rest)
            next
        }
        { add_cont($0) }
        END {
            if (mode == "first") { print first; exit }
            for (pass = 0; pass <= 1; pass++) {
                printed = 0
                for (i = 1; i <= n; i++) {
                    if (elate[i] != pass) continue
                    if (pass && !printed) print "During shutdown or known noise:"
                    printed = 1
                    print shorten(etext[i]) (count[i] > 1 ? " (×" count[i] ")" : "")
                    m = ncont[i] < 15 ? ncont[i] : 15
                    for (j = 1; j <= m; j++) print "    " cont[i, j]
                    if (ncont[i] > 15) print "    … (" ncont[i] - 15 " more lines)"
                }
            }
        }' <(sed -E 's/\x1b\[[0-9;]*m//g' "$log") <(sed -E 's/\x1b\[[0-9;]*m//g' "$log")
}

# The first real daemon error (see _daemon_errors) as "<file>:<line>:
# <message>", cut to 160 characters; empty if there's none. With
# after=<regex>, only past the last line matching it.
# Usage: _first_daemon_error <nextsystemd_log> [after_regex]
_first_daemon_error() {
    _daemon_errors "$1" first "${2:-}" | cut -c1-160
}

# A handoff run's "NEXTSILICON: fatal device memory fault." report, as
# "fatal device memory fault at <address> (access size N)"; empty if none.
# Usage: _device_memory_fault <handoff_log>
_device_memory_fault() {
    [[ -f "$1" ]] || return 0
    awk '/NEXTSILICON: fatal device memory fault/ { found = 1; next }
         found && /faulting address/ { sub(/^ *faulting address +/, ""); print "fatal device memory fault at " $0; exit }' "$1" 2>/dev/null
}

# Describes how a handoff run failed between its training and handoff run
# (IR extraction, the optimizer, projection; see _diagnose_test_result).
# Fails, printing nothing, if the daemons got the handoff run going.
# Usage: _diagnose_daemon_phase <output_dir> <timed_out:true|false>
_diagnose_daemon_phase() {
    local output_dir="$1" timed_out="$2"
    local dlog wait_result phase
    dlog=$(_nextsystemd_log_path "$output_dir")
    wait_result=$(_flow_status "$output_dir" WAIT_HANDOFF)
    if [[ "$wait_result" == "IDLE" ]] || grep -q 'No slots were provided' "$dlog" 2>/dev/null; then
        echo "No slots were provided"
        return 0
    fi
    phase=$(_daemon_phase_reached "$dlog")
    if [[ "$phase" != "applied" ]]; then
        local stage slots=""
        case "$phase" in
            none|ir) stage="IR extraction" ;;
            optimizer) stage="optimizer" ;;
            projection)
                stage="projection"
                local requested finished
                requested=$(grep -oE 'Starting projection for [0-9]+ slots' "$dlog" 2>/dev/null | tail -1 | grep -oE '[0-9]+')
                finished=$(_finished_slots "$dlog")
                [[ -n "$requested" ]] && slots=" (${finished}/${requested} slots finished)"
                ;;
        esac
        # A daemon assertion or a failed optimization/projection is a crash;
        # the reason is the assertion, else the first daemon error
        local reason
        reason=$(_daemon_assertion "$dlog")
        [[ -z "$reason" && ( "$wait_result" == "FAILED" || "$wait_result" == "ERROR" ) ]] && reason=$(_first_daemon_error "$dlog")
        if [[ "$timed_out" == true || "$wait_result" == "TIMEOUT" ]]; then
            echo "e2e timeout exceeded during ${stage}${slots}"
        elif [[ "$wait_result" == "FAILED" || "$wait_result" == "ERROR" || -n "$reason" ]]; then
            case "$stage" in
                optimizer) echo "Optimizer crashed${reason:+ ($reason)}" ;;
                projection) echo "Projection crashed${slots}${reason:+ ($reason)}" ;;
                *) echo "Crashed before optimizer${reason:+ ($reason)}" ;;
            esac
        else
            # No (or an inconclusive) flow status, e.g. a run from before
            # flow_status.txt: say where it stopped, not why.
            echo "Stopped during ${stage}${slots}"
        fi
        return 0
    fi
    return 1
}

# Describes in a sentence where and how a failed run of the test ended, for
# the JUnit failure message and the summary:
#   Incorrect result / Exception occurred / Crash / Hang in training
#   Crashed before optimizer / Optimizer crashed / Projection crashed
#   e2e timeout exceeded during IR extraction|optimizer|projection
#   No slots were provided
#   Incorrect result / Exception occurred / Crash / Hang in handoff
#   e2e timeout exceeded during handoff
#   Not executed: the gtest filter matched no test
#   Test binary not found / Run did not start
# The phase comes from the test's own GoogleTest lines in test.log and
# test_handoff.log and from the daemon phase markers in the nextsystemd log;
# crash vs. timeout between training and handoff from how run_flow.sh's wait
# for the handoff ended (flow_status.txt) and a daemon's assertion message
# in the nextsystemd log. Echoes "" when there's nothing
# more to say than the plain pass/fail verdict.
# Usage: _diagnose_test_result <test_name> <test_fixture> <output_dir> <timed_out:true|false>
_diagnose_test_result() {
    local test_name="$1"
    local test_fixture="$2"
    local output_dir="$3"
    local timed_out="$4"
    local training_log="${output_dir}/test.log"
    local handoff_log="${output_dir}/test_handoff.log"
    local exit_desc crashed

    if [[ -n "${group_missing_binary:-}" ]]; then
        echo "Test binary not found: $group_missing_binary"
        return
    fi
    if [[ ! -f "$training_log" ]]; then
        if [[ "$timed_out" == true ]]; then
            echo "e2e timeout exceeded before training started"
        else
            echo "Run did not start (no test.log; see the runner output)"
        fi
        return
    fi

    # Training run
    if _gtest_log_has "$training_log" FAILED "$test_fixture" "$test_name"; then
        _describe_gtest_failure training "$test_name" "$test_fixture" "$training_log"
        return
    fi
    if _gtest_log_has "$training_log" BANNER && ! _gtest_log_has "$training_log" RUN "$test_fixture" "$test_name"; then
        echo "Not executed: the gtest filter matched no test"
        return
    fi
    if ! _gtest_log_has "$training_log" BANNER; then
        if [[ "$timed_out" == true ]]; then
            echo "Hang in training (e2e timeout exceeded)"
            return
        fi
        exit_desc=$(_describe_exit_code "$(_run_exit_code "$output_dir" TRAINING_EXIT "$training_log")")
        crashed=$(_gtest_crashed_test "$training_log")
        if [[ "$crashed" == "$test_fixture.$test_name" ]]; then
            echo "Crash in training${exit_desc:+ ($exit_desc)}"
        elif [[ -n "$crashed" ]] && _gtest_log_has "$training_log" OK "$test_fixture" "$test_name"; then
            echo "Crash in training in test ${crashed#"$test_fixture".}${exit_desc:+ ($exit_desc)}; this test passed training, but never got to handoff"
        elif [[ -n "$crashed" ]]; then
            echo "Crash in training in test ${crashed#"$test_fixture".}${exit_desc:+ ($exit_desc)}; this test did not run"
        else
            echo "Crash in training before any test ran${exit_desc:+ ($exit_desc)}"
        fi
        return
    fi

    if [[ "$group_handoff" != true ]]; then
        echo ""
        return
    fi

    # Between the training and the handoff run (IR extraction, optimizer,
    # projection)
    local dlog
    dlog=$(_nextsystemd_log_path "$output_dir")
    _diagnose_daemon_phase "$output_dir" "$timed_out" && return

    # Handoff run
    local handoff_exit
    handoff_exit=$(_run_exit_code "$output_dir" HANDOFF_EXIT "$handoff_log")
    if grep -q "HANDOFF_TIMEOUT:" "$handoff_log" 2>/dev/null || [[ "$handoff_exit" == "124" ]]; then
        local limit after=""
        limit=$(grep -oE 'exceeded handoff timeout of [0-9]+s' "$handoff_log" 2>/dev/null | tail -1 | grep -oE '[0-9]+s$')
        # The test itself finished; the process just didn't exit
        _gtest_log_has "$handoff_log" OK "$test_fixture" "$test_name" && after=" after the test passed"
        echo "Hang in handoff${after} (${limit:+$limit }handoff timeout exceeded)"
        return
    fi
    if _gtest_log_has "$handoff_log" FAILED "$test_fixture" "$test_name"; then
        _describe_gtest_failure handoff "$test_name" "$test_fixture" "$handoff_log"
        return
    fi
    if ! _gtest_log_has "$handoff_log" BANNER; then
        if [[ "$timed_out" == true ]]; then
            echo "e2e timeout exceeded during handoff"
            return
        fi
        exit_desc=$(_describe_exit_code "$handoff_exit")
        crashed=$(_gtest_crashed_test "$handoff_log")
        # Why: the device's memory fault report, else the first daemon error
        # since the handoff run's config was applied (e.g. a firmware abort)
        local cause
        cause=$(_device_memory_fault "$handoff_log")
        [[ -z "$cause" ]] && cause=$(_first_daemon_error "$dlog" 'Applied system config successfully$')
        if [[ "$crashed" == "$test_fixture.$test_name" ]]; then
            echo "Crash in handoff${exit_desc:+ ($exit_desc)}${cause:+: $cause}"
        elif [[ -n "$crashed" ]]; then
            echo "Crash in handoff in test ${crashed#"$test_fixture".}${exit_desc:+ ($exit_desc)}${cause:+: $cause}; this test did not run"
        else
            echo "Crash in handoff before any test ran${exit_desc:+ ($exit_desc)}${cause:+: $cause}"
        fi
        return
    fi
    echo ""
}

# Prints, for each slot of the last projection round that never finished,
# "<slot>: <its mills' names>"; nothing if all finished.
# Usage: _unfinished_slots <nextsystemd_log>
_unfinished_slots() {
    _last_projection_round "$1" | awk '
        /Finished projection for slot "/ {
            s = $0; sub(/^.*Finished projection for slot "/, "", s); sub(/".*$/, "", s); done[s] = 1; next
        }
        match($0, /\[slot_[0-9]+\] Projecting mill /) {
            slot = substr($0, RSTART + 1); sub(/\].*$/, "", slot)
            name = $0; sub(/ with a total of [0-9]+ BBGs$/, "", name); sub(/^.* - Mill [0-9]+_[0-9]+ \(/, "", name)
            sub(/\) \([^()]*(\([^()]*\))?\)$/, "", name)
            if (!(slot in names)) order[++n] = slot
            names[slot] = (slot in names) ? names[slot] " + " name : name
        }
        END { for (i = 1; i <= n; i++) if (!(order[i] in done)) print order[i] ": " substr(names[order[i]], 1, 300) }'
}

# One line on how far the run got: the training run's exit code, and for a
# handoff group the daemons' last phase (see _daemon_phase_reached), how the
# wait for the handoff ended, the slots projected and the handoff run's exit
# code.
# Usage: _run_phases <output_dir>
_run_phases() {
    local output_dir="$1" dlog line requested code
    dlog=$(_nextsystemd_log_path "$output_dir")
    code=$(_run_exit_code "$output_dir" TRAINING_EXIT "$output_dir/test.log")
    line="training exit ${code:-?}"
    if [[ "$group_handoff" == true ]]; then
        line="$line | daemons reached $(_daemon_phase_reached "$dlog")"
        local wait_result
        wait_result=$(_flow_status "$output_dir" WAIT_HANDOFF)
        [[ -n "$wait_result" ]] && line="$line (wait for handoff: $wait_result)"
        requested=$(grep -oE 'Starting projection for [0-9]+ slots' "$dlog" 2>/dev/null | tail -1 | grep -oE '[0-9]+')
        [[ -n "$requested" ]] && line="$line | $(_finished_slots "$dlog")/$requested slots projected"
        if [[ -f "$output_dir/test_handoff.log" ]]; then
            code=$(_run_exit_code "$output_dir" HANDOFF_EXIT "$output_dir/test_handoff.log")
            line="$line | handoff exit ${code:-?}"
        fi
    fi
    echo "$line"
}

# Prints the GoogleTest output of one test in a log, from its "[ RUN ]" to
# its OK/FAILED/SKIPPED line, without ANSI colors; at most <max_lines>.
# Usage: _gtest_block <log_file> <test_fixture> <test_name> <max_lines>
_gtest_block() {
    [[ -f "$1" ]] || return 0
    sed -E 's/\x1b\[[0-9;]*m//g' "$1" | awk -v id="$2.$3" -v max="$4" '
        /^\[ RUN +\] / && $NF == id { on = 1 }
        on && ++n <= max { print }
        on && /^\[ +(OK|FAILED|SKIPPED) +\] / && $4 == id { exit }
        END { if (n > max) print "… (" n - max " more lines)" }'
}

# Prints a log's last <n> lines without ANSI colors, under a heading.
# Usage: _log_tail <log_file> <n>
_log_tail() {
    [[ -s "$1" ]] || return 0
    local total
    total=$(wc -l < "$1")
    echo ""
    if [[ "$total" -le "$2" ]]; then
        echo "--- $(basename "$1") ---"
    else
        echo "--- $(basename "$1"), last $2 of $total lines ---"
    fi
    tail -n "$2" "$1" | sed -E 's/\x1b\[[0-9;]*m//g'
}

# Prints the daemons' errors (see _daemon_errors), at most 60 lines, under a
# heading; nothing if there are none.
# Usage: _daemon_errors_section <nextsystemd_log> [after_regex]
_daemon_errors_section() {
    local errors total
    errors=$(_daemon_errors "$1" all "${2:-}")
    [[ -n "$errors" ]] || return 0
    total=$(wc -l <<< "$errors")
    echo ""
    echo "--- daemon errors ($(basename "$1")) ---"
    head -n 60 <<< "$errors"
    [[ "$total" -gt 60 ]] && echo "… ($((total - 60)) more lines, see $(basename "$1"))"
    return 0
}

# Prints the details of a failed test for the body of its JUnit <failure>:
# the diagnosis, how far the run got and where its logs are, then what
# explains that kind of failure -- the test's GoogleTest output for a wrong
# result or an exception (the whole log of a serial run if short), the end of
# the log for a crash or a hang, the daemons' errors (and unfinished slots)
# for a failure between the training and the handoff run, or the "no parallel
# regions" warnings, or the kernels not projected, as "<hash> <description>"
# lines like in slots.json. Prints nothing when the diagnosis says it all (a
# missing binary, an unmatched filter).
# Usage: _failure_details <test_name> <test_fixture> <output_dir> <batch_size> <diagnosis> [kernel_lines]
_failure_details() {
    local test_name="$1" fixture="$2" output_dir="$3" batch_size="$4" diagnosis="$5" kernel_lines="${6:-}"
    local training_log="$output_dir/test.log" handoff_log="$output_dir/test_handoff.log"
    local dlog log="" kind
    dlog=$(_nextsystemd_log_path "$output_dir")
    case "$diagnosis" in
        "Incorrect result in training"*|"Exception occurred in training"*) log="$training_log"; kind=gtest ;;
        "Incorrect result in handoff"*|"Exception occurred in handoff"*) log="$handoff_log"; kind=gtest ;;
        "Crash in training"*|"Hang in training"*) log="$training_log"; kind=tail ;;
        "Crash in handoff"*|"Hang in handoff"*|"e2e timeout exceeded during handoff"*) log="$handoff_log"; kind=tail ;;
        "Optimizer crashed"*|"Crashed before optimizer"*|"Projection crashed"*|"Stopped during"*|"e2e timeout exceeded during"*|"Run did not start"*) kind=daemons ;;
        "No slots were provided"*) kind=noslots ;;
        "Kernels not projected"*) kind=kernels ;;
        *) return 0 ;;
    esac
    echo "$diagnosis"
    echo "Run: $(_run_phases "$output_dir")"
    echo "Logs: $output_dir"
    case "$kind" in
        gtest)
            if [[ "$batch_size" -le 1 && -f "$log" && $(wc -l < "$log") -le 200 ]]; then
                _log_tail "$log" 200
            else
                echo ""
                echo "--- $(basename "$log"), $fixture.$test_name ---"
                _gtest_block "$log" "$fixture" "$test_name" 150
                [[ "$batch_size" -le 1 ]] && _log_tail "$log" 30
            fi
            ;;
        tail)
            _log_tail "$log" 40
            [[ "$log" == "$handoff_log" ]] && _daemon_errors_section "$dlog" 'Applied system config successfully$'
            ;;
        daemons)
            _daemon_errors_section "$dlog"
            local unfinished
            unfinished=$(_unfinished_slots "$dlog")
            if [[ -n "$unfinished" ]]; then
                echo ""
                echo "--- slots that never finished projection ---"
                echo "$unfinished"
            fi
            ;;
        kernels)
            echo ""
            echo "--- not projected (slots.json) ---"
            echo "$kernel_lines"
            ;;
        noslots)
            echo ""
            echo "--- $(basename "$dlog") ---"
            sed -E 's/\x1b\[[0-9;]*m//g; s/^\[[^]]*\] //' "$dlog" 2>/dev/null | grep -E 'no parallel regions|No slots were provided' | sort -u | head -20
            ;;
    esac
    return 0
}

# Appends the test's RESULTS_FILE row (see RESULT_FIELDS), with what the
# reports annotate a result with: inline warnings, whether it ran or was
# skipped, contaminated (a parallel batch whose binary didn't complete) and,
# for a failure, its diagnosis. batch_size > 1 marks <duration> as a share
# of a batch's total time.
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
    actually_ran=0
    _gtest_logs_have all "$output_dir" RUN "$group_fixture" "$name" && actually_ran=1
    skipped=0
    _gtest_logs_have any "$output_dir" SKIPPED "$group_fixture" "$name" && skipped=1

    # A log of the batch's run that its binary didn't finish (not one that's
    # missing because the run never got that far)
    local contaminated=0 log
    if [[ "$batch_size" -gt 1 ]]; then
        for log in $(_gtest_logs "$output_dir"); do
            [[ -f "$log" ]] && ! _gtest_log_has "$log" BANNER && contaminated=1
        done
    fi

    # A failed test always gets a message, the same in the JUnit XML and the
    # summary: the diagnosis, or the bare exit code when there's no more to say.
    local diagnosis="" skip_reason
    if [[ "$skipped" == "1" ]]; then
        diagnosis="Test was skipped (GTEST_SKIP)"
        skip_reason=$(_gtest_skip_reason "$output_dir" "$group_fixture" "$name")
        [[ -n "$skip_reason" ]] && diagnosis="${diagnosis}: ${skip_reason}"
    elif [[ -n "$missing_kernels_diagnosis" ]]; then
        diagnosis="$missing_kernels_diagnosis"
        missing_kernels_diagnosis=""
    elif [[ "$test_failed" -eq 1 ]]; then
        diagnosis=$(_diagnose_test_result "$name" "$group_fixture" "$output_dir" "$timed_out")
        [[ -z "$diagnosis" ]] && diagnosis="Test failed with exit code $exit_code"
    fi
    # For the caller's live log line (see _account_test_outcome)
    last_recorded_diagnosis="$diagnosis"

    # Collected now: a later run (e.g. the may_fail batch) may reuse the logs
    local slot_note="$extra_kernels_note" kernel_list="$slot_kernel_list"
    extra_kernels_note=""
    slot_kernel_list=""

    # A failure's details (see _failure_details), or the full list of a
    # passed test's kernels slots.json doesn't list
    local details=""
    if [[ "$test_failed" -eq 1 && "$skipped" == "0" ]]; then
        details_count=$((details_count + 1))
        details="$DETAILS_DIR/$details_count.txt"
        _failure_details "$name" "$group_fixture" "$output_dir" "$batch_size" "$diagnosis" "$kernel_list" | head -c 32000 > "$details"
        [[ -s "$details" ]] || { rm -f "$details"; details=""; }
    elif [[ -n "$slot_note" && -n "$kernel_list" ]]; then
        details_count=$((details_count + 1))
        details="$DETAILS_DIR/$details_count.txt"
        echo "$kernel_list" > "$details"
    fi

    local class
    class=$(_test_class "$name")

    echo "${name}|${duration}|${exit_code}|${has_inline_warnings}|${actually_ran}|${output_dir}|${class}|${skipped}|${contaminated}|${batch_size}|${slot_note}|${details}|${diagnosis}" >> "$RESULTS_FILE"
}

# Appends one row to GROUP_RESULTS_FILE for the summary's Groups: section;
# slots/serial_slots are empty when not measured (see _report_group_slots),
# slot_note warns of kernels slots.json doesn't list (see _evaluate_batch).
# Usage: _record_group_result <group_name> <duration> <had_real_failure:true|false> <had_tolerated_event:true|false> [slots] [serial_slots] [slot_note]
_record_group_result() {
    local name="$1"
    local duration="$2"
    local had_failure="$3"
    local had_tolerated="$4"
    local slots="${5:-}"
    local serial_slots="${6:-}"
    local slot_note="${7:-}"
    echo "${name}|${duration}|${had_failure}|${had_tolerated}|${slots}|${serial_slots}|${slot_note}" >> "$GROUP_RESULTS_FILE"
}

# Reports a group's slot count and keeps it for the Groups: summary and the
# suite's total.
# Usage: _report_group_slot_count <group_name> <slots> [serial_slots]
_report_group_slot_count() {
    local group="$1"
    local slots="$2"

    log_info "📊 Group '$group' slots: $slots"
    suite_number_of_slots=$(( ${suite_number_of_slots:-0} + slots ))
    group_measured_slots="$slots"
    group_serial_slots="${3:-}"
}

# Adds a run's slot keys (last projection round) to its group's count. Every
# run of the group that reached projection counts -- batch, serial re-run or
# single test -- whatever its tests' classes and outcomes.
# Usage: _accumulate_group_slots <run_output_dir> <label>
_accumulate_group_slots() {
    local output_dir="$1"
    local label="$2"
    local log keys
    # A new run in output_dir: recompute its kernels for _missing_kernels
    slot_fingerprints_dir=""
    log=$(_nextsystemd_log_path "$output_dir")
    [[ -f "$log" ]] && grep -q 'Starting projection for ' "$log" 2>/dev/null || return 0
    group_runs=$((group_runs + 1))
    group_projected_total=$((group_projected_total + $(_finished_slots "$log")))
    _slot_keys "$log" | sort | uniq -c >> "$group_slot_counts_file"
    if keys=$(_slot_keys_mangled "$log" "$output_dir/dump_ir"); then
        [[ -n "$keys" ]] && sort <<< "$keys" | uniq -c >> "$group_mangled_counts_file"
    else
        group_mangled_ok=false
        group_mangled_missing+=("$label")
    fi
    return 0
}

# Reports the group's slot count from _accumulate_group_slots: per slot key
# the most slots any single run projected with it, summed, so a kernel
# shared by several runs counts once. Keys are mangled names when every run
# has an IR dump, else debug names for the whole group (which undercounts
# template instances sharing a debug name).
# Usage: _report_group_slots <group_name>
_report_group_slots() {
    local group="$1"
    local counts_file="$group_mangled_counts_file" key_kind="mangled names"
    if [[ "$group_mangled_ok" != true ]]; then
        counts_file="$group_slot_counts_file"
        key_kind="debug names"
        log_warn "⚠️  Group '$group': no usable IR dump for ${#group_mangled_missing[@]} run(s) (${group_mangled_missing[*]}); deduplicating slots by debug name, which can undercount template instances"
    fi
    local slots
    slots=$(awk '{ n = $1; $1 = ""; if (n > max[$0]) max[$0] = n }
                 END { for (k in max) s += max[k]; print s + 0 }' "$counts_file")
    if [[ "$group_runs" -gt 1 ]]; then
        log_info "📊 Group '$group' slots: ${group_projected_total} projected over ${group_runs} run(s), ${slots} with kernels shared between runs counted once (by ${key_kind})"
        _report_group_slot_count "$group" "$slots" "$group_projected_total"
    else
        _report_group_slot_count "$group" "$slots"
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

    # "skipped" tests never run, but are reported (unless --only-* asks for
    # other classes) as tolerated failures saying why.
    local tests_skipped=""
    [[ "$run_passing$run_may_fail$run_failing$run_hanging" == truetruetruetrue ]] && tests_skipped="$group_tests_skipped"

    # --test restricts them further to the given tests.
    if [[ -n "$cfg_tests" ]]; then
        tests_skipped=$(_selected_tests "$tests_skipped")
        tests_passing=$(_selected_tests "$tests_passing")
        tests_may_fail=$(_selected_tests "$tests_may_fail")
        tests_failing=$(_selected_tests "$tests_failing")
        tests_hanging=$(_selected_tests "$tests_hanging")
        test_count_passing=$(grep -c . <<< "$tests_passing") || true
        test_count_may_fail=$(grep -c . <<< "$tests_may_fail") || true
    fi

    _record_skipped_tests "$suite" "$group" "$tests_skipped"

    if [[ -z "$tests_passing$tests_may_fail$tests_failing$tests_hanging" ]]; then
        if [[ -z "$group_tests" ]]; then
            log_info "⏭️  Skipping group '$group' in suite '$suite' (all tests are skipped)"
        else
            log_info "⏭️  Skipping group '$group' in suite '$suite' (no tests match --only-* filter)"
        fi
        return 0
    fi

    # Group run state, updated by the functions called below (see the top
    # of the file): a passing test failed / a tolerated failure or a failing
    # test ran.
    local group_real_failure=false
    local group_tolerated_event=false
    # Set by _report_group_slot_count, same dynamic scoping.
    local group_measured_slots=""
    local group_serial_slots=""
    # Set by _evaluate_batch, same dynamic scoping.
    local group_slot_note=""
    # Slot keys of every run of this group, see _accumulate_group_slots.
    local group_slot_counts_file group_mangled_counts_file
    group_slot_counts_file=$(mktemp)
    group_mangled_counts_file=$(mktemp)
    local group_mangled_ok=true group_runs=0 group_projected_total=0
    local -a group_mangled_missing=()
    local group_start_ts
    group_start_ts=$(date +%s)
    local group_status=0
    local group_missing_binary=""

    # Same binary directory nextqa_runner.sh uses (relative to KOKKOS_ROOT,
    # where it's run from). A missing binary is a build/config error, so
    # every test of the group fails, whatever its class.
    local binary
    binary="$(cd "$KOKKOS_ROOT" && realpath -m "${KOKKOS_TEST_BUILD_DIR:-build/core/unit_test}")/$group_executable"
    if [[ ! -x "$binary" ]]; then
        group_missing_binary="$group_executable"
        log_error "❌ Group '$group' in suite '$suite' failed: test binary not found: $binary"
        local test_name
        while IFS= read -r test_name; do
            [[ -z "$test_name" ]] && continue
            unset 'group_test_class[$test_name]'    # counts as a real failure
            _record_test_result "$test_name" 0 1 "$TEST_RESULTS_DIR/$suite/$group"
            suite_total_tests=$((suite_total_tests + 1))
            suite_failed_tests=$((suite_failed_tests + 1))
        done <<< "$tests_passing"$'\n'"$tests_may_fail"$'\n'"$tests_failing"$'\n'"$tests_hanging"
        group_real_failure=true
        group_status=1
    elif [[ "$group_parallel" == true ]]; then
        local overall_status=0

        # Passing and may_fail tests run in separate batches, so a may_fail
        # failure never taints the passing batch.
        if [[ -n "$tests_passing" ]]; then
            if ! _run_group_parallel_batch "$suite" "$group" "$tests_passing" "$test_count_passing" ""; then
                overall_status=1
            fi
        fi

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
        # _test_class for pass/fail accounting.
        local combined_tests="" part
        for part in "$tests_passing" "$tests_may_fail" "$tests_failing" "$tests_hanging"; do
            [[ -n "$part" ]] || continue
            combined_tests="${combined_tests}${combined_tests:+$'\n'}${part}"
        done
        _run_group_serially "$suite" "$group" false "" "$combined_tests" || group_status=1
    fi

    local group_duration
    group_duration=$(( $(date +%s) - group_start_ts ))
    # Host-only groups never project anything, so there's no slot count to
    # report or show. A handoff group always reports one, even 0 when none of
    # its runs got as far as projection.
    if [[ "$group_handoff" == true && -z "$group_missing_binary" ]]; then
        _report_group_slots "$group"
    else
        group_measured_slots=""
        group_serial_slots=""
    fi
    rm -f "$group_slot_counts_file" "$group_mangled_counts_file"
    _record_group_result "$group" "$group_duration" "$group_real_failure" "$group_tolerated_event" "$group_measured_slots" "$group_serial_slots" "$group_slot_note"

    return "$group_status"
}

# Runs a subset of a group's tests in one parallel nextqa_runner.sh call. A
# failed batch is re-run serially to find the failing test(s), or, with
# "repeat_serially": false, read from its own GoogleTest output. Returns 0
# iff every passing-class test passed.
# Usage: _run_group_parallel_batch <suite> <group> <test_list> <test_count> <batch_label: ""|may_fail>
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
    local batch_status=0
    _run_measured_test "$name_arg" "$group_output_dir" "$e2e_seconds" "$handoff_seconds" || batch_status=1
    # Collected whether or not the batch passed, before a may_fail batch or a
    # serial re-run reuses/overwrites anything.
    _accumulate_group_slots "$group_output_dir" "${batch_label:-passing} batch"
    if [[ "$batch_status" -eq 0 ]]; then
        popd >/dev/null
        # The batch passed, but a test its gtest filter never matched (e.g. a
        # stale name in the suite JSON), or whose slots.json kernels the
        # batch didn't project, still fails, per its class.
        if ! _evaluate_batch "$test_list" "$group_output_dir" "$label_suffix" false "$test_count"; then
            log_error "❌ Group '$group' failed: test(s) not executed or kernels not projected (parallel${label_suffix})"
            return 1
        fi
        log_success "☑️ Group '$group' passed all tests in $(format_duration "$last_duration") (parallel${label_suffix})"
        return 0
    fi
    popd >/dev/null

    if [[ "$group_repeat_serially" == false ]]; then
        log_warn "⚠️ Group '$group' batch failed while parallel${label_suffix}; reading individual result(s) from the batch's GoogleTest output instead of re-running serially (repeat_serially=false)"
        _evaluate_batch "$test_list" "$group_output_dir" "$label_suffix" "$last_timed_out" "$test_count"
        return $?
    fi

    # A batch whose run never started (no test.log, e.g. the daemons didn't
    # come up) says nothing about its tests; running them one by one would
    # fail the same way.
    if [[ ! -f "$group_output_dir/test.log" ]]; then
        log_warn "⚠️ Group '$group' batch failed while parallel${label_suffix}: the run did not start; not re-running serially"
        _evaluate_batch "$test_list" "$group_output_dir" "$label_suffix" "$last_timed_out" "$test_count"
        return $?
    fi

    log_warn "⚠️ Group '$group' batch failed while parallel${label_suffix}; re-running serially to identify which test(s) failed"
    _run_group_serially "$suite" "$group" true " (serial re-run${label_suffix})" "$test_list"
}

# Evaluates one test from its run's GoogleTest logs (see
# _account_test_outcome): a test that never ran fails, a GTEST_SKIP() is
# just recorded. <status> is the run's exit status for a serial run, or ""
# to read the test's own from a batch's logs. Returns 1 for a real failure.
# Usage: _evaluate_test <test_name> <output_dir> <status|""> <duration> <log_suffix> <timed_out> <batch_size>
_evaluate_test() {
    local test_name="$1" output_dir="$2" status="$3" duration="$4" log_suffix="$5" timed_out="$6" batch_size="$7"
    # A GTEST_SKIP() in the training run already puts nothing on the device,
    # so there may be no handoff run at all.
    if _gtest_logs_have any "$output_dir" SKIPPED "$group_fixture" "$test_name"; then
        _record_test_result "$test_name" "$duration" "${status:-0}" "$output_dir" false "$batch_size"
        log_warn "⏭️  Test '$test_name' skipped${last_recorded_diagnosis#Test was skipped}$log_suffix"
        suite_total_tests=$((suite_total_tests + 1))
        return 0
    elif ! _gtest_logs_have all "$output_dir" RUN "$group_fixture" "$test_name"; then
        status=1
    elif [[ -z "$status" ]]; then
        status=0
        _gtest_logs_have any "$output_dir" FAILED "$group_fixture" "$test_name" && status=1
    fi
    # A handoff test that passed still fails if kernels slots.json expects
    # of it weren't projected, i.e. ran on the host.
    if [[ "$status" -eq 0 ]]; then
        local missing
        missing=$(_missing_kernels "$test_name" "$output_dir")
        if [[ -n "$missing" ]]; then
            status=1
            local n_missing n_expected
            n_missing=$(wc -l <<< "$missing")
            n_expected=$(jq -r --arg t "$test_name" '.[$t].kernels | length' "$SLOTS_CONFIG")
            missing_kernels_diagnosis="Kernels not projected: $n_missing of $n_expected expected in slots.json ($(_kernel_descriptions "$missing"))"
            slot_kernel_list="$missing"
        fi
    fi
    # A test run on its own that projected kernels slots.json doesn't list
    # for it still passes, with a warning (a batch's are checked as a whole,
    # see _evaluate_batch).
    if [[ "$status" -eq 0 && "$batch_size" -eq 1 ]]; then
        local extra
        extra=$(_extra_kernels "$output_dir" "$test_name")
        if [[ -n "$extra" ]]; then
            extra_kernels_note=$(_extra_kernels_note "$extra")
            slot_kernel_list="$extra"
            log_warn "⚠️  Test '$test_name': $extra_kernels_note"
        fi
    fi
    # Recorded from a test run on its own that passed, or that failed only
    # after its projection completed (the projected kernels don't depend on
    # how the handoff run went)
    if [[ "$cfg_record_slots" == true && "$group_handoff" == true && "$cfg_no_device" != true && "$batch_size" -eq 1 ]]; then
        if [[ "$status" -eq 0 ]]; then
            _record_test_kernels "$test_name" "$output_dir"
        elif _projection_completed "$output_dir"; then
            _record_test_kernels "$test_name" "$output_dir" " (test failed, but its projection completed)"
        fi
    fi
    _account_test_outcome "$test_name" "$status" "$duration" "$output_dir" "$log_suffix" "$timed_out" "$batch_size"
}

# Evaluates every test of a parallel batch from its shared logs (see
# _evaluate_test). Returns 1 if any outcome is a real failure.
# Usage: _evaluate_batch <test_list> <output_dir> <log_suffix> <timed_out> <test_count>
_evaluate_batch() {
    local test_list="$1" output_dir="$2" log_suffix="$3" timed_out="$4" test_count="$5"
    local avg_duration test_name status=0
    avg_duration=$(_batch_avg_duration "$last_duration" "$test_count")
    while IFS= read -r test_name; do
        [[ -z "$test_name" ]] && continue
        _evaluate_test "$test_name" "$output_dir" "" "$avg_duration" " (parallel${log_suffix})" "$timed_out" "$test_count" || status=1
    done <<< "$test_list"
    # Kernels slots.json lists for none of the batch's tests: a warning on
    # the group, as they can't be told apart by test.
    local extra note
    extra=$(_extra_kernels "$output_dir" "$test_list")
    if [[ -n "$extra" ]]; then
        note=$(_extra_kernels_note "$extra")
        log_warn "⚠️  Group '$group' (parallel${log_suffix}): $note:"
        local line
        while IFS= read -r line; do log_warn "      $line"; done <<< "$extra"
        group_slot_note="${group_slot_note:+$group_slot_note; }$note"
    fi
    return "$status"
}

# Records the group's "skipped" tests, which never run: a tolerated failure
# whose message is the test's "comment" in the suite JSON, if it has one.
# Usage: _record_skipped_tests <suite> <group> <test_list>
_record_skipped_tests() {
    local suite="$1" group="$2" test_list="$3"
    local test_name diagnosis
    while IFS= read -r test_name; do
        [[ -z "$test_name" ]] && continue
        if [[ -n "${group_test_comment[$test_name]:-}" ]]; then
            diagnosis="Test skipped: ${group_test_comment[$test_name]}"
        else
            diagnosis="Test skipped, not run (no reason given in $(basename "$TEST_SUITES_CONFIG"))"
        fi
        log_info "⏭️  Test '$test_name' not run (declared 'skipped') — $diagnosis"
        local fields=("$test_name" 0 1 0 0 "$TEST_RESULTS_DIR/$suite/$group" skipped 0 0 1 "" "" "$diagnosis")
        (IFS='|'; echo "${fields[*]}") >> "$RESULTS_FILE"
        suite_total_tests=$((suite_total_tests + 1))
    done <<< "$test_list"
}

# Applies a test's class to its raw exit status: updates the group/suite
# counters, records its result row and logs the verdict. Returns 1 if it
# counts as a real (passing-class) failure.
# Usage: _account_test_outcome <test_name> <test_status> <duration> <output_dir> [log_suffix] [timed_out] [batch_size]
_account_test_outcome() {
    local test_name="$1"
    local test_status="$2"
    local duration="$3"
    local output_dir="$4"
    local log_suffix="${5:-}"
    local timed_out="${6:-false}"
    local batch_size="${7:-1}"

    local time_note=""
    [[ "$batch_size" -gt 1 ]] && time_note=" (in $(format_duration "$duration"), divided average of ${batch_size}-test batch)"

    local class
    class=$(_test_class "$test_name")
    local counts_as_failure=0
    [[ "$test_status" -ne 0 && "$class" == "passing" ]] && counts_as_failure=1

    [[ "$counts_as_failure" -eq 1 ]] && group_real_failure=true
    if [[ "$class" == "failing" ]] || { [[ "$class" == "may_fail" || "$class" == "hanging" ]] && [[ "$test_status" -ne 0 ]]; }; then
        group_tolerated_event=true
    fi

    last_recorded_diagnosis=""
    _record_test_result "$test_name" "$duration" "$test_status" "$output_dir" "$timed_out" "$batch_size"
    suite_total_tests=$((suite_total_tests + 1))
    [[ "$counts_as_failure" -eq 1 ]] && suite_failed_tests=$((suite_failed_tests + 1))

    # Same shape as the summary's test lines: status icon, verdict, then the
    # error (🛑) and any warning (⚠️) in words.
    if [[ "$test_status" -eq 0 ]]; then
        if [[ "$class" == "failing" || "$class" == "hanging" ]]; then
            log_warn "☑️ Test '$test_name' passed${time_note}$log_suffix ⚠️  unexpectedly passed (declared '$class', consider promoting it to 'may_fail')"
        elif [[ "$class" == "may_fail" ]]; then
            log_success "☑️ Test '$test_name' passed (declared 'may_fail')${time_note}$log_suffix"
        else
            log_success "✅ Test '$test_name' passed${time_note}$log_suffix"
        fi
    elif [[ "$counts_as_failure" -eq 1 ]]; then
        log_error "❌ Test '$test_name' failed${time_note}$log_suffix — 🛑 ${last_recorded_diagnosis}"
    else
        log_warn "✖️  Test '$test_name' failed (declared '$class', not counted)${time_note}$log_suffix — 🛑 ${last_recorded_diagnosis}"
    fi

    return "$counts_as_failure"
}

# Runs the tests one at a time via nextqa_runner.sh. Returns 0 iff every
# passing-class test passed.
# Usage: _run_group_serially <suite> <group> <reset_before_first:true|false> <log_context_suffix> <test_list>
_run_group_serially() {
    local suite="$1"
    local group="$2"
    local reset_before_first="$3"
    local log_context_suffix="$4"
    local test_list="$5"

    local test_name
    local status=0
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
        _run_measured_test "$group_executable:$group_fixture.$test_name" "$test_output_dir" "$e2e_seconds" "$handoff_seconds" || test_status=1
        popd >/dev/null
        # The test's slots count towards the group whatever its class and
        # outcome, as long as it got as far as projection.
        _accumulate_group_slots "$test_output_dir" "$test_name"

        _evaluate_test "$test_name" "$test_output_dir" "$test_status" "$last_duration" "" "$last_timed_out" 1 || status=1
    done <<< "$test_list"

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

    local groups
    if [[ -n "$cfg_group" ]]; then
        groups="$cfg_group"
    else
        groups=$(jq -r --arg s "$suite" '.[$s] | keys[]' "$TEST_SUITES_CONFIG")
    fi
    # With --test, only the groups that run any of them
    if [[ -n "$cfg_tests" ]]; then
        groups=$(grep -Fxf <(_groups_running_tests "$suite") <<< "$groups") || true
    fi
    printf '%s\n' "$groups"
}

# Prints the lines of <test_list> that are --test tests.
# Usage: _selected_tests <test_list>
_selected_tests() {
    grep -Fxf <(printf '%s\n' "$cfg_tests") <<< "$1" || true
}

# Prints "<group>\t<test>" for each --test test a group of the suite runs.
# Usage: _suite_test_groups <suite>
_suite_test_groups() {
    jq -r --arg s "$1" --arg t "$cfg_tests" "$JQ_TEST_NAMES"'
        ($t | split("\n")) as $wanted
        | .[$s] // {} | to_entries[] | .key as $g
        | .value.tests | '"$JQ_RUN_CLASSES"' // [] | names
        | select(. as $n | $wanted | index($n)) | "\($g)\t\(.)"' "$TEST_SUITES_CONFIG" | sort -u
}

# Prints the suite's groups that run any of the --test tests.
# Usage: _groups_running_tests <suite>
_groups_running_tests() {
    _suite_test_groups "$1" | cut -f1 | sort -u
}

# For --test: picks the suite that runs the tests when no --suite is given,
# and checks every test is run by a (--group) group of the suite.
# Usage: resolve_test_selection
resolve_test_selection() {
    [[ -n "$cfg_tests" ]] || return 0
    if [[ -z "$cfg_suite" ]]; then
        local suites
        suites=$(jq -r --arg t "$cfg_tests" "$JQ_TEST_NAMES"'
            ($t | split("\n")) as $wanted
            | to_entries[] | .key as $s
            | select([.value[] | .tests | '"$JQ_RUN_CLASSES"' // [] | names] | any(. as $n | $wanted | index($n)))
            | $s' "$TEST_SUITES_CONFIG")
        if [[ -z "$suites" ]]; then
            log_error "Test(s) not run by any suite in $TEST_SUITES_CONFIG: $(paste -sd ' ' <<< "$cfg_tests")"
            exit 3
        elif [[ $(wc -l <<< "$suites") -gt 1 ]]; then
            log_error "Test(s) run by several suites ($(paste -sd ' ' <<< "$suites")); pick one with --suite"
            exit 3
        fi
        cfg_suite="$suites"
    fi
    local found test_name groups
    found=$(_suite_test_groups "$cfg_suite")
    [[ -z "$cfg_group" ]] || found=$(awk -F'\t' 'NR == FNR { g[$0]; next } $1 in g' <(printf '%s\n' "$cfg_group") <(printf '%s\n' "$found"))
    while IFS= read -r test_name; do
        groups=$(awk -F'\t' -v t="$test_name" '$2 == t { print $1 }' <<< "$found" | paste -sd ' ')
        if [[ -z "$groups" ]]; then
            log_error "Test '$test_name' is not run by suite '$cfg_suite'${cfg_group:+ (group(s) $(paste -sd ' ' <<< "$cfg_group"))}"
            exit 3
        fi
        log_info "🎯 Test '$test_name': suite '$cfg_suite', group(s) $groups"
    done <<< "$cfg_tests"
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

# A failure details file (see _failure_details) as XML text: escaped, and
# without the control characters XML doesn't allow.
# Usage: _xml_escape_file <file>
_xml_escape_file() {
    tr -d '\000-\010\013\014\016-\037' < "$1" | sed 's/&/\&amp;/g; s/</\&lt;/g; s/>/\&gt;/g'
}

# Quotes a CSV field the way Python's csv module does by default: only when
# it contains a comma, a double quote or a line break.
_csv_field() {
    local v="$1"
    if [[ "$v" == *[,\"$'\r\n']* ]]; then
        v="\"${v//\"/\"\"}\""
    fi
    printf '%s' "$v"
}

# Writes the suite's JUnit XML (<suite>_results.xml) and CSV
# (<suite>_results.csv) reports from RESULTS_FILE rows (see
# _record_test_result), one testcase/row per test, sorted by name.
# Tolerated failures (may_fail/failing/hanging) are <failure>s, or
# <skipped> with --skip-known-failures; either way they don't count against
# the suite's own verdict. A parallel batch's per-test time and "*_time"
# properties are the batch's totals divided evenly across its tests (see
# _batch_avg_duration), and its slot count is only on <testsuite>.
# Usage: generate_reports <suite_name> <suite_duration> <suite_total_tests> <results_file>
generate_reports() {
    local suite_name="$1"
    local suite_duration="$2"
    local suite_total_tests="$3"
    local results_file="$4"

    local xml_file="${TEST_RESULTS_DIR}/${suite_name}_results.xml"
    local csv_file="${TEST_RESULTS_DIR}/${suite_name}_results.csv"
    local timestamp
    timestamp="$(date -u +"%Y-%m-%dT%H:%M:%S")"
    mkdir -p "$(dirname "$xml_file")"

    local -a timing_keys=(nextsystemd_startup_time ir_extraction_time optimizer_time projection_time handoff_time system_shutdown_time number_of_slots)
    local body_file
    body_file=$(mktemp)
    local total_failures=0 total_skipped=0
    printf '%s\r\n' "name,status,result,time,timestamp,classname,$(IFS=,; echo "${timing_keys[*]}"),failure_message" > "$csv_file"

    while IFS='|' read -r "${RESULT_FIELDS[@]}"; do
        local escaped_name escaped_diagnosis=""
        escaped_name="$(_xml_escape "$name")"
        [[ -n "${diagnosis:-}" ]] && escaped_diagnosis="$(_xml_escape "$diagnosis")"

        local batch_note_section=""
        if [[ "${batch_size:-1}" -gt 1 ]]; then
            batch_note_section="
      <system-out>Note: time and *_time properties are divided averages across ${batch_size} tests in this parallel batch (batch totals split evenly), not individually measured values</system-out>"
        fi

        # Timing properties from the run's timing_data.txt (shared by a
        # parallel batch: "*_time" divided across its tests, its slot count
        # left to <testsuite>).
        local timing_data_file="${output_dir}/timing_data.txt"
        local properties_section=""
        local -A props=()
        if [[ -f "$timing_data_file" ]] || [[ "${has_inline_warnings:-0}" == "1" ]]; then
            properties_section="
      <properties>"
            if [[ "${has_inline_warnings:-0}" == "1" ]]; then
                properties_section="${properties_section}
        <property name=\"warning\" value=\"cannot inline some calls\" />"
            fi
            if [[ -f "$timing_data_file" ]]; then
                local key value
                while IFS='=' read -r key value; do
                    [[ -z "$key" || "$key" =~ ^[[:space:]]*# ]] && continue
                    [[ "$key" == "number_of_slots" && "${batch_size:-1}" -gt 1 ]] && continue
                    if [[ "$key" == *_time && "${batch_size:-1}" -gt 1 ]]; then
                        value=$(awk -v v="$value" -v n="$batch_size" 'BEGIN { printf "%.3f", v / n }')
                    fi
                    props["$key"]="$value"
                    properties_section="${properties_section}
        <property name=\"${key}\" value=\"$(_xml_escape "$value")\" />"
                done < "$timing_data_file"
            fi
            properties_section="${properties_section}
      </properties>"
        fi

        # The class the message declares, which CI parses to quarantine a
        # known failure; it doesn't know "skipped", so those are "failing".
        local declared="$class"
        [[ "$class" == "skipped" ]] && declared="failing"

        local outcome message="" csv_message=""
        if [[ "${skipped:-0}" == "1" ]]; then
            # GTEST_SKIP(): neither a pass nor a failure
            outcome="skipped"
            message="$escaped_diagnosis"
            csv_message="$diagnosis"
            if [[ "$class" != "passing" ]]; then
                message="${message} (declared '$declared')"
                csv_message="${csv_message} (declared '$declared')"
            fi
        elif [[ "$result" == "0" ]]; then
            outcome="completed"
        elif [[ "$class" != "passing" && "$cfg_skip_known_failures" == true ]]; then
            outcome="skipped"
            message="${escaped_diagnosis} (declared '$declared')"
            [[ "${contaminated:-0}" == "1" ]] && message="${message} (contaminated)"
        else
            # CI parses the message's "(declared '<class>')" suffix
            outcome="failed"
            message="$escaped_diagnosis"
            csv_message="$diagnosis"
            if [[ "$class" != "passing" ]]; then
                message="${message} (declared '$declared')"
                csv_message="${csv_message} (declared '$declared')"
            fi
            if [[ "${contaminated:-0}" == "1" ]]; then
                message="${message} (contaminated)"
                csv_message="${csv_message} (contaminated)"
            fi
        fi

        local testcase_open="    <testcase name=\"$escaped_name\" status=\"run\" result=\"$outcome\" time=\"$duration\" timestamp=\"$timestamp\" classname=\"$suite_name\">${properties_section}"
        case "$outcome" in
            skipped)
                total_skipped=$((total_skipped + 1))
                # A tolerated failure (--skip-known-failures) keeps its details
                if [[ -n "${details:-}" && -f "$details" ]]; then
                    printf '%s\n      <skipped message="%s">\n%s\n      </skipped>%s\n    </testcase>\n' \
                        "$testcase_open" "$message" "$(_xml_escape_file "$details")" "$batch_note_section" >> "$body_file"
                else
                    printf '%s\n      <skipped message="%s" />%s\n    </testcase>\n' "$testcase_open" "$message" "$batch_note_section" >> "$body_file"
                fi
                ;;
            completed)
                local system_out_section=""
                if [[ "$class" == "failing" || "$class" == "hanging" ]]; then
                    system_out_section="
      <system-out>Note: unexpectedly passed (declared '$class' -- consider promoting it)</system-out>"
                fi
                if [[ "${contaminated:-0}" == "1" ]]; then
                    system_out_section="${system_out_section}
      <system-out>Note: contaminated -- the batch crashed before completing; this result may not be reliable</system-out>"
                fi
                if [[ -n "${slot_note:-}" ]]; then
                    local kernel_lines=""
                    [[ -n "${details:-}" && -f "$details" ]] && kernel_lines="
$(_xml_escape_file "$details")"
                    system_out_section="${system_out_section}
      <system-out>Warning: $(_xml_escape "$slot_note")${kernel_lines}</system-out>"
                fi
                printf '%s%s%s\n    </testcase>\n' "$testcase_open" "$system_out_section" "$batch_note_section" >> "$body_file"
                ;;
            failed)
                total_failures=$((total_failures + 1))
                local failure_body="        $escaped_diagnosis"
                [[ -n "${details:-}" && -f "$details" ]] && failure_body="$(_xml_escape_file "$details")"
                [[ "${contaminated:-0}" == "1" ]] && failure_body="${failure_body}
-- contaminated: the batch crashed before completing"
                printf '%s\n      <failure message="%s" type="test_failure">\n%s\n      </failure>%s\n    </testcase>\n' \
                    "$testcase_open" "$message" "$failure_body" "$batch_note_section" >> "$body_file"
                ;;
        esac

        local row k
        row="$(_csv_field "$name"),run,${outcome},$(_csv_field "$duration"),${timestamp},$(_csv_field "$suite_name")"
        for k in "${timing_keys[@]}"; do
            row="${row},$(_csv_field "${props[$k]:-}")"
        done
        printf '%s\r\n' "${row},$(_csv_field "$csv_message")" >> "$csv_file"
        unset props
    done < <(sort -t'|' -k1,1 "$results_file")

    # Total of every group's slot count (see _report_group_slot_count)
    local slots_attr=""
    [[ -n "$suite_number_of_slots" ]] && slots_attr=" number_of_slots=\"$suite_number_of_slots\""
    {
        cat <<EOF
<?xml version="1.0" encoding="UTF-8"?>
<testsuites tests="$suite_total_tests" failures="$total_failures" disabled="0" errors="0" time="$suite_duration" timestamp="$timestamp" name="$suite_name">
  <testsuite name="$suite_name" tests="$suite_total_tests" failures="$total_failures" disabled="0" skipped="$total_skipped" errors="0"${slots_attr} time="$suite_duration" timestamp="$timestamp">
EOF
        cat "$body_file"
        cat <<EOF
  </testsuite>
</testsuites>
EOF
    } > "$xml_file"
    rm -f "$body_file"

    log_info "JUnit XML report generated: $xml_file"
    log_info "CSV report generated: $csv_file"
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
    # This run's summary only, not appended to an earlier run's
    : > "$summary_log_file"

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
        while IFS='|' read -r name duration had_failure had_tolerated slots serial_slots slot_note; do
            local group_duration_int
            local group_duration_formatted
            local group_status_icon="✅"
            local slots_info=""

            group_duration_int="${duration%.*}"
            group_duration_formatted="$(format_duration "${group_duration_int:-0}")"

            if [[ "$had_failure" == true ]]; then
                group_status_icon="❌"
            elif [[ "$had_tolerated" == true ]]; then
                group_status_icon="✖️ "
            fi

            # Groups with several runs also show the plain sum over them.
            if [[ -n "${slots:-}" ]]; then
                slots_info=" — slots: ${slots}"
                [[ -n "${serial_slots:-}" ]] && slots_info="${slots_info} (${serial_slots} projected over runs)"
            fi

            [[ -n "${slot_note:-}" ]] && slots_info="${slots_info} ⚠️  ${slot_note}"
            echo "  $group_status_icon $name (${group_duration_formatted})${slots_info}"
        done < "$GROUP_RESULTS_FILE"
        echo ""

        # List every individual test with its execution time and any warnings
        echo "Tests:"
        echo "------"
        while IFS='|' read -r "${RESULT_FIELDS[@]}"; do
            # Convert duration to integer (remove any decimal part)
            local duration_int
            local test_duration_formatted
            local status_icon=""
            local warning_text=""
            local class_tag=""

            duration_int="${duration%.*}"
            test_duration_formatted="$(format_duration "${duration_int:-0}")"

            # A test run on its own shows the slots it finished (a batch's
            # are on its group line).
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

            if [[ "$class" == "skipped" ]]; then
                status_icon="⏭️ "
            elif [[ "${skipped:-0}" == "1" ]]; then
                status_icon="⏭️ "
                warning_text="${warning_text} ⚠️  skipped${diagnosis#Test was skipped}"
            elif [[ "$result" == "0" ]]; then
                if [[ "$class" == "failing" || "$class" == "hanging" ]]; then
                    status_icon="☑️"
                    warning_text="${warning_text} ⚠️  unexpectedly passed (declared '$class', consider promoting it to 'may_fail')"
                elif [[ "$class" == "may_fail" ]]; then
                    status_icon="☑️"
                else
                    status_icon="✅"
                fi
            elif [[ "$class" != "passing" ]]; then
                # Tolerated failure -- doesn't count against the suite.
                status_icon="✖️ "
            else
                status_icon="❌"
            fi

            # Tag the test with its class when it's not the (default) passing one
            [[ "$class" != "passing" ]] && class_tag=" (${class})"

            # The error (see _diagnose_test_result) comes first, before any
            # warnings.
            if [[ "$class" == "skipped" ]]; then
                warning_text="${warning_text} — ${diagnosis}"
            elif [[ -n "${diagnosis:-}" && "${skipped:-0}" != "1" ]]; then
                warning_text="${warning_text} — 🛑 ${diagnosis}"
            fi

            [[ -n "${slot_note:-}" ]] && warning_text="${warning_text} ⚠️  ${slot_note}"

            # Add inline warning indicator if present
            if [[ "${has_inline_warnings:-0}" == "1" ]]; then
                warning_text="${warning_text} ⚠️  cannot inline some calls"
            fi

            # Contaminated -- this verdict rode along with a parallel batch
            # that crashed before completing, rather than an isolated run.
            if [[ "${contaminated:-0}" == "1" ]]; then
                warning_text="${warning_text} ⚠️  contaminated: the batch crashed before completing"
            fi

            # The time is a share of a parallel batch's total
            if [[ "${batch_size:-1}" -gt 1 ]]; then
                warning_text="${warning_text} ⚖️"
            fi

            echo "  $status_icon $name${class_tag} (${test_duration_formatted})${warning_text}"
        done < "$RESULTS_FILE"
        echo ""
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
    resolve_test_selection

    TEST_RESULTS_DIR="${cfg_output_dir:-$KOKKOS_ROOT/core/unit_test/nextsilicon/test_results}"
    mkdir -p "$TEST_RESULTS_DIR"

    RESULTS_FILE=$(mktemp)
    GROUP_RESULTS_FILE=$(mktemp)
    # Failure details of the tests (see _record_test_result)
    DETAILS_DIR=$(mktemp -d)
    details_count=0
    trap 'rm -rf "$RESULTS_FILE" "$GROUP_RESULTS_FILE" "$DETAILS_DIR"' EXIT

    # Individual-test counters, updated per test by _account_test_outcome
    # (failures: passing-class only).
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

    generate_reports "$cfg_suite" "$suite_duration" "$suite_total_tests" "$RESULTS_FILE"
    print_summary "$cfg_suite" "$total_groups" "$failed_groups" "$formatted_duration" \
        "$suite_total_tests" "$suite_failed_tests"

    log_info "Suite '$cfg_suite' finished in $formatted_duration: $((total_groups - failed_groups))/$total_groups group(s) passed"

    exit "$overall_status"
}

# Run main if script is executed directly
if [[ "${BASH_SOURCE[0]}" == "${0}" ]]; then
    main "$@"
fi
