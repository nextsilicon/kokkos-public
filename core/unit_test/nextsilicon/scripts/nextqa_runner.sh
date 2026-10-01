#!/bin/bash

# Strict mode: exit on error, unset var usage, and pipeline failure
set -euo pipefail
IFS=$'\n\t'

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
RUN_FLOW="$ROOT_DIR/scripts/run_flow.sh"

# Source logging utilities (also provides run_with_timeout, used for the
# e2e budget below)
source "$ROOT_DIR/scripts/log_utils.sh"
LOG_COMPONENT="NEXTQA-RUNNER"

# ============================================================
# NEXTQA TEST RUNNER
# ============================================================
# Universal test runner for all tests in this repository; uses run_flow.sh for execution.
# Supports advanced label selection, suite running, and integration with CI flows.
#
usage() {
    cat <<'EOF'
Usage: ./nextqa_runner.sh [OPTIONS] -- <binary_args>

Runs test binaries via scripts/run_flow.sh.

SELECTION FLAGS:
    --name TEST_BIN[:TEST_FILTER]   Add a specific test binary (optional TEST_FILTER passed as --gtest_filter)
    --tag TAG_NAME                  Include tests with specific ctest label (e.g., memory, nextapi, openmp)
    --tag TAG1/TAG2                 Include tests that have ALL specified tags (AND logic, e.g., correctness/memory)

GENERAL OPTIONS:
    --type <type>                   Specify test type (test, app (default), application, bench)
    --gtest-format <format>         GoogleTest output format (xml (default), json)
    --telemless [CONF_FILE], -t     Run systemd and loader with telemless config (default: patched_next_runtime.conf)
    --handoff [CONF_FILE]            Run each test twice for optimization testing (first run + handoff run)
                                     Optional CONF_FILE defaults to patch_handoff.conf
    --clean-output                  Disable colored output in logs
    -o, --output-dir <dir>          Output directory for test results (default: test_results)
    -b, --build-dir <dir>           Build directory where bin/ resides (overrides KOKKOS_TEST_BUILD_DIR)
    --no-systemd                    Disable systemd integration
    --keep-nextsystemd              Leave nextsystemd running after all tests complete (skip shutdown)
    --log-systemd                   Print systemd logs to terminal (default: disabled, logs only saved to file)
    --no-hardware                   Skip handoff execution and save application state instead
    --host-only                     Run nextsystemd without the device (host-only mode)
    --e2e-timeout <seconds>         Bound the whole run (systemd start/train/handoff/shutdown); 0/omitted = no bound
    --handoff-timeout <seconds>     Bound just the handoff execution phase; 0/omitted = no bound
    --cfg-logs                      Get all nextsilicon logs and dump ir to results directory
    --dump-ir                       Dump optimizer IR into <output-dir>/dump_ir, keeping only the
                                     function-identity artifacts (cgdb_surface.json, device_module_*.mlir)
    --reset-only                    Reset the (externally-managed, --no-systemd) device's
                                     application state and exit; runs no test
    -h, --help                      Show this help and exit

ENVIRONMENT:
    KOKKOS_TEST_BUILD_DIR           Default build directory when -b is not passed; if unset, build/core/unit_test (relative to cwd)

BEHAVIOR:
    • If no selection flags provided, discovers and runs all executable binaries in build/bin
    • TEST_FILTER (after colon) applies only to GoogleTest binaries
    • Non-gtest binaries ignore TEST_FILTER
    • Arguments after '--' pass directly to each test binary

EXAMPLES:
    ./core/unit_test/nextsilicon/scripts/nextqa_runner.sh --type test --name Kokkos_CoreUnitTest_NextSiliconTeamScan
    ./core/unit_test/nextsilicon/scripts/nextqa_runner.sh --telemless --name Kokkos_CoreUnitTest_NextSiliconTeamScan
    ./core/unit_test/nextsilicon/scripts/nextqa_runner.sh --handoff --name Kokkos_CoreUnitTest_NextSiliconReduceRangePolicy
    ./core/unit_test/nextsilicon/scripts/nextqa_runner.sh --type test --handoff --name Kokkos_CoreUnitTest_NextSilicon1:nextsilicon.bit_manip_popcount
    ./nextqa_runner.sh --type test --name nextapi_gtest_alloc --gtest-format json
    ./nextqa_runner.sh --type test --tag nextapi --tag memory
    ./nextqa_runner.sh --type test --tag correctness/memory
    ./nextqa_runner.sh --name next-qa_edge_cases_mem_manual_migrate -- --size 2000
    ./nextqa_runner.sh --type bench --name nextapi_benchmark_memory_migration -- --benchmark_min_time=2x --benchmark_out=results.csv --benchmark_out_format=csv

EXIT CODES:
    0   Success (all selected tests passed)
    1   Failure (any selected tests failed)
    2   CLI usage error
    3   Unknown/missing binary
    4   run_flow.sh not found
EOF
}

# Global variables
REQUESTED_SPECS=()   # Raw user-specified bin[:filter]
SELECTED_TAGS=()     # User-specified ctest labels
TELEMLESS_CONF=""
HANDOFF=0
HANDOFF_CONF=""
NO_SYSTEMD=0
NO_HARDWARE=0
HOST_ONLY=0
LOAD_STATE=0
KEEP_NEXTSYSTEMD=0
CLEAN_OUTPUT=0       # Flag to track if --clean-output was specified
OUTPUT_DIR="test_results"
BUILD_DIR="${KOKKOS_TEST_BUILD_DIR:-build/core/unit_test}"
TEST_TYPE="app"
GTEST_FORMAT="xml"
CONFIGURE_NEXTSILICON_LOGS=0
DUMP_IR=0
RESET_ONLY=0
E2E_TIMEOUT=""
HANDOFF_TIMEOUT=""

PASS_THROUGH_ARGS=() # Arguments after -- to forward to each test executable (non-gtest binaries mainly)

if [ -f "${NEXT_HOME}/$(uname -m)/bin/next_toolchain_version.txt" ]; then
    # Multi-arch (new)
    __next_home_native="${NEXT_HOME}/$(uname -m)"
else
    # Legacy
    __next_home_native="${NEXT_HOME}"
fi

# Parse command line arguments
parse_args() {
    while [[ $# -gt 0 ]]; do
        case "$1" in
            --)
                shift
                while [[ $# -gt 0 ]]; do
                    PASS_THROUGH_ARGS+=("$1")
                    shift
                done
                break
                ;;
            -h|--help)
                usage; exit 0 ;;
            --name|-n)
                [[ $# -lt 2 ]] && { log_error "--name requires an argument"; exit 2; }
                REQUESTED_SPECS+=("$2")
                shift 2
                ;;
            --tag)
                [[ $# -lt 2 ]] && { log_error "--tag requires an argument"; exit 2; }
                SELECTED_TAGS+=("$2")
                shift 2 ;;
            --type)
                [[ $# -lt 2 ]] && { log_error "--type requires an argument"; exit 2; }
                case "$2" in
                    test|app|application|bench)
                        TEST_TYPE="$2"; shift 2 ;;
                    *)
                        log_error "--type must be 'test', 'app', 'application', or 'bench'"; exit 2 ;;
                esac
                ;;
            --gtest-format)
                [[ $# -lt 2 ]] && { log_error "--gtest-format requires an argument"; exit 2; }
                case "$2" in
                    xml|json)
                        GTEST_FORMAT="$2"; shift 2 ;;
                    *)
                        log_error "--gtest-format must be 'xml' or 'json'"; exit 2 ;;
                esac
                ;;
            --telemless|-t)
                if [[ $# -ge 2 && "$2" != -* ]]; then
                    TELEMLESS_CONF="$2"; shift 2
                else
                    TELEMLESS_CONF="$ROOT_DIR/scripts/patch_telemless.conf"; shift
                fi
                ;;
            --handoff)
                HANDOFF=1
                if [[ $# -ge 2 && "$2" != -* ]]; then
                    HANDOFF_CONF="$2"; shift 2
                else
                    # Default to patch_handoff.conf if not specified
                    HANDOFF_CONF="$ROOT_DIR/scripts/patch_handoff.conf"; shift
                fi
                ;;
            --clean-output)
                CLEAN_OUTPUT=1; shift ;;
            --no-systemd)
                NO_SYSTEMD=1; shift ;;
            --no-hardware)
                NO_HARDWARE=1; shift ;;
            --host-only)
                HOST_ONLY=1; shift ;;
            --load-state)
                LOAD_STATE=1; shift ;;
            --keep-nextsystemd)
                KEEP_NEXTSYSTEMD=1; shift ;;
            --log-systemd)
                export SYSTEMD_TERMINAL_OUTPUT=1; shift ;;
            -o|--output-dir)
                [[ $# -lt 2 ]] && { log_error "--output-dir requires an argument"; exit 2; }
                OUTPUT_DIR="$2"
                shift 2 ;;
            -b|--build-dir)
                [[ $# -lt 2 ]] && { log_error "--build-dir requires an argument"; exit 2; }
                BUILD_DIR="$2"; shift 2 ;;
            --cfg-logs)
                CONFIGURE_NEXTSILICON_LOGS=1; shift ;;
            --dump-ir)
                DUMP_IR=1; shift ;;
            --reset-only)
                RESET_ONLY=1; shift ;;
            --e2e-timeout)
                [[ $# -lt 2 ]] && { log_error "--e2e-timeout requires an argument"; exit 2; }
                E2E_TIMEOUT="$2"; shift 2 ;;
            --handoff-timeout)
                [[ $# -lt 2 ]] && { log_error "--handoff-timeout requires an argument"; exit 2; }
                HANDOFF_TIMEOUT="$2"; shift 2 ;;
            *)
                log_error "Unknown option: $1"
                log_error "Try --help for usage."
                exit 2 ;;
        esac
    done
}

# Validate and set build directory paths
validate_build_dir() {
    BUILD_DIR_ABS="$(realpath "$BUILD_DIR")"
    BIN_DIR="$BUILD_DIR_ABS"

    if [[ ! -d "$BIN_DIR" ]]; then
        log_error "bin directory not found: $BIN_DIR"
        exit 3
    fi
}

# Validate run_flow.sh existence
validate_run_flow() {
    if [[ ! -x "$RUN_FLOW" ]]; then
        log_error "Cannot find run_flow.sh at $RUN_FLOW"
        exit 4
    fi
}

# Prepare output directory
prepare_output_dir() {
    # If OUTPUT_DIR is the default "test_results", generate subdirectory from tag or name
    if [[ "$OUTPUT_DIR" == "test_results" ]]; then
        local dir_name=""
        # Try to extract directory name from tags first
        if [[ ${#SELECTED_TAGS[@]} -gt 0 ]]; then
            # Use the first tag, replace slashes with underscores
            dir_name="${SELECTED_TAGS[0]//\//_}"
        # If no tags, try to extract from name
        elif [[ ${#REQUESTED_SPECS[@]} -gt 0 ]]; then
            # Use the first spec, remove filter part after colon
            dir_name="${REQUESTED_SPECS[0]%%:*}"
        fi

        # If we found a name, add it to the output directory
        if [[ -n "$dir_name" ]]; then
            OUTPUT_DIR="$ROOT_DIR/test_results/$dir_name"
        else
            OUTPUT_DIR="$ROOT_DIR/test_results/All_binaries"
        fi
    else
        # OUTPUT_DIR was explicitly provided, just make it absolute if relative
        if [[ "$OUTPUT_DIR" != /* ]]; then
            OUTPUT_DIR="$ROOT_DIR/test_results/$OUTPUT_DIR"
        fi
    fi

    # Create directory first, then resolve to absolute path
    mkdir -p "$OUTPUT_DIR"
    mkdir -p "$OUTPUT_DIR/logs"
    mkdir -p "$OUTPUT_DIR/xml"
}

# Function to dynamically get tests from ctest based on label
get_tests_by_label() {
    local label="$1"
    local build_dir="$2"
    local tests=()

    # Run ctest from build directory and parse JSON output
    local json_output
    if json_output=$(cd "$build_dir" && ctest -L "$label" --show-only=json-v1 2>/dev/null); then
        # Extract test names using jq if available, otherwise use grep/sed
        if command -v jq >/dev/null 2>&1; then
            # Parse JSON to find tests with the specified label using jq
            while IFS= read -r test_name; do
                if [[ -n "$test_name" ]]; then
                    # Test names from CMake now match binary names directly
                    tests+=("$test_name")
                fi
            done < <(echo "$json_output" | jq -r ".tests[] | select(.properties[] | select(.name == \"LABELS\") | .value[] | contains(\"$label\")) | .name" 2>/dev/null || true)
        else
            # Fallback: parse JSON manually using regex when jq is not available
            while IFS= read -r line; do
                if [[ "$line" =~ \"name\"[[:space:]]*:[[:space:]]*\"([^\"]+)\" ]]; then
                    test_name="${BASH_REMATCH[1]}"
                    # Test names from CMake now match binary names directly
                    tests+=("$test_name")
                fi
            done < <(echo "$json_output" | grep -A 20 "\"$label\"" | grep -E '"name"[[:space:]]*:')
        fi
    fi

    # Check if we found any tests
    if [[ ${#tests[@]} -eq 0 ]]; then
        log_warn "No tests found with label '$label'"
        return 1
    fi

    printf '%s\n' "${tests[@]}"
}

# Function to get tests that have ALL specified labels (AND logic)
get_tests_by_multiple_labels() {
    local labels="$1"  # slash-separated labels like "correctness/memory"
    local build_dir="$2"
    local tests=()

    # Split labels by slash
    IFS='/' read -ra LABEL_ARRAY <<< "$labels"
    local num_labels=${#LABEL_ARRAY[@]}

    if [[ $num_labels -lt 2 ]]; then
        log_error "Multiple labels expected (e.g., correctness/memory), got: $labels"
        return 1
    fi

    # Run ctest from build directory and parse JSON output
    local json_output
    if json_output=$(cd "$build_dir" && ctest --show-only=json-v1 2>/dev/null); then
        # Extract test names using jq if available, otherwise use grep/sed
        if command -v jq >/dev/null 2>&1; then
            # Parse JSON to find tests that have ALL specified labels
            # Use a simpler approach: check each test individually
            while IFS= read -r test_obj; do
                local test_name=$(echo "$test_obj" | jq -r '.name')
                local labels=$(echo "$test_obj" | jq -r '.properties[] | select(.name == "LABELS") | .value[]')

                # Check if all required labels are present
                local found_all=true
                for required_label in "${LABEL_ARRAY[@]}"; do
                    if ! echo "$labels" | grep -q "^${required_label}$"; then
                        found_all=false
                        break
                    fi
                done

                if [[ "$found_all" == true ]]; then
                    # Test names from CMake now match binary names directly
                    tests+=("$test_name")
                fi
            done < <(echo "$json_output" | jq -c '.tests[]' 2>/dev/null || true)
        else
            # Fallback: parse JSON manually for multiple labels
            local found_tests=()
            local test_name=""
            local in_test=false
            local labels_found=0

            while IFS= read -r line; do
                # Check for test name
                if [[ "$line" =~ \"name\"[[:space:]]*:[[:space:]]*\"([^\"]+)\" ]]; then
                    test_name="${BASH_REMATCH[1]}"
                    in_test=true
                    labels_found=0
                elif [[ "$in_test" == true && "$line" =~ \"LABELS\" ]]; then
                    # Check if this test has all required labels
                    for label in "${LABEL_ARRAY[@]}"; do
                        if echo "$line" | grep -q "\"$label\""; then
                            ((labels_found++))
                        fi
                    done

                    # If we found all labels, add this test
                    if [[ $labels_found -eq $num_labels ]]; then
                        # Test names from CMake now match binary names directly
                        found_tests+=("$test_name")
                    fi
                    in_test=false
                fi
            done < <(echo "$json_output")

            tests=("${found_tests[@]}")
        fi
    fi

    # Check if we found any tests
    if [[ ${#tests[@]} -eq 0 ]]; then
        log_warn "No tests found with all labels: $labels"
        return 1
    fi

    printf '%s\n' "${tests[@]}"
}

# Discover or select test binaries based on user input
discover_tests() {
    SELECTED=()
    if [[ ${#REQUESTED_SPECS[@]} -eq 0 && ${#SELECTED_TAGS[@]} -eq 0 ]]; then
        # Default discovery - find all executable binaries
        log_info "No selection flags provided, discovering all available binaries..."
        while IFS= read -r -d '' file; do
            SELECTED+=("$(basename "$file")")
        done < <(find "$BIN_DIR" -maxdepth 1 -type f -perm -u+x -print0 | sort -z)
    else
        for tag in "${SELECTED_TAGS[@]}"; do
            temp_file="/tmp/${tag//\//_}_tests.txt"  # Replace slashes with underscores for filename
            if [[ "$tag" == *"/"* ]]; then
                # Handle slash-separated tags (AND logic)
                log_info "Looking for tests with all tags: $tag"
                if get_tests_by_multiple_labels "$tag" "$BUILD_DIR_ABS" > "$temp_file"; then
                    readarray -t TAG_TESTS < "$temp_file"
                    SELECTED+=("${TAG_TESTS[@]}")
                fi
            else
                # Handle single tags (OR logic)
                if get_tests_by_label "$tag" "$BUILD_DIR_ABS" > "$temp_file"; then
                    readarray -t TAG_TESTS < "$temp_file"
                    SELECTED+=("${TAG_TESTS[@]}")
                fi
            fi
            rm -f "$temp_file"
        done
        # Add explicit specs (bin or bin:filter)
        SELECTED+=("${REQUESTED_SPECS[@]}")

        # Exit only if no tests were selected at all
        if [[ ${#SELECTED[@]} -eq 0 ]]; then
            log_error "No tests found matching the specified criteria"
            exit 1
        fi
    fi
}

# Deduplicate selected tests
deduplicate_tests() {
    FINAL_SPECS=()
    declare -A SEEN_FINAL=()  # Associative array to track already seen test specs
    for spec in "${SELECTED[@]}"; do
        [[ -z "$spec" ]] && continue
        if [[ -z "${SEEN_FINAL[$spec]:-}" ]]; then
            FINAL_SPECS+=("$spec")
            SEEN_FINAL[$spec]=1
        fi
    done
}

# Build test case arguments for run_flow.sh
build_test_cases() {
    TEST_CASES=()
    for spec in "${FINAL_SPECS[@]}"; do
        # Skip if spec looks like a flag (starts with --)
        if [[ "$spec" == --* ]]; then
            log_error "Invalid test name (looks like a flag): $spec"
            log_error "Did you forget to use --name or --tag to specify tests?"
            exit 2
        fi
        # Split spec into binary name and optional filter (format: "binary:filter")
        bin_part="${spec%%:*}"
        filter_part="${spec#*:}"
        is_filtered=0
        if [[ "$spec" != "$bin_part" ]]; then
            is_filtered=1
        fi
        if [[ ! -x "$BIN_DIR/$bin_part" ]]; then
            log_error "Test binary not found or not executable: $BIN_DIR/$bin_part"
            exit 3
        fi
        # We pass the filter part through; run_flow.sh will decide if it applies (gtest) or ignore for non-gtest.
        if [[ $is_filtered -eq 1 ]]; then
            TEST_CASES+=("--test" "$bin_part:$filter_part")
        else
            TEST_CASES+=("--test" "$bin_part:$bin_part")
        fi
    done
}

# Directory --dump-ir makes the optimizer dump into
dump_ir_dir() {
    echo "${OUTPUT_DIR}/dump_ir"
}

# Trims a --dump-ir dump down to what's needed to identify the projected
# functions: cgdb_surface.json (func_idx -> debugName/exportNames, where
# func_idx is N in the "Mill N_M" projection log lines) and
# device_module_*.mlir (functions under their MUID-prefixed mangled names).
# Everything else -- notably extracted_module_*.bc, ~250MB for a whole unit
# test binary -- is dropped.
prune_dump_ir() {
    local dir
    dir="$(dump_ir_dir)"
    [[ -d "$dir" ]] || return 0
    find "$dir" -type f ! -name 'cgdb_surface.json' ! -name 'device_module_*.mlir' -delete
    find "$dir" -mindepth 1 -type d -empty -delete
}

# Function to merge configuration patch with base runtime configuration
merge_config() {
    local patch_file="$1"
    local output_dir="$2"
    local output_filename="${3:-patched_next_runtime.conf}"
    local config_type="${4:-configuration}"
    # Optional: optimizer-pi dump-ir-folder to set in the merged config (empty = none)
    local dump_ir_folder="${5:-}"

    log_info "Merging ${config_type} patch..." >&2

    local patched_conf="$output_dir/$output_filename"
    local merge_script="${__next_home_native}/bin/merge_runtime_conf.py"

    if [[ ! -f "$merge_script" ]]; then
        log_error "merge_runtime_conf.py not found at:[$merge_script]"
        exit 1
    fi

    if [[ ! -f "$patch_file" ]]; then
        log_error "Patch file not found: $patch_file"
        exit 1
    fi

    # Create temporary patch file
    local temp_patch_file="${patch_file}.tmp"

    # Copy the base config file
    cp "$patch_file" "$temp_patch_file"

    # Run the merge with the processed patch file
    # Use venv python if available, otherwise fall back to python3
    local python_cmd="${VENV_PYTHON:-python3}"
    if ! command -v "$python_cmd" >/dev/null 2>&1; then
        python_cmd="python3"
    fi
    "$python_cmd" "$merge_script" "$temp_patch_file" "$patched_conf" >&2

    # Set dump-ir-folder via a second (recursive) merge rather than appending
    # another "optimizer-pi:" block to the patch: patches like
    # patch_handoff.conf already have that key, and YAML keeps only the last
    # duplicate, which would silently drop e.g. mlc.acceleration-threshold.
    if [[ -n "$dump_ir_folder" ]]; then
        "$python_cmd" "$merge_script" "$patched_conf" \
            "{\"optimizer-pi\": {\"dump-ir-folder\": \"${dump_ir_folder}\"}}" "$patched_conf" >&2
    fi

    # Clean up temporary file
    rm -f "$temp_patch_file"

    if [[ ! -f "$patched_conf" ]]; then
        log_error "Failed to generate patched configuration: $patched_conf"
        exit 1
    fi

    # Return the path to the patched configuration
    echo "$patched_conf"
}

# Build arguments for run_flow.sh
build_flow_args() {
    # Forward pass-through args as repeated --extra-arg options
    EXTRA_ARGS_FOR_FLOW=()
    for a in "${PASS_THROUGH_ARGS[@]}"; do
        EXTRA_ARGS_FOR_FLOW+=("--extra-arg" "$a")
    done

    FLOW_ARGS=(--build-dir "$BUILD_DIR_ABS" --output-dir "$OUTPUT_DIR" "${EXTRA_ARGS_FOR_FLOW[@]}" "${TEST_CASES[@]}")

    # --dump-ir dumps into this run's own output dir (so runs sharing a parent
    # don't overwrite each other); --cfg-logs keeps its historical shared
    # location next to it.
    local dump_ir_folder=""
    if [[ $DUMP_IR -eq 1 ]]; then
        dump_ir_folder="$(dump_ir_dir)/"
    elif [[ $CONFIGURE_NEXTSILICON_LOGS -eq 1 ]]; then
        dump_ir_folder="${OUTPUT_DIR}/../dump_ir/"
    fi

    # Add arguments based on options
    # Handle HANDOFF_CONF first (takes precedence if both are set)
    if [[ -n "$HANDOFF_CONF" ]]; then
        PATCHED_CONF=$(merge_config "$HANDOFF_CONF" "$OUTPUT_DIR" "patched_next_runtime.conf" "handoff configuration" "$dump_ir_folder")
        FLOW_ARGS+=(--conf-path "$PATCHED_CONF")
    elif [[ -n "$TELEMLESS_CONF" ]]; then
        PATCHED_CONF=$(merge_config "$TELEMLESS_CONF" "$OUTPUT_DIR" "patched_next_runtime.conf" "telemless configuration" "$dump_ir_folder")  # Merge config files
        FLOW_ARGS+=(--conf-path "$PATCHED_CONF")
    elif [[ -n "$dump_ir_folder" ]]; then
        # If --cfg-logs/--dump-ir is used without --telemless or --handoff, merge just
        # optimizer-pi's dump-ir-folder with the base runtime configuration
        local temp_patch_file="${OUTPUT_DIR}/optimizer_pi_patch.conf"
        mkdir -p "$OUTPUT_DIR"
        echo "{}" > "$temp_patch_file"
        PATCHED_CONF=$(merge_config "$temp_patch_file" "$OUTPUT_DIR" "optimizer_pi.conf" "optimizer-pi configuration" "$dump_ir_folder")
        FLOW_ARGS+=(--conf-path "$PATCHED_CONF")
        # Clean up temporary patch file
        rm -f "$temp_patch_file"
    fi
    if [[ $HANDOFF -eq 1 ]]; then
        FLOW_ARGS+=(--handoff)
    fi
    if [[ -n "$TEST_TYPE" ]]; then
        FLOW_ARGS+=(--test-type "$TEST_TYPE")
    fi
    if [[ -n "$GTEST_FORMAT" ]]; then
        FLOW_ARGS+=(--gtest-format "$GTEST_FORMAT")
    fi
    if [[ $NO_SYSTEMD -eq 1 ]]; then
        FLOW_ARGS+=(--no-systemd)
    fi
    if [[ $NO_HARDWARE -eq 1 ]]; then
        FLOW_ARGS+=(--no-hardware)
    fi
    if [[ $HOST_ONLY -eq 1 ]]; then
        FLOW_ARGS+=(--host-only)
    fi
    if [[ $LOAD_STATE -eq 1 ]]; then
        FLOW_ARGS+=(--load-state)
    fi
    if [[ $KEEP_NEXTSYSTEMD -eq 1 ]]; then
        FLOW_ARGS+=(--keep-nextsystemd)
    fi
    if [[ -n "$HANDOFF_TIMEOUT" ]]; then
        FLOW_ARGS+=(--handoff-timeout-secs "$HANDOFF_TIMEOUT")
    fi
    if [[ $CONFIGURE_NEXTSILICON_LOGS -eq 1 ]]; then
        FLOW_ARGS+=(--cfg-logs)
    fi
}

# Main function
main() {
    # Parse arguments
    parse_args "$@"

    # Export CLEAN_OUTPUT for child processes (run_flow.sh sources log_utils.sh)
    export CLEAN_OUTPUT

    # Validate build directory
    validate_build_dir

    # Validate run_flow.sh
    validate_run_flow

    if [[ "$RESET_ONLY" -eq 1 ]]; then
        "$RUN_FLOW" --reset-only
        return $?
    fi

    # Prepare output directory
    prepare_output_dir

    # Discover tests
    discover_tests

    # Deduplicate
    deduplicate_tests

    # Build test cases
    build_test_cases

    log_info "Using build dir: $BUILD_DIR_ABS"
    log_info "Running test specs:"
    printf '%s\n' "${FINAL_SPECS[@]}" ''

    # Build flow arguments
    build_flow_args

    # Publish the e2e budget as an absolute deadline so the phases *inside*
    # run_flow.sh (notably hw_setup.sh's wait_for_handoff) bound themselves by
    # the same budget instead of applying their own, stricter cap. It has to be
    # an absolute epoch rather than a duration: those phases start well after
    # this point, once systemd startup and the training run have already spent
    # part of the budget, and a duration would double-count that.
    #
    # run_flow.sh is a child process and sources hw_setup.sh, so exporting is
    # all the plumbing required.
    if [[ -n "${E2E_TIMEOUT:-}" && "${E2E_TIMEOUT}" -gt 0 ]]; then
        export E2E_DEADLINE_EPOCH=$(( $(date +%s) + E2E_TIMEOUT ))
    fi

    # Run tests, bounded by the e2e budget. kill-after is generous (60s):
    # the SIGTERM sent at the e2e deadline reaches nextsystemd too (it's in
    # this same process group), which needs real time to release
    # device/lock state gracefully -- a nextsystemd that gets SIGKILLed
    # mid-shutdown can leave state behind that breaks the *next*
    # invocation. A too-short kill-after trades a slightly slower timeout
    # for a much worse failure mode.
    #
    # With --dump-ir, a stale dump from an earlier run into the same output
    # dir is removed first, and the fresh one is pruned even if the run fails
    # (that's when it's most needed), so the run's status is kept aside.
    [[ $DUMP_IR -eq 1 ]] && rm -rf "$(dump_ir_dir)"
    local status=0
    run_with_timeout "${E2E_TIMEOUT:-}" 60s "$RUN_FLOW" "${FLOW_ARGS[@]}" || status=$?
    [[ $DUMP_IR -eq 1 ]] && prune_dump_ir
    [[ $status -eq 0 ]] || return $status

    log_info "Finished tests execution."
}

# Run main if script is executed directly
if [[ "${BASH_SOURCE[0]}" == "${0}" ]]; then
    main "$@"
fi
