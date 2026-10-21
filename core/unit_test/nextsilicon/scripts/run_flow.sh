#!/bin/bash

# ============================================================
# RUN FLOW EXECUTION SCRIPT
# ============================================================
# Manages and runs test execution flows, invoking the NextSilicon hardware and test system.
# Used as the backend for nextqa_runner.sh for actual test execution and reporting.
#
# Source the nextsystemd runner functions
source "$(dirname "$0")/hw_setup.sh"

# Source logging utilities
source "$(dirname "$0")/log_utils.sh"
LOG_COMPONENT="TEST"

# Compatibility wrapper functions for existing code
info() { LOG_COMPONENT="TEST" log_info "$@"; }
error() { LOG_COMPONENT="TEST" log_error "$@"; }
info_test() { LOG_COMPONENT="EXEC" log_info "$@"; }
info_nextloader() { LOG_COMPONENT="NEXT-LOADER" log_info "$@"; }

# ============================================================
# TEST EXECUTION FUNCTIONS
# ============================================================

# Setup gtest filter arguments
setup_gtest_filter() {
    local name_or_filter="$1"
    local base_bin="$2"
    local gtest_format="$3"
    local is_handoff="$4"
    local -n forwarded_ref=$5  # nameref to modify the array

    if [[ "$name_or_filter" != "$base_bin" ]]; then
        forwarded_ref+=("--gtest_filter=$name_or_filter")
        info "Applying gtest filter: $name_or_filter"
    fi

    # Add gtest output argument based on handoff status
    # XML/JSON files go to xml subdirectory
    if [[ "$is_handoff" == "true" ]]; then
        forwarded_ref+=("--gtest_output=${gtest_format}:${OUTPUT_DIR}/xml/${base_bin}_handoff.${gtest_format}")
    else
        forwarded_ref+=("--gtest_output=${gtest_format}:${OUTPUT_DIR}/xml/${base_bin}.${gtest_format}")
    fi
}

# Execute a single test run
# Appends a KEY=VALUE line to the run's flow_status.txt, which test.sh
# reads to tell where and how a failed run ended (exit codes of the training
# and handoff runs, how waiting for the handoff ended). Written as events
# happen, so a run killed by its e2e timeout still leaves what it got to.
record_flow_status() {
    [[ -n "${OUTPUT_DIR:-}" ]] && echo "$1" >> "${OUTPUT_DIR}/flow_status.txt"
    return 0
}

execute_test_run() {
    local test_exe="$1"
    local base_bin="$2"
    local loader_args_ref="$3"  # name of array variable
    local forwarded_ref="$4"    # name of array variable
    local is_handoff="${5:-false}"  # optional: true if this is a handoff run
    local test_name="${6:-}"  # optional: friendly test name (extracted from OUTPUT_DIR if not provided)

    # Extract test_name from OUTPUT_DIR if not provided
    if [[ -z "$test_name" && -n "${OUTPUT_DIR:-}" ]]; then
        test_name=$(basename "$OUTPUT_DIR")
    fi
    # Fallback to base_bin if test_name is still empty
    if [[ -z "$test_name" ]]; then
        test_name="$base_bin"
    fi

    # Convert array names to actual arrays using eval with nameref-like behavior
    local -a loader_args_copy=()
    eval "loader_args_copy=(\"\${${loader_args_ref}[@]}\")"

    local -a forwarded_copy=()
    eval "forwarded_copy=(\"\${${forwarded_ref}[@]}\")"

    # Determine log file name
    local log_file="${OUTPUT_DIR:-.}/test.log"
    if [[ "$is_handoff" == "true" ]]; then
        log_file="${OUTPUT_DIR:-.}/test_handoff.log"
    fi

    # Run the test with nextloader, capturing output to log file while displaying to terminal
    info_nextloader "Executing command: nextloader ${loader_args_copy[*]} -- $test_exe ${forwarded_copy[*]}"
    info_nextloader "Test output will be saved to: $log_file"

    # Bound the handoff execution run so a kernel that deadlocks on device fails
    # the test (exit 124) instead of hanging forever. Set via
    # --handoff-timeout-secs (default 360s); the actual timeout(1) invocation
    # happens in hw_setup.sh's run_cmd, not here.
    local run_timeout_secs=""
    if [[ "$is_handoff" == "true" ]]; then
        run_timeout_secs="${HANDOFF_TIMEOUT_SECS:-360}"
    fi

    # Execute loader_run and capture output with tee, preserving exit code
    RUN_CMD_TIMEOUT_SECS="$run_timeout_secs" \
        loader_run "${loader_args_copy[@]}" -- "$test_exe" "${forwarded_copy[@]}" 2>&1 | tee -a "$log_file"
    local exit_code=${PIPESTATUS[0]}
    if [[ "$is_handoff" == "true" ]]; then
        record_flow_status "HANDOFF_EXIT=${exit_code}"
    else
        record_flow_status "TRAINING_EXIT=${exit_code}"
    fi

    # timeout(1) exits 124 when it had to kill the run. Record a durable marker in
    # the handoff log so the suite summary can flag it (like inline warnings).
    if [[ "$is_handoff" == "true" && $exit_code -eq 124 ]]; then
        echo "HANDOFF_TIMEOUT: ${test_name} exceeded handoff timeout of ${run_timeout_secs}s" >> "$log_file"
        error "⏱️  $test_name handoff timed out (limit ${run_timeout_secs}s)"
        return 1
    fi

    if [[ $exit_code -eq 0 ]]; then
        log "SUCCESS" "NEXT-LOADER" "✅ $test_name completed successfully"
        return 0
    else
        error "❌ $test_name failed"
        return 1
    fi
}

# Run a google test or application binary
run_test() {
    local test_exe="$1"   # full path
    local name_or_filter="$2"  # could be same as binary or a filter
    local handoff="$3"  # handoff flag (true/false)
    local test_type="$4"  # test type: test, app, application, bench
    local gtest_format="$5"  # gtest output format (xml or json)
    local no_hardware="$6"  # no-hardware flag (true/false)
    local load_state="$7"  # load-state flag (true/false)
    shift 7
    local -a forwarded=("$@")

    local base_bin
    base_bin="$(basename "$test_exe")"

    # Extract test_name from OUTPUT_DIR (set by test.sh via --output-dir)
    local test_name="${base_bin}"
    if [[ -n "${OUTPUT_DIR:-}" ]]; then
        test_name=$(basename "$OUTPUT_DIR")
    fi

    info "Running $test_name (spec: $name_or_filter)..."
    local loader_args=()

    # Setup loader arguments
    if [ -n "$SYSTEMD_CONF_PATH" ]; then
        loader_args+=("--cfg-file" "$SYSTEMD_CONF_PATH")
    fi

    # Pin the saved-state folder next to each test binary (like the pre-change
    # default), so all gtest filters that run against the same binary share one
    # folder instead of creating a fresh `<bin>.next-saved-state` in whatever
    # CWD the test happens to start from. Avoids ~400 duplicate folders.
    # Callers that run multiple independent groups against the same binary
    # (e.g. test.sh) can set NEXT_SAVED_STATE_SUFFIX to keep each group's
    # loader state separate instead of overwriting one shared file.
    loader_args+=("--saved-state-path" "%p${NEXT_SAVED_STATE_SUFFIX:-.next-saved-state}")

    # Determine test type
    local is_gtest=0
    local is_bench=0
    case "$test_type" in
        test)
            is_gtest=1
            ;;
        bench)
            is_bench=1
            ;;
        app|application)
            is_gtest=0
            ;;
        *)
            ;;
    esac

    # Set up benchmark output argument if test_type is bench and not already specified by the user
    if [[ $is_bench -eq 1 ]]; then
        local has_bench_out=0
        for arg in "${forwarded[@]}"; do
            if [[ "$arg" == --benchmark_out=* ]]; then
                has_bench_out=1
                break
            fi
        done
        if [[ $has_bench_out -eq 0 ]]; then
            # Attach default benchmark output in output dir
            forwarded+=("--benchmark_out=${output_dir}/${base_bin}.csv" "--benchmark_out_format=csv")
            info "No user --benchmark_out supplied; using default: --benchmark_out=${output_dir}/${base_bin}.csv --benchmark_out_format=csv"
        fi
    fi

    # Setup gtest_filter argument for both runs (main and handoff)
    local -a handoff_forwarded=("${forwarded[@]}")
    if [[ $is_gtest -eq 1 ]]; then
        setup_gtest_filter "$name_or_filter" "$base_bin" "$gtest_format" "false" forwarded
        setup_gtest_filter "$name_or_filter" "$base_bin" "$gtest_format" "true" handoff_forwarded
    fi

    # Print section header
    if [[ $is_gtest -eq 1 ]]; then
        section_separator "Executing test ${test_name}"
    elif [[ $is_bench -eq 1 ]]; then
        section_separator "Execute Benchmark ${test_name}"
        info "Google Benchmark binary; running with benchmark support"
    else
        section_separator "Executing application ${test_name}"
        info "Non-gtest binary; running without gtest flags"
    fi

    # Execute first run or load state
    if [[ "$load_state" == "true" ]]; then
        # If --load-state is set, load saved state instead of running the test
        section_separator "Loading state for ${test_name}"
        # OUTPUT_DIR is already set to the test results directory for this test
        # Construct path: core/unit_test/nextsilicon/test_results/{test_name}/saved_state
        local saved_state_dir="${OUTPUT_DIR}/saved_state"
        log "INFO" "LOAD-STATE" "📂 Loading application state from: $saved_state_dir"
        if [[ ! -d "$saved_state_dir" ]]; then
            error "❌ Saved state directory not found: $saved_state_dir"
            return 1
        fi

        # Record start time for state loading
        local load_start_time=$(date +%s)
        if nextcli application load --app "$test_exe" --saved-state-path "%p${NEXT_SAVED_STATE_SUFFIX:-.next-saved-state}" "$saved_state_dir"; then
            local load_end_time=$(date +%s)
            local load_duration=$((load_end_time - load_start_time))
            log "SUCCESS" "LOAD-STATE" "✅ $test_name state loaded successfully (took ${load_duration}s)"
        else
            local load_end_time=$(date +%s)
            local load_duration=$((load_end_time - load_start_time))
            error "❌ $test_name state load failed (took ${load_duration}s)"
            return 1
        fi

        # Run the test after state is loaded (state replaces first run + handoff wait)
        log "INFO" "LOAD-STATE" "🚀 Running test after state load..."
        if ! execute_test_run "$test_exe" "$base_bin" "loader_args" "handoff_forwarded" "true" "$test_name"; then
            error "❌ $test_name test execution after state load failed"
            return 1
        fi
        log "SUCCESS" "LOAD-STATE" "✅ $test_name test execution after state load completed"
    else
        # Normal execution: run the test
        if ! execute_test_run "$test_exe" "$base_bin" "loader_args" "forwarded" "false" "$test_name"; then
            return 1
        fi
    fi

    # Fail and skip handoff if first run had zero tests
    if grep -qF "[==========] 0 tests from 0 test suites ran." "${OUTPUT_DIR:-.}/test.log" 2>/dev/null; then
        error "❌ $test_name: 0 tests from 0 test suites ran"
        return 1
    fi

    # Run second time if handoff flag is enabled
    if [[ "$handoff" == "true" ]]; then
        section_separator "Handoff ${test_name}"
        if ! wait_for_handoff; then
            record_flow_status "WAIT_HANDOFF=${WAIT_HANDOFF_RESULT}"
            error "Failed to wait for handoff. Cannot proceed with test."
            return 1
        fi
        record_flow_status "WAIT_HANDOFF=${WAIT_HANDOFF_RESULT}"

        log_info "Training run for $test_name complete; starting handoff run"

        if [[ "$no_hardware" == "true" ]]; then
            # If --no-hardware is set, save state instead of running handoff execution
            log "INFO" "SAVE-STATE" "💾 Saving application state (skipping handoff execution)..."
            # OUTPUT_DIR is already set to the test results directory for this test
            # Construct path: core/unit_test/nextsilicon/test_results/{test_name}/saved_state
            local saved_state_dir="${OUTPUT_DIR}/saved_state"
            mkdir -p "$saved_state_dir"
            log "INFO" "SAVE-STATE" "Saving to: $saved_state_dir"
            if nextcli application save "$saved_state_dir"; then
                log "SUCCESS" "SAVE-STATE" "✅ $test_name state saved successfully"
            else
                error "❌ $test_name state save failed"
                return 1
            fi
        else
            # Normal handoff execution
            log "INFO" "HANDOFF" "🔄 Running handoff execution (second run for optimization)..."
            if ! execute_test_run "$test_exe" "$base_bin" "loader_args" "handoff_forwarded" "true" "$test_name"; then
                error "❌ $test_name handoff execution failed"
                return 1
            fi
            log "SUCCESS" "HANDOFF" "✅ $test_name handoff execution completed successfully"
        fi
    fi

    return 0
}

# ============================================================
# TEST SUITE EXECUTION FUNCTIONS
# ============================================================

# Parse forwarded arguments and test cases
parse_test_arguments() {
    local -n forwarded_args_ref=$1
    local -n test_cases_ref=$2
    shift 2

    local parsing_forwarded=0

    # Parse arguments using special markers to separate forwarded args from test cases
    for arg in "$@"; do
        if [[ "$arg" == "__FORWARDED_ARGS_START__" ]]; then
            parsing_forwarded=1
            continue
        elif [[ "$arg" == "__FORWARDED_ARGS_END__" ]]; then
            parsing_forwarded=0
            continue
        fi

        # Route arguments to appropriate array based on current parsing state
        if [[ $parsing_forwarded -eq 1 ]]; then
            forwarded_args_ref+=("$arg")
        else
            test_cases_ref+=("$arg")
        fi
    done
}

# Merge every gtest filter targeting the same binary into one combined
# filter (GoogleTest joins positive patterns with ':'). Used to batch
# --name filters into a single run in the save-state-only flow, so the
# optimizer sees all requested tests at once instead of once per filter.
#
# NOTE: does not handle filters that already contain a negative pattern
# (e.g. "Foo.*-Foo.Bad") -- joining several of those with ':' would produce
# an invalid combined filter, since only the first '-' in the whole string
# separates positive from negative patterns.
combine_gtest_filters() {
    local -n input_cases_ref=$1
    local -n output_cases_ref=$2

    local -A filters_by_bin=()
    local -A run_all_bin=()
    local -a bin_order=()

    for test_case in "${input_cases_ref[@]}"; do
        local bin="${test_case%%:*}"
        local filter="${test_case#*:}"

        if [[ -z "${filters_by_bin[$bin]+x}" ]]; then
            bin_order+=("$bin")
            filters_by_bin[$bin]=""
        fi

        if [[ "$filter" == "$bin" ]]; then
            # Sentinel for "no filter, run everything" (see nextqa_runner.sh
            # build_test_cases). Already covers any other filter for this
            # binary, so it wins over any specific filters collected so far.
            run_all_bin[$bin]=1
        elif [[ ":${filters_by_bin[$bin]}:" != *":${filter}:"* ]]; then
            filters_by_bin[$bin]+="${filters_by_bin[$bin]:+:}${filter}"
        fi
    done

    for bin in "${bin_order[@]}"; do
        if [[ -n "${run_all_bin[$bin]:-}" || -z "${filters_by_bin[$bin]}" ]]; then
            output_cases_ref+=("${bin}:${bin}")
        else
            output_cases_ref+=("${bin}:${filters_by_bin[$bin]}")
        fi
    done
}

# Reset systemd between tests
reset_systemd_between_tests() {
    local idx="$1"
    local last_idx="$2"
    local no_systemd="$3"

    # Reset systemd between tests (skip after last test)
    if [ $idx -lt $last_idx ] && [ "$no_systemd" != "true" ]; then
        info "Resetting systemd before next test..."
        systemd_soft_reset
        if ! wait_for_systemd_ready; then
            error "Failed to reset systemd. Cannot proceed with test."
            return 1
        fi
        sleep 1  # Allow system to stabilize
    fi
}

# Run all tests in the suite
run_all_tests() {
    local build_dir="$1"
    local output_dir="$2"
    local handoff="$3"
    local test_type="$4"
    local gtest_format="$5"
    local no_hardware="$6"
    local load_state="$7"
    shift 7

    # Parse forwarded arguments
    local -a forwarded_args=()
    local -a test_cases=()
    parse_test_arguments forwarded_args test_cases "$@"

    # Save-state flow (handoff + no-hardware + host-only) never touches real
    # hardware -- it just needs the optimizer to have seen all requested
    # tests before state is saved. Batch every gtest filter targeting the
    # same binary into a single run so the optimizer can work over them
    # together instead of resetting systemd and waiting for handoff once per
    # --name filter.
    local -a effective_test_cases=("${test_cases[@]}")
    if [[ "$test_type" == "test" && "$handoff" == "true" && "$no_hardware" == "true" && "${HOST_ONLY:-false}" == "true" ]]; then
        effective_test_cases=()
        combine_gtest_filters test_cases effective_test_cases
        info "Save-state flow (host-only, no-hardware, handoff): batching ${#test_cases[@]} test filter(s) into ${#effective_test_cases[@]} run(s)"
    fi

    local failed=0

    # Run tests
    info "Running tests..."

    local last_idx=$((${#effective_test_cases[@]} - 1))
    local idx=0

    # Execute each test case and track failures
    for test_case in "${effective_test_cases[@]}"; do
        # Split test_case into executable name and test filter (format: "binary:filter")
        local test_exe="${test_case%%:*}"
        local test_name="${test_case#*:}"
        if ! run_test "$build_dir/$test_exe" "$test_name" "$handoff" "$test_type" "$gtest_format" "$no_hardware" "$load_state" "${forwarded_args[@]}"; then
            ((failed++))
        fi

        reset_systemd_between_tests $idx $last_idx "$no_systemd"
        ((idx++))
    done

    info "Finished tests."

    # Return number of failed tests
    return $failed
}

# ============================================================
# ARGUMENT PARSING FUNCTIONS
# ============================================================

# Parse command line arguments
parse_arguments() {
    local -n output_dir_ref=$1
    local -n build_dir_ref=$2
    local -n test_cases_ref=$3
    local -n extra_args_ref=$4
    local -n handoff_ref=$5
    local -n no_systemd_ref=$6
    local -n test_type_ref=$7
    local -n gtest_format_ref=$8
    local -n no_hardware_ref=$9
    local -n load_state_ref=${10}
    local -n keep_nextsystemd_ref=${11}
    local -n host_only_ref=${12}
    local -n reset_only_ref=${13}
    shift 13

    while [[ $# -gt 0 ]]; do
        case $1 in
            --output-dir)
                output_dir_ref="$2"
                shift 2
                ;;
            --build-dir)
                build_dir_ref="$2"
                shift 2
                ;;
            --conf-path)
                SYSTEMD_CONF_PATH="$2"
                shift 2
                ;;
            --test)
                test_cases_ref+=("$2")
                shift 2
                ;;
            --extra-arg)
                extra_args_ref+=("$2")
                shift 2
                ;;
            --handoff)
                handoff_ref="true"
                shift
                ;;
            --no-systemd)
                no_systemd_ref="true"
                shift
                ;;
            --no-hardware)
                no_hardware_ref="true"
                shift
                ;;
            --host-only)
                host_only_ref="true"
                shift
                ;;
            --load-state)
                load_state_ref="true"
                shift
                ;;
            --keep-nextsystemd)
                keep_nextsystemd_ref="true"
                shift
                ;;
            --reset-only)
                reset_only_ref="true"
                shift
                ;;
            --test-type)
                test_type_ref="$2"
                shift 2
                ;;
            --gtest-format)
                gtest_format_ref="$2"
                shift 2
                ;;
            --cfg-logs)
                NEXTSILICON_LOGS_CONFIG="true"
                shift
                ;;
            --handoff-timeout-secs)
                HANDOFF_TIMEOUT_SECS="$2"
                shift 2
                ;;
            *)
                error "Unknown option: $1"
                exit 1
                ;;
        esac
    done
}

# ============================================================
# SYSTEMD MANAGEMENT FUNCTIONS
# ============================================================

# Start systemd with configuration
start_systemd_with_config() {
    local systemd_conf_path="$1"
    local no_systemd="$2"
    local output_dir="$3"
    local nextsilicon_logs_config="$4"


    if [ -n "$systemd_conf_path" ]; then
        info "Using systemd configuration file: $systemd_conf_path"
    else
        info "Using default systemd configuration"
    fi

    # Start systemd if not disabled
    if [ "$no_systemd" != "true" ]; then
        section_separator "Starting nextsystemd"

        local log_cfg_arg=""

        # Only use log config if nextsilicon_logs_config is true
        if [ "$nextsilicon_logs_config" = "true" ]; then
           local cfg_logs="true"
        fi

        # Use output_dir if provided, otherwise use TEST_OUTPUT_DIR or current directory
        #local storage_path="${NEXT_BATCH_JOB_OUTPUT_DIR:-${TEST_OUTPUT_DIR:-.}}"
        if ! start_systemd true "$cfg_logs"; then
            error "Failed to start systemd. Cannot proceed with tests."
            exit 1
        fi
    else
        info "Skipping systemd startup (--no-systemd flag set)"

        # Soft-reset the already-running nextsystemd so it has no stale optimization
        # state or residual InfluxDB telemetry. Without this, the optimizer may process
        # old telemetry and cycle OPTIMIZING→IDLE before the current test's telemetry
        # is picked up, causing wait_for_handoff to fail prematurely.
        section_separator "Resetting existing nextsystemd"
        systemd_soft_reset
    fi
}

# Shutdown systemd
shutdown_systemd() {
    local no_systemd="$1"

    section_separator "Cleanup"

    # Shutdown systemd if not disabled
    if [ "$no_systemd" != "true" ]; then
        section_separator "Shutting down nextsystemd"
        systemd_shutdown
    else
        info "Skipping systemd shutdown (--no-systemd flag set)"
    fi
}

# ============================================================
# REPORTING FUNCTIONS
# ============================================================

# Parse timestamp from log line and convert to seconds since epoch
parse_timestamp() {
    local line="$1"
    # Extract timestamp in format [2026-01-06 12:09:38.474]
    if [[ "$line" =~ \[([0-9]{4}-[0-9]{2}-[0-9]{2})\ ([0-9]{2}):([0-9]{2}):([0-9]{2})\.([0-9]{3})\] ]]; then
        local date_str="${BASH_REMATCH[1]}"
        local hour="${BASH_REMATCH[2]}"
        local minute="${BASH_REMATCH[3]}"
        local second="${BASH_REMATCH[4]}"
        local millisecond="${BASH_REMATCH[5]}"
        # Convert to seconds since epoch (using date command)
        local datetime_str="${date_str} ${hour}:${minute}:${second}"
        # Try different date command formats for different systems
        local epoch=$(date -d "$datetime_str" +%s 2>/dev/null || \
                     date -j -f "%Y-%m-%d %H:%M:%S" "$datetime_str" +%s 2>/dev/null || \
                     gdate -d "$datetime_str" +%s 2>/dev/null)
        if [[ -n "$epoch" && "$epoch" =~ ^[0-9]+$ ]]; then
            # Add milliseconds as decimal
            echo "${epoch}.${millisecond}"
        fi
    fi
}

# Format duration in seconds to human-readable format
format_duration_seconds() {
    local total_seconds=$1
    local hours=$((total_seconds / 3600))
    local minutes=$(((total_seconds % 3600) / 60))
    local seconds=$((total_seconds % 60))
    local ms=$(echo "$1" | awk -F. '{print int($2/100)}')

    if [[ $hours -gt 0 ]]; then
        printf "%dh %dm %ds" "$hours" "$minutes" "$seconds"
    elif [[ $minutes -gt 0 ]]; then
        printf "%dm %ds" "$minutes" "$seconds"
    else
        printf "%ds" "$seconds"
    fi
}

# Calculate time difference in seconds
time_diff() {
    local start="$1"
    local end="$2"
    # Use awk for floating point arithmetic
    echo "$start $end" | awk '{printf "%.3f", $2 - $1}'
}

# Adds two durations in seconds (an empty first one counts as 0)
add_time() {
    echo "${1:-0} $2" | awk '{printf "%.3f", $1 + $2}'
}

# Generate timing breakdown from nextsystemd.log
generate_timing_breakdown() {
    local output_dir="${OUTPUT_DIR:-.}"

    # Determine log file name based on flags (same logic as in hw_setup.sh)
    local log_suffix=".log"
    local breakdown_suffix=".log"
    if [[ "${NO_HARDWARE:-false}" == "true" ]]; then
        log_suffix="_no_hw.log"
        breakdown_suffix="_no_hw.log"
    elif [[ "${LOAD_STATE:-false}" == "true" ]]; then
        log_suffix="_load_state.log"
        breakdown_suffix="_load_state.log"
    fi

    local log_file="${output_dir}/nextsystemd${log_suffix}"
    local breakdown_file="${output_dir}/timing_breakdown${breakdown_suffix}"

    if [[ ! -f "$log_file" ]]; then
        info "Log file not found: $log_file, skipping timing breakdown"
        return 0
    fi

    info "Analyzing $(basename "$log_file") for timing breakdown..."

    # Initialize phase timestamps
    local startup_start=""
    local startup_end=""
    local ir_start=""
    local ir_end=""
    local optimizer_start=""
    local optimizer_end=""
    local optimizer_seg_start="" optimizer_total=""
    local projection_start=""
    local projection_end=""
    local projection_seg_start="" projection_total="" projection_rounds=0
    local handoff_start=""
    local handoff_end=""
    local shutdown_start=""
    local shutdown_end=""

    # Initialize additional metadata
    local num_slots=""
    local saved_state_size=""

    # Read log file and find phase boundaries
    while IFS= read -r line; do
        local timestamp=$(parse_timestamp "$line")
        if [[ -z "$timestamp" ]]; then
            continue
        fi

        # Startup phase: from first line to "Applied system config successfully (region init only)"
        if [[ -z "$startup_start" ]]; then
            startup_start="$timestamp"
        fi

        if [[ "$line" =~ "Applied system config successfully" ]] && [[ "$line" =~ "region init only" ]]; then
            startup_end="$timestamp"
        fi

        # IR extraction phase
        if [[ "$line" =~ "Started IR extraction" ]]; then
            ir_start="$timestamp"
        fi
        if [[ "$line" =~ "Finished IR extraction" ]]; then
            ir_end="$timestamp"
        fi

        # Optimizer phase: from "Started the DeviceCodeScheduler" to "Started projection"
        if [[ "$line" =~ "Started the DeviceCodeScheduler" ]]; then
            optimizer_start="$timestamp"
            optimizer_seg_start="$timestamp"
        fi

        # Projection phase: from "Started projection" to "Applied system config successfully" (second occurrence, not region init only)
        # When slots fail to converge, the orchestrator recompiles and
        # projects again: the time from "Requested a recompilation" to the
        # next "Started projection" is optimizer time again. Both phases are
        # summed over all rounds; From/To span the first to the last round.
        if [[ "$line" =~ "Started projection" ]]; then
            if [[ -n "$optimizer_seg_start" ]]; then
                optimizer_total=$(add_time "$optimizer_total" "$(time_diff "$optimizer_seg_start" "$timestamp")")
                optimizer_seg_start=""
            fi
            optimizer_end="$timestamp"
            [[ -z "$projection_start" ]] && projection_start="$timestamp"
            projection_seg_start="$timestamp"
            projection_rounds=$((projection_rounds + 1))
        fi
        if [[ "$line" =~ "Requested a recompilation" ]] && [[ -n "$projection_seg_start" ]]; then
            projection_total=$(add_time "$projection_total" "$(time_diff "$projection_seg_start" "$timestamp")")
            projection_seg_start=""
            optimizer_seg_start="$timestamp"
        fi

        # Number of slots: count the slots that actually finished projection
        # ('Finished projection for slot "slot_N" (i/n)', logged only for a
        # slot whose projection and CBU image build both succeeded), not the
        # N of "Starting projection for N slots", which is how many slots
        # were *requested* and stays the same even when some of them fail.
        # num_slots stays empty if projection never started at all. A slot
        # that fails to converge triggers a recompilation and another
        # projection round (reusing slot names); only the last round is
        # applied, so restart the count on every "Starting projection".
        if [[ "$line" == *"Starting projection for "*" slots"* ]]; then
            num_slots=0
        fi
        if [[ "$line" == *'Finished projection for slot "'* ]]; then
            num_slots=$(( ${num_slots:-0} + 1 ))
        fi

        # Check for "Applied system config successfully" without "(region init only)" - this is the projection end and handoff start
        if [[ "$line" =~ "Applied system config successfully" ]] && [[ ! "$line" =~ "region init only" ]]; then
            projection_end="$timestamp"
            if [[ -n "$projection_seg_start" ]]; then
                projection_total=$(add_time "$projection_total" "$(time_diff "$projection_seg_start" "$timestamp")")
                projection_seg_start=""
            fi
            # Also set handoff_start at the same time (marks start of handoff phase)
            handoff_start="$timestamp"
        fi

        # Handoff phase: from "Applied system config successfully" to "SIGTERM received; nextsystemd stopping"
        if [[ "$line" =~ "nextsystemd stopping" ]]; then
            handoff_end="$timestamp"
            shutdown_start="$timestamp"
        fi

        # Shutdown phase: from "SIGTERM received; nextsystemd stopping" to end
        shutdown_end="$timestamp"

    done < "$log_file"

    # Calculate saved_state folder size if it exists
    local saved_state_dir="${output_dir}/saved_state"
    if [[ -d "$saved_state_dir" ]]; then
        # Use du to get size in human-readable format, then extract just the size
        saved_state_size=$(du -sbh "$saved_state_dir" 2>/dev/null | cut -f1)
    fi

    # Write timing breakdown
    {
        echo "Timing Breakdown Analysis"
        echo "========================"
        echo ""
        echo "Generated from: $(basename "$log_file")"

        # Display metadata
        if [[ -n "$num_slots" ]]; then
            echo "Number of slots: $num_slots"
        fi

        if [[ -n "$saved_state_size" ]]; then
            echo "Saved state folder size: $saved_state_size"
        fi

        echo ""

        # Calculate and display each phase
        if [[ -n "$startup_start" && -n "$startup_end" ]]; then
            local duration=$(time_diff "$startup_start" "$startup_end")
            local duration_int=${duration%.*}
            local formatted=$(format_duration_seconds "$duration_int")
            echo "1. nextsystemd Startup"
            echo "   Duration: ${formatted} (${duration}s)"
            local start_date=$(date -d "@${startup_start%.*}" '+%Y-%m-%d %H:%M:%S' 2>/dev/null || date -r "${startup_start%.*}" '+%Y-%m-%d %H:%M:%S' 2>/dev/null || echo "N/A")
            local end_date=$(date -d "@${startup_end%.*}" '+%Y-%m-%d %H:%M:%S' 2>/dev/null || date -r "${startup_end%.*}" '+%Y-%m-%d %H:%M:%S' 2>/dev/null || echo "N/A")
            echo "   From: $start_date"
            echo "   To:   $end_date"
            echo ""
        fi

        # Phase 2: IR Extraction (normal mode) or Load State (--load-state mode)
        if [[ "${LOAD_STATE:-false}" == "true" ]]; then
            # Load State: from startup_end to handoff_start
            if [[ -n "$startup_end" && -n "$handoff_start" ]]; then
                local duration=$(time_diff "$startup_end" "$handoff_start")
                local duration_int=${duration%.*}
                local formatted=$(format_duration_seconds "$duration_int")
                echo "2. Load State"
                echo "   Duration: ${formatted} (${duration}s)"
                local start_date=$(date -d "@${startup_end%.*}" '+%Y-%m-%d %H:%M:%S' 2>/dev/null || date -r "${startup_end%.*}" '+%Y-%m-%d %H:%M:%S' 2>/dev/null || echo "N/A")
                local end_date=$(date -d "@${handoff_start%.*}" '+%Y-%m-%d %H:%M:%S' 2>/dev/null || date -r "${handoff_start%.*}" '+%Y-%m-%d %H:%M:%S' 2>/dev/null || echo "N/A")
                echo "   From: $start_date"
                echo "   To:   $end_date"
                echo ""
            fi
        elif [[ -n "$ir_start" && -n "$ir_end" ]]; then
            # Normal mode: IR Extraction
            local duration=$(time_diff "$ir_start" "$ir_end")
            local duration_int=${duration%.*}
            local formatted=$(format_duration_seconds "$duration_int")
            echo "2. IR Extraction"
            echo "   Duration: ${formatted} (${duration}s)"
            local start_date=$(date -d "@${ir_start%.*}" '+%Y-%m-%d %H:%M:%S' 2>/dev/null || date -r "${ir_start%.*}" '+%Y-%m-%d %H:%M:%S' 2>/dev/null || echo "N/A")
            local end_date=$(date -d "@${ir_end%.*}" '+%Y-%m-%d %H:%M:%S' 2>/dev/null || date -r "${ir_end%.*}" '+%Y-%m-%d %H:%M:%S' 2>/dev/null || echo "N/A")
            echo "   From: $start_date"
            echo "   To:   $end_date"
            echo ""
        fi

        if [[ -n "$optimizer_start" && -n "$optimizer_end" ]]; then
            local duration=${optimizer_total:-$(time_diff "$optimizer_start" "$optimizer_end")}
            local duration_int=${duration%.*}
            local formatted=$(format_duration_seconds "$duration_int")
            echo "3. Optimizer"
            echo "   Duration: ${formatted} (${duration}s)"
            local start_date=$(date -d "@${optimizer_start%.*}" '+%Y-%m-%d %H:%M:%S' 2>/dev/null || date -r "${optimizer_start%.*}" '+%Y-%m-%d %H:%M:%S' 2>/dev/null || echo "N/A")
            local end_date=$(date -d "@${optimizer_end%.*}" '+%Y-%m-%d %H:%M:%S' 2>/dev/null || date -r "${optimizer_end%.*}" '+%Y-%m-%d %H:%M:%S' 2>/dev/null || echo "N/A")
            echo "   From: $start_date"
            echo "   To:   $end_date"
            echo ""
        fi

        if [[ -n "$projection_start" && -n "$projection_end" ]]; then
            local duration=${projection_total:-$(time_diff "$projection_start" "$projection_end")}
            local duration_int=${duration%.*}
            local formatted=$(format_duration_seconds "$duration_int")
            echo "4. Projection"
            echo "   Duration: ${formatted} (${duration}s)"
            if [[ "$projection_rounds" -gt 1 ]]; then
                echo "   Rounds: ${projection_rounds} (slots failed to converge and were recompiled; recompilation counted as optimizer time)"
            fi
            local start_date=$(date -d "@${projection_start%.*}" '+%Y-%m-%d %H:%M:%S' 2>/dev/null || date -r "${projection_start%.*}" '+%Y-%m-%d %H:%M:%S' 2>/dev/null || echo "N/A")
            local end_date=$(date -d "@${projection_end%.*}" '+%Y-%m-%d %H:%M:%S' 2>/dev/null || date -r "${projection_end%.*}" '+%Y-%m-%d %H:%M:%S' 2>/dev/null || echo "N/A")
            echo "   From: $start_date"
            echo "   To:   $end_date"
            echo ""
        fi

        if [[ -n "$handoff_start" && -n "$handoff_end" ]]; then
            local duration=$(time_diff "$handoff_start" "$handoff_end")
            local duration_int=${duration%.*}
            local formatted=$(format_duration_seconds "$duration_int")
            # Phase 5: Handoff (normal mode) or Save State (--no-hardware mode)
            if [[ "${NO_HARDWARE:-false}" == "true" ]]; then
                echo "5. Save State"
            else
                echo "5. Handoff"
            fi
            echo "   Duration: ${formatted} (${duration}s)"
            local start_date=$(date -d "@${handoff_start%.*}" '+%Y-%m-%d %H:%M:%S' 2>/dev/null || date -r "${handoff_start%.*}" '+%Y-%m-%d %H:%M:%S' 2>/dev/null || echo "N/A")
            local end_date=$(date -d "@${handoff_end%.*}" '+%Y-%m-%d %H:%M:%S' 2>/dev/null || date -r "${handoff_end%.*}" '+%Y-%m-%d %H:%M:%S' 2>/dev/null || echo "N/A")
            echo "   From: $start_date"
            echo "   To:   $end_date"
            echo ""
        fi

        if [[ -n "$shutdown_start" && -n "$shutdown_end" ]]; then
            local duration=$(time_diff "$shutdown_start" "$shutdown_end")
            local duration_int=${duration%.*}
            local formatted=$(format_duration_seconds "$duration_int")
            echo "6. System Shutdown"
            echo "   Duration: ${formatted} (${duration}s)"
            local start_date=$(date -d "@${shutdown_start%.*}" '+%Y-%m-%d %H:%M:%S' 2>/dev/null || date -r "${shutdown_start%.*}" '+%Y-%m-%d %H:%M:%S' 2>/dev/null || echo "N/A")
            local end_date=$(date -d "@${shutdown_end%.*}" '+%Y-%m-%d %H:%M:%S' 2>/dev/null || date -r "${shutdown_end%.*}" '+%Y-%m-%d %H:%M:%S' 2>/dev/null || echo "N/A")
            echo "   From: $start_date"
            echo "   To:   $end_date"
            echo ""
        fi

        # Total time
        if [[ -n "$startup_start" && -n "$shutdown_end" ]]; then
            local total_duration=$(time_diff "$startup_start" "$shutdown_end")
            local total_duration_int=${total_duration%.*}
            local total_formatted=$(format_duration_seconds "$total_duration_int")
            echo "Total Execution Time"
            echo "   Duration: ${total_formatted} (${total_duration}s)"
            local start_date=$(date -d "@${startup_start%.*}" '+%Y-%m-%d %H:%M:%S' 2>/dev/null || date -r "${startup_start%.*}" '+%Y-%m-%d %H:%M:%S' 2>/dev/null || echo "N/A")
            local end_date=$(date -d "@${shutdown_end%.*}" '+%Y-%m-%d %H:%M:%S' 2>/dev/null || date -r "${shutdown_end%.*}" '+%Y-%m-%d %H:%M:%S' 2>/dev/null || echo "N/A")
            echo "   From: $start_date"
            echo "   To:   $end_date"
        fi
    } > "$breakdown_file"

    info "Timing breakdown generated: $breakdown_file"

    # Write machine-readable timing data for JUnit XML
    local timing_data_file="${output_dir}/timing_data.txt"
    {
        # Calculate durations and write in key=value format
        if [[ -n "$startup_start" && -n "$startup_end" ]]; then
            local duration=$(time_diff "$startup_start" "$startup_end")
            echo "nextsystemd_startup_time=${duration}"
        fi

        if [[ "${LOAD_STATE:-false}" == "true" ]]; then
            # Load State: from startup_end to handoff_start
            if [[ -n "$startup_end" && -n "$handoff_start" ]]; then
                local duration=$(time_diff "$startup_end" "$handoff_start")
                echo "ir_extraction_time=${duration}"
            fi
        elif [[ -n "$ir_start" && -n "$ir_end" ]]; then
            # Normal mode: IR Extraction
            local duration=$(time_diff "$ir_start" "$ir_end")
            echo "ir_extraction_time=${duration}"
        fi

        if [[ -n "$optimizer_start" && -n "$optimizer_end" ]]; then
            local duration=${optimizer_total:-$(time_diff "$optimizer_start" "$optimizer_end")}
            echo "optimizer_time=${duration}"
        fi

        if [[ -n "$projection_start" && -n "$projection_end" ]]; then
            local duration=${projection_total:-$(time_diff "$projection_start" "$projection_end")}
            echo "projection_time=${duration}"
        fi

        if [[ -n "$handoff_start" && -n "$handoff_end" ]]; then
            local duration=$(time_diff "$handoff_start" "$handoff_end")
            echo "handoff_time=${duration}"
        fi

        if [[ -n "$shutdown_start" && -n "$shutdown_end" ]]; then
            local duration=$(time_diff "$shutdown_start" "$shutdown_end")
            echo "system_shutdown_time=${duration}"
        fi

        if [[ -n "$num_slots" ]]; then
            echo "number_of_slots=${num_slots}"
        fi
    } > "$timing_data_file"

    info "Timing data file generated: $timing_data_file"
}

# Print test summary
print_test_summary() {
    local total_tests="$1"
    local failed_tests="$2"
    local output_dir="$3"

    echo ""
    echo "Test Summary:"
    echo "============="
    echo "Total tests: $total_tests"
    echo "Failed tests: $failed_tests"

    if [ $total_tests -gt 0 ]; then
        echo "Success rate: $(( (total_tests - failed_tests) * 100 / total_tests ))%"
    fi
    echo ""

    if [ $failed_tests -eq 0 ]; then
        info "✅ All tests completed successfully"
        info "Test results are in: $output_dir"
        return 0
    else
        error "❌ $failed_tests out of $total_tests test(s) failed"
        error "Check test results in: $output_dir"
        return 1
    fi
}

# ============================================================
# MAIN FUNCTION
# ============================================================

main() {
    local output_dir="test_results"
    local build_dir="build"
    local test_cases=()
    local -a extra_args=()
    local handoff="false"
    local no_systemd="false"
    local no_hardware="false"
    local host_only="false"
    local load_state="false"
    local keep_nextsystemd="false"
    local test_type="app"  # test, app, application, bench
    local gtest_format="xml"  # xml or json
    local reset_only="false"

    # Parse arguments
    parse_arguments output_dir build_dir test_cases extra_args handoff no_systemd test_type gtest_format no_hardware load_state keep_nextsystemd host_only reset_only "$@"

    # If this script is signaled (e.g. by nextqa_runner.sh's e2e timeout),
    # nextsystemd -- in the same process group -- gets that same signal
    # directly and starts its own graceful shutdown, but timeout(1) only
    # waits on *this* process to reap it; it does not wait for nextsystemd
    # to actually finish exiting. Without this trap, this script would die
    # to the default SIGTERM action immediately, timeout(1) would return
    # right away, and the caller would move on to start a new nextsystemd
    # while the old one is still mid-shutdown and still holding its socket
    # lock. Blocking here on the same wait shutdown_systemd/systemd_shutdown
    # normally does makes timeout(1)'s wait on this process transitively
    # wait for nextsystemd's shutdown too.
    trap '
        if is_systemd_up; then
            error "Received termination signal -- shutting down nextsystemd gracefully before exiting"
            systemd_shutdown
        fi
        exit 143
    ' TERM INT

    # Reset-only mode: caller (e.g. test.sh, when it's running with an
    # externally-managed --no-systemd instance) just wants the device's
    # application state cleared between its own separate test invocations,
    # without booting/running/tearing down a whole test.
    if [[ "$reset_only" == "true" ]]; then
        systemd_soft_reset
        if ! wait_for_systemd_ready; then
            error "Failed to reset systemd."
            exit 1
        fi
        info "Systemd reset complete."
        exit 0
    fi

    info "Test results will be saved in: $output_dir"
    info "Using build directory: $build_dir"

    # Export output directory for nextsystemd log
    export OUTPUT_DIR="$output_dir"
    # Start this run's flow status and test logs afresh (see
    # record_flow_status; the logs are appended to as the run goes)
    if mkdir -p "${OUTPUT_DIR}" 2>/dev/null; then
        : > "${OUTPUT_DIR}/flow_status.txt" 2>/dev/null || true
        rm -f "${OUTPUT_DIR}/test.log" "${OUTPUT_DIR}/test_handoff.log" 2>/dev/null || true
    fi

    # Export flags for log file naming
    export NO_HARDWARE="$no_hardware"
    export HOST_ONLY="$host_only"
    export LOAD_STATE="$load_state"

    # Determine if nextsilicon logs config should be used (default: false, can be set by --cfg-logs or environment variable)
    local nextsilicon_logs_config="${NEXTSILICON_LOGS_CONFIG:-false}"

    # Start systemd with configuration
    start_systemd_with_config "$SYSTEMD_CONF_PATH" "$no_systemd" "$output_dir" "$nextsilicon_logs_config"

    # Change to output directory before running tests
    cd "$output_dir"

    # Run tests and capture overall status
    section_separator "Starting test execution"
    info "Starting test execution..."

    # Run all tests using the run_all_tests function with fixed absolute paths
    run_all_tests "$build_dir" "$output_dir" "$handoff" "$test_type" "$gtest_format" "$no_hardware" "$load_state" __FORWARDED_ARGS_START__ "${extra_args[@]}" __FORWARDED_ARGS_END__ "${test_cases[@]}"
    failed_tests=$?  # Get actual number of failed tests
    total_tests=${#test_cases[@]}  # Dynamic number of tests

    # Wait for any pending operations
    info "Waiting for pending operations to complete..."
    sleep 2

    # Cleanup
    if [[ "$keep_nextsystemd" == "true" ]]; then
        info "Skipping nextsystemd shutdown (--keep-nextsystemd flag set)"
    else
        shutdown_systemd "$no_systemd"
    fi

    # Generate timing breakdown from nextsystemd log after shutdown completes
    # This ensures the log file is fully written before analysis
    # Log file name depends on flags: nextsystemd.log, nextsystemd_no_hw.log, or nextsystemd_load_state.log
    generate_timing_breakdown

    # Report final status and exit
    if print_test_summary "$total_tests" "$failed_tests" "$output_dir"; then
        exit 0
    else
        exit 1
    fi
}

# Run main if script is executed directly
if [[ "${BASH_SOURCE[0]}" == "${0}" ]]; then
    main "$@"
fi
