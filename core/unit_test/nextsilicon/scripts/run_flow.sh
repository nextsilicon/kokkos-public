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
    
    # Execute loader_run and capture output with tee, preserving exit code
    loader_run "${loader_args_copy[@]}" -- "$test_exe" "${forwarded_copy[@]}" 2>&1 | tee -a "$log_file"
    local exit_code=${PIPESTATUS[0]}
    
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
        if nextcli application load "$saved_state_dir"; then
            local load_end_time=$(date +%s)
            local load_duration=$((load_end_time - load_start_time))
            log "SUCCESS" "LOAD-STATE" "✅ $test_name state loaded successfully (took ${load_duration}s)"
        else
            local load_end_time=$(date +%s)
            local load_duration=$((load_end_time - load_start_time))
            error "❌ $test_name state load failed (took ${load_duration}s)"
            return 1
        fi
    else
        # Normal execution: run the test
        if ! execute_test_run "$test_exe" "$base_bin" "loader_args" "forwarded" "false" "$test_name"; then
            return 1
        fi
    fi
    
    # Run second time if handoff flag is enabled
    if [[ "$handoff" == "true" ]]; then
        section_separator "Handoff ${test_name}"
        if ! wait_for_handoff; then
            error "Failed to wait for handoff. Cannot proceed with test."
            return 1
        fi
        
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
    
    local failed=0
    
    # Run tests
    info "Running tests..."
    
    local last_idx=$((${#test_cases[@]} - 1))
    local idx=0
    
    # Execute each test case and track failures
    for test_case in "${test_cases[@]}"; do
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
    shift 10
    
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
            --load-state)
                load_state_ref="true"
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
    local load_state="false"
    local test_type="app"  # test, app, application, bench
    local gtest_format="xml"  # xml or json
    
    # Parse arguments
    parse_arguments output_dir build_dir test_cases extra_args handoff no_systemd test_type gtest_format no_hardware load_state "$@"
    
    info "Test results will be saved in: $output_dir"
    info "Using build directory: $build_dir"
    
    # Export output directory for nextsystemd log
    export OUTPUT_DIR="$output_dir"
    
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
    shutdown_systemd "$no_systemd"
    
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