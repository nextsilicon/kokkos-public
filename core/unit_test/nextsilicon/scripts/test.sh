#!/bin/bash

# Strict mode: exit on error, unset var usage, and pipeline failure
set -euo pipefail
IFS=$'\n\t'

SCRIPTS_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
KOKKOS_ROOT="$(cd "$SCRIPTS_DIR/../../../../" && pwd)"
NEXTQA_RUNNER="$SCRIPTS_DIR/nextqa_runner.sh"
TEST_SUITES_CONFIG="$SCRIPTS_DIR/test_suites.json"
REQUIREMENTS_FILE="$(cd "$SCRIPTS_DIR/.." && pwd)/requirements.txt"
VENV_DIR="$KOKKOS_ROOT/kokkos-venv"

# Source logging utilities
source "$SCRIPTS_DIR/log_utils.sh"
LOG_COMPONENT="TEST-SUITE"

# ============================================================
# TOP-LEVEL TEST SUITE RUNNER
# ============================================================
# Orchestrates predefined test suites from test_suites.json via nextqa_runner.sh.
# Entry point for CI and bulk/manual test runs.
#

usage() {
    cat <<'EOF'
Usage: ./test.sh --suite <suite_name> [OPTIONS]

Runs predefined test suites via nextqa_runner.sh.

OPTIONS:
    --suite <suite_name>    Run a specific test suite (nightly, pkg, PR)
    --output-dir <path>     Base output directory; each test writes to <path>/<test_name>
    --no-hardware           Skip handoff execution and save application state instead
    --load-state            Skip initial test run and load saved state instead
    --keep-nextsystemd      Leave nextsystemd running after the last test completes
    --host-only             Run nextsystemd without the device (host-only mode)
    -h, --help              Show this help and exit

AVAILABLE SUITES:
    nightly                 Nightly test suite with parallel and memory tests
    pkg                     Package test suite with nextapi, app, and benchmark tests
    PR                      Pull request test suite with specific gtest and handoff tests

EXAMPLES:
    ./test.sh --suite nightly
    ./test.sh --suite pkg
    ./test.sh --suite PR
    ./test.sh --suite smoke --no-hardware --host-only
    ./test.sh --suite smoke --load-state

EXIT CODES:
    0   Success (all tests in suite passed)
    1   Failure (any test in suite failed)
    2   CLI usage error
    3   Suite not found
    4   Configuration file not found
    5   nextqa_runner.sh not found
EOF
}

# Parse command line arguments
parse_args() {
    local suite_name=""
    local no_hardware=""
    local host_only=""
    local load_state=""
    local output_dir=""
    local keep_nextsystemd=""

    while [[ $# -gt 0 ]]; do
        case "$1" in
            --suite)
                [[ $# -lt 2 ]] && { log_error "--suite requires an argument"; exit 2; }
                suite_name="$2"
                shift 2
                ;;
            -o|--output-dir)
                [[ $# -lt 2 ]] && { log_error "--output-dir requires an argument"; exit 2; }
                output_dir="$2"
                shift 2
                ;;
            --no-hardware)
                no_hardware="--no-hardware"
                shift
                ;;
            --host-only)
                host_only="--host-only"
                shift
                ;;
            --load-state)
                load_state="--load-state"
                shift
                ;;
            --keep-nextsystemd)
                keep_nextsystemd="--keep-nextsystemd"
                shift
                ;;
            -h|--help)
                usage
                exit 0
                ;;
            *)
                log_error "Unknown option: $1"
                log_error "Try --help for usage."
                exit 2
                ;;
        esac
    done

    if [[ -z "$suite_name" ]]; then
        log_error "--suite is required"
        log_error "Try --help for usage."
        exit 2
    fi

    # Output parameters (separated by newline for parsing)
    # Use printf to ensure consistent output even with empty strings
    printf '%s\n' "$suite_name" "$no_hardware" "$host_only" "$load_state" "$output_dir" "$keep_nextsystemd"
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

# Load test suite from JSON configuration
# Returns name:command pairs, one per line
load_test_suite() {
    local suite_name="$1"
    local config_file="$2"

    # Check if jq is available for JSON parsing
    if command -v jq >/dev/null 2>&1; then
        # Use jq to extract the suite entries as [name, command] arrays
        local entries
        if entries=$(jq -r --arg s "$suite_name" '.[$s][]? | if type == "array" then "\(.[0]):\(.[1])" else . end' "$config_file" 2>/dev/null); then
            if [[ -n "$entries" && "$entries" != "null" ]]; then
                echo "$entries"
                return 0
            fi
        fi
        # Ad-hoc single test: suite_name matches an entry's test id inside some suite array
        local adhoc_entry
        if adhoc_entry=$(jq -r --arg n "$suite_name" '
            [.[] | .[] | select(type == "array" and .[0] == $n)]
            | if length == 0 then empty else .[0] | "\(.[0]):\(.[1])" end
        ' "$config_file" 2>/dev/null); then
            if [[ -n "$adhoc_entry" && "$adhoc_entry" != "null" ]]; then
                echo "$adhoc_entry"
                return 0
            fi
        fi
    else
        # Fallback: parse JSON manually
        log_warn "jq not available, using fallback JSON parsing"
        local in_suite=false
        local entries=()
        local brace_count=0
        local bracket_count=0
        local in_array=false
        local current_name=""
        local current_command=""
        local collecting_name=true

        while IFS= read -r line; do
            # Check if we're entering the target suite
            if [[ "$line" =~ \"$suite_name\"[[:space:]]*:[[:space:]]*\[ ]]; then
                in_suite=true
                continue
            fi

            # If we're in the suite, collect entries
            if [[ "$in_suite" == true ]]; then
                # Track bracket nesting for arrays
                if [[ "$line" =~ \[ ]]; then
                    ((bracket_count++))
                    in_array=true
                    collecting_name=true
                    current_name=""
                    current_command=""
                elif [[ "$line" =~ \] ]]; then
                    ((bracket_count--))
                    if [[ $bracket_count -eq 0 ]]; then
                        in_array=false
                        # Save the entry if we have both name and command
                        if [[ -n "$current_name" && -n "$current_command" ]]; then
                            entries+=("$current_name:$current_command")
                        fi
                    fi
                fi

                # Extract name (first quoted string in array)
                if [[ "$in_array" == true && "$collecting_name" == true && "$line" =~ \"([^\"]+)\" ]]; then
                    current_name="${BASH_REMATCH[1]}"
                    collecting_name=false
                # Extract command (second quoted string in array, containing nextqa_runner.sh)
                elif [[ "$in_array" == true && "$collecting_name" == false && "$line" =~ \"([^\"]*nextqa_runner\.sh[^\"]*)\" ]]; then
                    current_command="${BASH_REMATCH[1]}"
                fi

                # Count braces to know when we exit the suite array
                if [[ "$line" =~ \{ ]]; then
                    ((brace_count++))
                elif [[ "$line" =~ \} ]]; then
                    ((brace_count--))
                    if [[ $brace_count -lt 0 ]]; then
                        break
                    fi
                fi
            fi
        done < "$config_file"

        # Ad-hoc single test: suite_name matches an entry's test id inside some suite array
        if [[ ${#entries[@]} -eq 0 ]]; then
            while IFS= read -r line; do
                if [[ "$line" =~ ^[[:space:]]*\[\"${suite_name}\"[[:space:]]*,[[:space:]]*\"([^\"]*)\" ]]; then
                    entries+=("${suite_name}:${BASH_REMATCH[1]}")
                    break
                fi
            done < "$config_file"
        fi

        if [[ ${#entries[@]} -gt 0 ]]; then
            printf '%s\n' "${entries[@]}"
            return 0
        fi
    fi

    return 1
}

# Return the names of tests in suite_name that carry may_fail:true (one per line).
load_may_fail_tests() {
    local suite_name="$1"
    local config_file="$2"

    if ! command -v jq >/dev/null 2>&1; then
        return 0
    fi
    jq -r --arg s "$suite_name" \
        '.[$s][]? | select(type == "array" and length >= 3 and .[2].may_fail == true) | .[0]' \
        "$config_file" 2>/dev/null
}

# Execute a single command from the test suite
# Sets TEST_TOTAL, TEST_FAILED, and TEST_DURATION global variables for aggregation
execute_command() {
    local test_name="$1"
    local command="$2"
    local command_num="$3"
    local total_commands="$4"
    local no_hardware="$5"  # Optional --no-hardware flag
    local host_only="$6"  # Optional --host-only flag
    local load_state="$7"   # Optional --load-state flag
    local base_output_dir="${8:-}"  # Optional base output dir
    local keep_nextsystemd="${9:-}"  # Optional --keep-nextsystemd flag

    log_info "Running test $command_num/$total_commands: $test_name"
    log_info "Command: $command"

    # Change to kokkos root directory to ensure relative paths work correctly
    cd "$KOKKOS_ROOT"

    local output_dir
    # Add output directory based on test name
    # if --output-dir was used when this script was invoked concat the test name to the
    # directory provided
    if [[ -n "$base_output_dir" ]]; then
        output_dir="${base_output_dir}/${test_name}"
    else
        output_dir="$test_name"
    fi

    # Check if command already has --output-dir or -o
    if [[ "$command" =~ --output-dir[[:space:]]+[^[:space:]]+ ]] || [[ "$command" =~ -o[[:space:]]+[^[:space:]]+ ]]; then
        # Replace existing output-dir
        command=$(echo "$command" | sed -E 's/(--output-dir|-o)[[:space:]]+[^[:space:]]+/--output-dir '"$output_dir"'/')
    else
        # Add output-dir before the command ends
        command="$command --output-dir $output_dir"
    fi

    # Add --no-hardware flag if provided
    if [[ -n "$no_hardware" ]]; then
        command="$command $no_hardware"
    fi

    # Add --host-only flag if provided
    if [[ -n "$host_only" ]]; then
        command="$command $host_only"
    fi

    # Add --load-state flag if provided
    if [[ -n "$load_state" ]]; then
        command="$command $load_state"
    fi

    # Add --keep-nextsystemd flag if provided
    if [[ -n "$keep_nextsystemd" ]]; then
        command="$command $keep_nextsystemd"
    fi

    # Initialize statistics
    TEST_TOTAL=0
    TEST_FAILED=0
    TEST_DURATION=0

    # Record start time for this test (use integer seconds for portability)
    local test_start_time=$(date +%s)

    # Use a temporary file to capture output while still showing it in real-time
    local temp_output=$(mktemp)
    trap "rm -f '$temp_output'" EXIT

    # Execute command with tee to both display and capture output
    local exit_code=0
    eval "$command" 2>&1 | tee "$temp_output" || exit_code=$?

    # Record end time and calculate duration
    local test_end_time=$(date +%s)
    TEST_DURATION=$((test_end_time - test_start_time))

    # Capture dmesg output for this test
    local test_results_dir="${TEST_RESULTS_DIR}/${test_name}"
    mkdir -p "$test_results_dir"
    dmesg > "$test_results_dir/dmesg.log" 2>/dev/null || log_warn "Failed to capture dmesg output"

    # Parse test summary from captured output
    if [[ -f "$temp_output" ]]; then
        # Extract "Total tests: X" and "Failed tests: Y" from the summary
        if grep -q "Total tests:" "$temp_output"; then
            local total_line=$(grep "Total tests:" "$temp_output" | head -1)
            if [[ "$total_line" =~ Total[[:space:]]+tests:[[:space:]]+([0-9]+) ]]; then
                TEST_TOTAL="${BASH_REMATCH[1]}"
            fi
        fi
        if grep -q "Failed tests:" "$temp_output"; then
            local failed_line=$(grep "Failed tests:" "$temp_output" | head -1)
            if [[ "$failed_line" =~ Failed[[:space:]]+tests:[[:space:]]+([0-9]+) ]]; then
                TEST_FAILED="${BASH_REMATCH[1]}"
            fi
        fi
    fi

    # Clean up temp file
    rm -f "$temp_output"

    if [[ $exit_code -eq 0 ]]; then
        log_success "Test $command_num/$total_commands ($test_name) completed successfully (took ${TEST_DURATION}s)"
        return 0
    else
        log_error "Test $command_num/$total_commands ($test_name) failed (took ${TEST_DURATION}s)"
        return 1
    fi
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

# Check for inline call warnings in nextsystemd.log
check_inline_warnings() {
    local test_name="$1"
    local log_file="${TEST_RESULTS_DIR}/${test_name}/nextsystemd.log"

    # Check if log file exists and contains inline warnings
    if [[ -f "$log_file" ]] && grep -q "warning: cannot inline call" "$log_file" 2>/dev/null; then
        echo "1"
    else
        echo "0"
    fi
}

# Check for handoff timeout marker in test_handoff.log
check_handoff_timeout() {
    local test_name="$1"
    local log_file="${TEST_RESULTS_DIR}/${test_name}/test_handoff.log"

    # Check if log file exists and contains the handoff timeout marker
    if [[ -f "$log_file" ]] && grep -qF "HANDOFF_TIMEOUT:" "$log_file" 2>/dev/null; then
        echo "1"
    else
        echo "0"
    fi
}

# Check for zero tests ran in test.log
check_zero_tests_warning() {
    local test_name="$1"
    local log_file="${TEST_RESULTS_DIR}/${test_name}/test.log"

    # Check if log file exists and reports 0 tests ran
    if [[ -f "$log_file" ]] && grep -qF "[==========] 0 tests from 0 test suites ran." "$log_file" 2>/dev/null; then
        echo "1"
    else
        echo "0"
    fi
}

# Generate JUnit XML for the test suite
# Uses a temporary file to pass arrays between functions
generate_junit_xml() {
    local suite_name="$1"
    local suite_duration="$2"
    local total_commands="$3"
    local failed_commands="$4"
    local suite_total_tests="$5"
    local suite_failed_tests="$6"
    local results_file="$7"

    local xml_file="${TEST_RESULTS_DIR}/${suite_name}_results.xml"
    local timestamp=$(date -u +"%Y-%m-%dT%H:%M:%S")

    # Ensure test_results directory exists
    mkdir -p "$(dirname "$xml_file")"

    # Calculate total tests and failures
    local total_tests=$suite_total_tests
    local total_failures=$suite_failed_tests
    local total_errors=0
    local total_disabled=0

    # Write XML header
    cat > "$xml_file" <<EOF
<?xml version="1.0" encoding="UTF-8"?>
<testsuites tests="$total_tests" failures="$total_failures" disabled="$total_disabled" errors="$total_errors" time="$suite_duration" timestamp="$timestamp" name="$suite_name">
  <testsuite name="$suite_name" tests="$total_commands" failures="$failed_commands" disabled="0" skipped="0" errors="0" time="$suite_duration" timestamp="$timestamp">
EOF

    # Read test results from file and write test cases
    # Format: name|duration|exit_code|total|failed|has_inline_warnings|has_zero_tests|has_handoff_timeout
    while IFS='|' read -r name duration result test_total test_failed has_inline_warnings has_zero_tests has_handoff_timeout; do
        # Escape XML special characters in test name
        local escaped_name=$(echo "$name" | sed 's/&/\&amp;/g; s/</\&lt;/g; s/>/\&gt;/g; s/"/\&quot;/g; s/'"'"'/\&apos;/g')

        # Read timing data for this test and build properties section
        local timing_data_file="${TEST_RESULTS_DIR}/${name}/timing_data.txt"
        local properties_section=""

        # Check if we have timing data or inline warnings or zero tests warning or handoff timeout
        if [[ -f "$timing_data_file" ]] || [[ "${has_inline_warnings:-0}" == "1" ]] || [[ "${has_zero_tests:-0}" == "1" ]] || [[ "${has_handoff_timeout:-0}" == "1" ]]; then
            properties_section="
      <properties>"

            # Add inline warning property if present
            if [[ "${has_inline_warnings:-0}" == "1" ]]; then
                properties_section="${properties_section}
        <property name=\"warning\" value=\"cannot inline some calls\" />"
            fi

            # Add zero tests warning property if present
            if [[ "${has_zero_tests:-0}" == "1" ]]; then
                properties_section="${properties_section}
        <property name=\"warning\" value=\"0 tests from 0 test suites ran\" />"
            fi

            # Add handoff timeout warning property if present
            if [[ "${has_handoff_timeout:-0}" == "1" ]]; then
                properties_section="${properties_section}
        <property name=\"warning\" value=\"handoff timed out\" />"
            fi

            # Add timing data properties
            if [[ -f "$timing_data_file" ]]; then
                while IFS='=' read -r key value; do
                    # Skip empty lines and comments
                    [[ -z "$key" || "$key" =~ ^[[:space:]]*# ]] && continue
                    # Escape XML special characters in value
                    local escaped_value=$(echo "$value" | sed 's/&/\&amp;/g; s/</\&lt;/g; s/>/\&gt;/g; s/"/\&quot;/g; s/'"'"'/\&apos;/g')
                    properties_section="${properties_section}
        <property name=\"${key}\" value=\"${escaped_value}\" />"
                done < "$timing_data_file"
            fi

            properties_section="${properties_section}
      </properties>"
        fi

        if [[ "$result" == "0" ]]; then
            # Test passed
            cat >> "$xml_file" <<EOF
    <testcase name="$escaped_name" status="run" result="completed" time="$duration" timestamp="$timestamp" classname="$suite_name">${properties_section}
EOF
            if [[ $test_failed -gt 0 ]]; then
                # Some individual tests failed within this test group
                cat >> "$xml_file" <<EOF
      <failure message="Test group passed but $test_failed out of $test_total individual test(s) failed" type="test_failure">
        Test group '$escaped_name' completed but $test_failed out of $test_total individual test(s) failed
      </failure>
EOF
            fi
            cat >> "$xml_file" <<EOF
    </testcase>
EOF
        else
            # Test failed
            cat >> "$xml_file" <<EOF
    <testcase name="$escaped_name" status="run" result="failed" time="$duration" timestamp="$timestamp" classname="$suite_name">${properties_section}
      <failure message="Test group failed" type="test_failure">
        Test group '$escaped_name' failed with exit code $result
      </failure>
    </testcase>
EOF
        fi
    done < "$results_file"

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
                row = {
                    'name': testcase.get('name', ''),
                    'status': testcase.get('status', ''),
                    'result': testcase.get('result', ''),
                    'time': testcase.get('time', ''),
                    'timestamp': testcase.get('timestamp', ''),
                    'classname': testcase.get('classname', ''),
                    'nextsystemd_startup_time': testcase.get('nextsystemd_startup_time', ''),
                    'ir_extraction_time': testcase.get('ir_extraction_time', ''),
                    'optimizer_time': testcase.get('optimizer_time', ''),
                    'projection_time': testcase.get('projection_time', ''),
                    'handoff_time': testcase.get('handoff_time', ''),
                    'system_shutdown_time': testcase.get('system_shutdown_time', ''),
                    'number_of_slots': testcase.get('number_of_slots', ''),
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

# Run the test suite
run_test_suite() {
    local suite_name="$1"
    local config_file="$2"
    local no_hardware="$3"  # Optional --no-hardware flag
    local host_only="$4"  # Optional --host-only flag
    local load_state="$5"   # Optional --load-state flag
    local output_dir="${6:-}"  # Optional base output dir
    local keep_nextsystemd="${7:-}"  # Optional --keep-nextsystemd flag

    if [[ -n "$output_dir" ]]; then
        TEST_RESULTS_DIR="$output_dir"
    else
        TEST_RESULTS_DIR="$KOKKOS_ROOT/core/unit_test/nextsilicon/test_results"
    fi

    log_info "Starting test suite: $suite_name"
    section_separator "Test Suite: $suite_name"

    # Record start time
    local suite_start_time=$(date +%s)

    # Load the test suite entries (name:command pairs)
    local entries
    if ! entries=$(load_test_suite "$suite_name" "$config_file"); then
        log_error "Test suite '$suite_name' not found in configuration"
        log_error "Available suites: nightly, pkg, PR"
        exit 3
    fi

    # Convert entries to arrays
    local -a test_names=()
    local -a commands=()
    while IFS= read -r line; do
        if [[ -n "$line" ]]; then
            # Split name:command
            local test_name="${line%%:*}"
            local command="${line#*:}"
            test_names+=("$test_name")
            commands+=("$command")
        fi
    done <<< "$entries"

    local total_commands=${#commands[@]}
    local failed_commands=0

    if [[ $total_commands -eq 0 ]]; then
        log_warn "No commands found in suite '$suite_name'"
        return 0
    fi

    log_info "Found $total_commands test(s) in suite '$suite_name'"

    # Build a set of test names that are marked may_fail in the config
    local -A may_fail_set=()
    while IFS= read -r name; do
        [[ -n "$name" ]] && may_fail_set["$name"]=1
    done < <(load_may_fail_tests "$suite_name" "$config_file")

    # Track statistics and failing tests
    local suite_total_tests=0
    local suite_failed_tests=0
    local suite_failed_test_names=()
    local command_num=1

    # Temporary file to store test results for JUnit XML generation
    local results_file=$(mktemp)
    trap "rm -f '$results_file'" EXIT

    # Execute each test
    local last_test_idx=$(( ${#commands[@]} - 1 ))
    for i in "${!commands[@]}"; do
        # Pass --keep-nextsystemd only to the last test so nextsystemd stays up after the suite
        local this_keep_nextsystemd=""
        if [[ $i -eq $last_test_idx ]]; then
            this_keep_nextsystemd="$keep_nextsystemd"
        fi

        # Execute and capture statistics (TEST_TOTAL, TEST_FAILED, and TEST_DURATION are set by execute_command)
        execute_command "${test_names[$i]}" "${commands[$i]}" "$command_num" "$total_commands" "$no_hardware" "$host_only" "$load_state" "$output_dir" "$this_keep_nextsystemd"
        local test_exit_code=$?
        if [[ $test_exit_code -ne 0 ]]; then
            if [[ -n "${may_fail_set[${test_names[$i]}]:-}" ]]; then
                log_warn "Test '${test_names[$i]}' failed but is marked may_fail — not counting as suite failure"
            else
                ((failed_commands++))
                suite_failed_test_names+=("${test_names[$i]}")
            fi
        fi

        # Check for inline warnings in nextsystemd.log
        local has_inline_warnings=$(check_inline_warnings "${test_names[$i]}")

        # Check for zero tests warning in test.log
        local has_zero_tests=$(check_zero_tests_warning "${test_names[$i]}")

        # Check for handoff timeout marker in test_handoff.log
        local has_handoff_timeout=$(check_handoff_timeout "${test_names[$i]}")

        # Store test results in temporary file (format: name|duration|exit_code|total|failed|has_inline_warnings|has_zero_tests|has_handoff_timeout)
        echo "${test_names[$i]}|${TEST_DURATION:-0}|$test_exit_code|${TEST_TOTAL:-0}|${TEST_FAILED:-0}|${has_inline_warnings}|${has_zero_tests}|${has_handoff_timeout}" >> "$results_file"

        # Aggregate test statistics
        suite_total_tests=$((suite_total_tests + TEST_TOTAL))
        suite_failed_tests=$((suite_failed_tests + TEST_FAILED))

        ((command_num++))
    done

    # Record end time and calculate duration
    local suite_end_time=$(date +%s)
    local suite_duration=$((suite_end_time - suite_start_time))
    local formatted_duration=$(format_duration $suite_duration)

    # Generate JUnit XML report
    generate_junit_xml "$suite_name" "$suite_duration" "$total_commands" "$failed_commands" \
                       "$suite_total_tests" "$suite_failed_tests" "$results_file"

    # Generate CSV report from XML
    generate_csv_from_xml "$suite_name"

    # Determine summary log file path
    local summary_log_file="${TEST_RESULTS_DIR}/${suite_name}_summary.log"

    # Print comprehensive suite summary (both to terminal and log file)
    # Redirect stderr to stdout to capture log_error output as well
    {
        section_separator "Suite Summary: $suite_name"
        echo ""
        echo "Suite Test Summary:"
        echo "==================="
        echo "Total test groups: $total_commands"
        echo "Failed test groups: $failed_commands"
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

        # List all test groups with their individual execution times
        echo "Test Groups:"
        echo "------------"
        while IFS='|' read -r name duration result test_total test_failed has_inline_warnings has_zero_tests has_handoff_timeout; do
            # Convert duration to integer (remove any decimal part)
            local duration_int=${duration%.*}
            local test_duration_formatted=$(format_duration ${duration_int:-0})
            local status_icon=""
            local warning_text=""

            if [[ "$result" == "0" ]]; then
                status_icon="✅"
            else
                status_icon="❌"
            fi

            # Add inline warning indicator if present
            if [[ "${has_inline_warnings:-0}" == "1" ]]; then
                warning_text="${warning_text} ⚠️  cannot inline some calls"
            fi

            # Add zero tests warning indicator if present
            if [[ "${has_zero_tests:-0}" == "1" ]]; then
                warning_text="${warning_text} ⚠️  0 tests from 0 test suites ran"
            fi

            # Add handoff timeout indicator if present
            if [[ "${has_handoff_timeout:-0}" == "1" ]]; then
                warning_text="${warning_text} ⏱️  handoff timed out"
            fi

            echo "  $status_icon $name (${test_duration_formatted})${warning_text}"
        done < "$results_file"
        echo ""
    } 2>&1 | tee -a "$summary_log_file"

    # Final status (also append to log file)
    {
        if [[ $failed_commands -eq 0 && $suite_failed_tests -eq 0 ]]; then
            log_success "All test groups and individual tests in suite '$suite_name' completed successfully"
        elif [[ $failed_commands -eq 0 ]]; then
            log_warn "All test groups completed, but $suite_failed_tests individual test(s) failed"
        else
            log_error "$failed_commands test group(s) failed in suite '$suite_name'"
        fi
    } 2>&1 | tee -a "$summary_log_file"

    # Return appropriate exit code
    if [[ $failed_commands -eq 0 && $suite_failed_tests -eq 0 ]]; then
        return 0
    else
        return 1
    fi
}

# Main function
main() {
    # Check for help first
    if [[ $# -gt 0 && ("$1" == "-h" || "$1" == "--help") ]]; then
        usage
        exit 0
    fi

    # Parse arguments
    local parse_result
    parse_result=$(parse_args "$@")
    # Parse the lines: suite_name, no_hardware, host_only, load_state, output_dir, keep_nextsystemd
    # Use mapfile to read lines into an array for more reliable parsing
    local -a parsed_values
    mapfile -t parsed_values <<< "$parse_result"
    local suite_name="${parsed_values[0]}"
    local no_hardware="${parsed_values[1]:-}"
    local host_only="${parsed_values[2]:-}"
    local load_state="${parsed_values[3]:-}"
    local output_dir="${parsed_values[4]:-}"
    local keep_nextsystemd="${parsed_values[5]:-}"

    # Setup Python virtual environment (needed for merge_runtime_conf.py)
    setup_python_venv

    # Validate dependencies
    validate_dependencies

    # Run the test suite
    if run_test_suite "$suite_name" "$TEST_SUITES_CONFIG" "$no_hardware" "$host_only" "$load_state" "$output_dir" "$keep_nextsystemd"; then
        exit 0
    else
        exit 1
    fi
}

# Run main if script is executed directly
if [[ "${BASH_SOURCE[0]}" == "${0}" ]]; then
    main "$@"
fi
