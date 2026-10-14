#!/bin/bash


# ============================================================
# HARDWARE NEXTSILICON SETUP
# ============================================================
# Utilities to setup and control NextSilicon hardware systemd, nextcli, and nextloader.
# Usage: source or invoke from runner/test scripts for system management.
#

# Check if NEXT_HOME is set
if [ -z "${NEXT_HOME}" ]; then
    echo "Error: NEXT_HOME environment variable is not set"
    exit 1
fi
if [ -f "${NEXT_HOME}/$(uname -m)/bin/next_toolchain_version.txt" ]; then
    # Multi-arch (new)
    __next_home_native="${NEXT_HOME}/$(uname -m)"
else
    # Legacy
    __next_home_native="${NEXT_HOME}"
fi

# Source logging utilities
source "$(dirname "${BASH_SOURCE[0]}")/log_utils.sh"

# Helper logging functions for all components
info_systemd() { LOG_COMPONENT="SYSTEMD" log_info "$@"; }
error_systemd() { LOG_COMPONENT="SYSTEMD" log_error "$@"; }
success_systemd() { LOG_COMPONENT="SYSTEMD" log_success "$@"; }
debug_systemd() { LOG_COMPONENT="SYSTEMD" log_debug "$@"; }
info_nextloader() { LOG_COMPONENT="NEXT-LOADER" log_info "$@"; }
error_nextloader() { LOG_COMPONENT="NEXT-LOADER" log_error "$@"; }
info_nextcli() { LOG_COMPONENT="NEXTCLI" log_info "$@"; }
debug_nextcli() { LOG_COMPONENT="NEXTCLI" log_debug "$@"; }
success_nextcli() { LOG_COMPONENT="NEXTCLI" log_success "$@"; }

# Print systemd log separator (only if terminal output is enabled)
print_systemd_separator() {
    local position="${1:-start}"  # start or end
    local terminal_output="${SYSTEMD_TERMINAL_OUTPUT:-0}"

    if [ "$terminal_output" = "1" ]; then
        if [ "$position" = "start" ]; then
            echo ""
        elif [ "$position" = "end" ]; then
            echo ""
        fi
    fi
}

# Color constants for systemd output
GRAY=$'\033[0;90m'  # Medium gray (bright black)
NC=$'\033[0m'       # No Color (reset)

# Constants
NEXT_LOADER="${__next_home_native}/bin/nextloader"
NEXT_CLI="${__next_home_native}/bin/nextcli"
NEXT_SYSTEMD="${__next_home_native}/bin/nextsystemd"
LOADER_SEPARATOR="--"
CFG_FILE_ARG="--cfg-file"
LOG_CFG_ARG="--log-cfg"
STORAGE_PATH_ARG="--storage-path"
STATUS_FIELD="status"
NEXT_SILICON_LOGS="${NEXT_BATCH_JOB_OUTPUT_DIR:-${OUTPUT_DIR:-.}}/nextsilicon-logs"
NO_ELRONDS_RUNNING="No Elronds running"
LOG_CFG_SRC="${__next_home_native}/etc/next_logging.toml"

# Run process and check return code
run_cmd() {
    local cmd=("$@")
    local ret_val

    info_nextloader "Running command: ${cmd[*]}"
    print_systemd_separator start

    # SIGTERM at the limit, SIGKILL 30s later if it ignores TERM.
    run_with_timeout "${RUN_CMD_TIMEOUT_SECS:-}" 30s "${cmd[@]}"
    ret_val=$?
    print_systemd_separator end

    if [ $ret_val -ne 0 ]; then
        error_nextloader "Process returned with non-zero code: $ret_val"
        return $ret_val
    fi

    return 0
}

# Run nextcli command
nextcli_run() {
    local cmd_args=("$@")
    run_cmd "$NEXT_CLI" "${cmd_args[@]}"
}

# Run with nextloader
loader_run() {
    local loader_args=()
    local app_args=()
    local in_app_args=false

    # Parse args into loader_args and app_args
    for arg in "$@"; do
        if [ "$arg" = "$LOADER_SEPARATOR" ]; then
            in_app_args=true
            continue
        fi

        if [ "$in_app_args" = true ]; then
            app_args+=("$arg")
        else
            loader_args+=("$arg")
        fi
    done

    run_cmd "$NEXT_LOADER" "${loader_args[@]}" "$LOADER_SEPARATOR" "${app_args[@]}"
}

# Class-like structure for systemd management
declare -i SYSTEMD_PID=-1
declare SYSTEMD_CONF_PATH=""

start_systemd() {
    local wait_ready=${1:-true}
    local cfg_logs=${2:-}
    # Check environment variable for terminal output flag
    local terminal_output="${SYSTEMD_TERMINAL_OUTPUT:-0}"

    if is_systemd_up; then
        error_systemd "Requested to open systemd but it is already open."
        return 1
    fi

    local cmd=("$NEXT_SYSTEMD")
    if [ -n "$SYSTEMD_CONF_PATH" ]; then
        cmd+=("$CFG_FILE_ARG" "$SYSTEMD_CONF_PATH")
        info_systemd "Running with systemd config file: $SYSTEMD_CONF_PATH"
    fi

    # Run systemd without the device for host-only tests
    if [[ "${HOST_ONLY:-false}" == "true" ]]; then
        cmd+=("--no-hardware")
    fi

    # The installed log config writes to its build-time LOG_DIR, which may not
    # be creatable (e.g. /var/opt/nextsilicon), leaving MLIR diagnostics
    # unlogged. Use a copy with all file sinks redirected to the output dir.
    local logs_dir
    logs_dir="$(realpath -m "${OUTPUT_DIR:-.}")/nextsilicon_logs"
    if mkdir -p "$logs_dir" && sed -E "/^\s*(base_)?filename\s*=/ s|\"[^\"]*/|\"$logs_dir/|" \
            "$LOG_CFG_SRC" > "$logs_dir/next_logging.toml"; then
        cmd+=("$LOG_CFG_ARG" "$logs_dir/next_logging.toml")
    fi

    if [ "$cfg_logs" = true ]; then
        NEXT_SILICON_LOGS="${NEXT_BATCH_JOB_OUTPUT_DIR:-${OUTPUT_DIR:-.}}/nextsilicon-logs"
        local final_storage_path="${NEXT_SILICON_LOGS:-${NEXT_BATCH_JOB_OUTPUT_DIR:-${OUTPUT_DIR:-.}}}"
        echo "final_storage_path: $final_storage_path"
        cmd+=("$STORAGE_PATH_ARG" "$final_storage_path")
        info_systemd "Using storage path: $final_storage_path"
    fi

    info_systemd "Starting systemd..."

    # Determine log file name based on flags
    local log_suffix=".log"
    if [[ "${NO_HARDWARE:-false}" == "true" ]]; then
        log_suffix="_no_hw.log"
    elif [[ "${LOAD_STATE:-false}" == "true" ]]; then
        log_suffix="_load_state.log"
    fi
    local log_file="${OUTPUT_DIR:-.}/nextsystemd${log_suffix}"
    info_systemd "Running command: ${cmd[*]}"
    print_systemd_separator start
    # Use tee to print to terminal only if SYSTEMD_TERMINAL_OUTPUT is set to 1
    if [ "$terminal_output" = "1" ]; then
        # Start the real command in the background
        # Write uncolored to log file, strip existing ANSI codes, then color for terminal display
        env SPDLOG_LEVEL=console=warn "${cmd[@]}" > >(tee "$log_file" | sed -u 's/\x1b\[[0-9;]*m//g' | while IFS= read -r line; do printf '%b%s%b\n' "$GRAY" "$line" "$NC"; done) 2>&1 &
    else
        (env SPDLOG_LEVEL=console=warn "${cmd[@]}" > "$log_file" 2>&1) &
    fi
    SYSTEMD_PID=$!

    # Give systemd a moment to start and check if it's still running
    sleep 0.5
    if ! is_systemd_up; then
        error_systemd "Systemd process failed to start or terminated immediately"
        SYSTEMD_PID=-1
        return 1
    fi

    if [ "$wait_ready" = true ]; then
        if ! wait_for_systemd_ready; then
            error_systemd "Systemd failed to reach ready state"
            systemd_shutdown false
            return 1
        fi
        success_systemd "Systemd boot finished."
    fi
    print_systemd_separator end

    return 0
}

is_systemd_up() {
    [ $SYSTEMD_PID -ne -1 ] && kill -0 $SYSTEMD_PID 2>/dev/null
}

systemd_shutdown() {
    local warn_if_not_up=${1:-true}

    if ! is_systemd_up; then
        if [ "$warn_if_not_up" = true ]; then
            error_systemd "Requested to shut down systemd but it is not open."
        fi
        return
    fi

    info_systemd "Initiating systemd shutdown..."
    print_systemd_separator start
    # Stop nextsystemd
    kill $SYSTEMD_PID
    wait $SYSTEMD_PID 2>/dev/null
    print_systemd_separator end
    debug_systemd "Process termination completed"
    SYSTEMD_PID=-1
    success_systemd "Systemd shut down successfully."
}

systemd_validate_ready() {
    if ! is_systemd_up; then
        error_systemd "Systemd is not up."
        exit 1
    fi
}

wait_for_systemd_ready() {
    local max_attempts=30  # 60 seconds total timeout
    local attempt=0

    while ((attempt < max_attempts)); do
        # Only check process liveness when this process started systemd
        # itself (SYSTEMD_PID set by start_systemd). When systemd is
        # externally-managed (SYSTEMD_PID still -1, e.g. --reset-only against
        # a --no-systemd instance), we have no local PID to check and can
        # only observe readiness via nextcli status below.
        if [ $SYSTEMD_PID -ne -1 ] && ! is_systemd_up; then
            error_systemd "Systemd process terminated while waiting for ready state"
            return 1
        fi

        # Check status using nextcli in JSON mode
        if output=$($NEXT_CLI --json application status 2>/dev/null); then
            # Extract status value from JSON (handle whitespace in JSON)
            cleaned_output=$(echo "$output" | tr -d '\n ' | grep -o '"status":"[^"]*"' | sed 's/"status":"\([^"]*\)"/\1/')
            if [ "$cleaned_output" = "READY" ]; then
                success_systemd "Systemd ready (status: READY)"
                return 0
            else
                debug_nextcli "wait_for_system_to_be_ready: Current status: '$cleaned_output'"
            fi
        else
            debug_nextcli "Failed to get status output"
        fi

        ((attempt++))
        sleep 2
    done

    error_systemd "Timed out waiting for systemd to be ready after $((max_attempts * 2)) seconds"
    return 1
}

systemd_soft_reset() {
    info_systemd "Soft reset of systemd."
    print_systemd_separator start
    nextcli_run application reset
    wait_for_systemd_ready
    print_systemd_separator end
}

get_status() {
    local json_mode=${1:-false}
    local args=(application status)

    if [ "$json_mode" = true ]; then
        args=(--json "${args[@]}")
    fi

    nextcli_run "${args[@]}"
}

# Outcome of the last wait_for_handoff call, for run_flow.sh's flow status:
# READY, IDLE (the optimizer produced no slots), FAILED (optimization or
# projection failed), TIMEOUT (the budget ran out) or ERROR (no status).
WAIT_HANDOFF_RESULT=""

wait_for_handoff() {
    # Bounded by wall-clock, not by a poll count. Each iteration costs the
    # sleep below *plus* a nextcli round-trip (~2s under load), so counting
    # attempts made the real budget drift far past its nominal value.
    #
    # The budget comes from the caller's e2e deadline (E2E_DEADLINE_EPOCH,
    # exported by nextqa_runner.sh from the group's "timeout": {"e2e": ...}),
    # so there is one budget for the run rather than a second, stricter cap
    # here silently pre-empting the configured one. We stop MARGIN seconds
    # short of that deadline so this returns a diagnosable error instead of
    # letting timeout(1) SIGTERM the run mid-optimization.
    #
    # HANDOFF_WAIT_SECS is the fallback when no e2e budget was set (e.g. an
    # invocation with no --e2e-timeout); it is a relative duration.
    local margin=90
    local started=$(date +%s)
    local deadline budget_source
    if [[ -n "${E2E_DEADLINE_EPOCH:-}" ]]; then
        deadline=$E2E_DEADLINE_EPOCH
        budget_source="the e2e deadline"
    else
        deadline=$(( started + ${HANDOFF_WAIT_SECS:-3600} ))
        budget_source="HANDOFF_WAIT_SECS=${HANDOFF_WAIT_SECS:-3600}"
    fi
    local limit=$((deadline - margin))
    local seen_optimizing=0
    WAIT_HANDOFF_RESULT="TIMEOUT"

    if ((limit <= started)); then
        error_systemd "wait_for_handoff: only $((deadline - started))s left against $budget_source, less than the ${margin}s shutdown margin; raise the group's timeout.e2e"
        return 1
    fi

    while (( $(date +%s) < limit )); do
        # Check status using nextcli in JSON mode
        if output=$($NEXT_CLI --json application status 2>/dev/null); then
            # Extract opt_state value from JSON (handle whitespace in JSON)
            cleaned_output=$(echo "$output" | tr -d '\n ' | grep -o '"opt_state":"[^"]*"' | sed 's/"opt_state":"\([^"]*\)"/\1/')
            if [ "$cleaned_output" = "IMPROVED" ]; then
                success_nextcli "Handoff ready (Optimization state: IMPROVED)"
                WAIT_HANDOFF_RESULT="READY"
                return 0
            elif [ "$cleaned_output" = "OPTIMIZING" ]; then
                # Log only on the first transition into OPTIMIZING to avoid spamming
                # the debug log on every poll (this loop polls every 3 seconds).
                if ((!seen_optimizing)); then
                    debug_nextcli "wait_for_handoff: Current Optimization state: 'OPTIMIZING'"
                fi
                seen_optimizing=1
            elif [ "$cleaned_output" = "IDLE" ]; then
                # IDLE before OPTIMIZING is the startup window: the optimizer pulls PGO
                # telemetry from InfluxDB on a poll interval, so it stays IDLE briefly after
                # the run before any snapshot is processed. Only IDLE *after* OPTIMIZING means
                # the optimizer ran and produced no slots.
                if ((seen_optimizing)); then
                    error_systemd "wait_for_handoff: Handoff is IDLE (probably because No slots were provided)"
                    WAIT_HANDOFF_RESULT="IDLE"
                    return 1
                fi
                debug_nextcli "wait_for_handoff: Waiting for telemetry (Optimization state: 'IDLE')"
            elif [ "$cleaned_output" = "FAILED" ]; then
                error_systemd "wait_for_handoff: Optimization or projection failed"
                WAIT_HANDOFF_RESULT="FAILED"
                return 1
            else
                debug_nextcli "wait_for_handoff: Current Optimization state: '$cleaned_output'"
            fi
        else
            error_systemd "Failed to get Optimization state output"
            WAIT_HANDOFF_RESULT="ERROR"
            return 1
        fi

        sleep 3
    done

    error_systemd "Timed out waiting for handoff to be ready after $(( $(date +%s) - started ))s (budget $((limit - started))s from $budget_source); raise the group's timeout.e2e"
    return 1
}

save_runtime_state() {
    local path=$1
    local override_existing=${2:-false}

    systemd_validate_ready

    if [ ! "$override_existing" = true ] && [ -e "$path" ]; then
        return
    fi

    nextcli_run application save "$path"
}

load_runtime_state() {
    local path=$1

    systemd_validate_ready
    nextcli_run application load "$path"

    local sys_conf_path="$path/sysconf_ga.json"
    nextcli_run set "nextruntimed/optimizer_service_api_endpoint/apply_system_config_from_file" "$sys_conf_path"
}

# End of nextsystemd_runner.sh
