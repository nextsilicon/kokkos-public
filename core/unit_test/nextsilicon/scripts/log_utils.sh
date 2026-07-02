#!/bin/bash

# ============================================================
# LOGGING UTILITIES
# ============================================================
# Centralized logging functions for test scripts
# Usage: source this file in your scripts to use logging functions


# Configure logging
log() {
    local level=$1
    local component=${2:-"GENERAL"}
    shift 2
    local color=""
    local reset=""

    # Suppress DEBUG output unless LOG_DEBUG=1 (default: enabled to preserve behavior)
    if [ "$level" = "DEBUG" ] && [ "${LOG_DEBUG:-1}" -eq 0 ]; then
        return 0
    fi

    # Apply colors only if CLEAN_OUTPUT is 0 (or not set)
    if [ "${CLEAN_OUTPUT:-0}" -eq 0 ]; then
        case "$level" in
            "ERROR") color='\033[0;31m' ;;  # Red
            "WARN") color='\033[0;33m' ;;   # Yellow
            "INFO") color='\033[0;34m' ;;   # Blue
            "SUCCESS") color='\033[0;32m' ;; # Green
            "DEBUG") color='\033[0;36m' ;;  # Cyan
            *) color='\033[0;37m' ;;        # White
        esac
        reset='\033[0m'
    fi

    printf "${color}[%s %s] [%s]${reset} %s\n" "$level" "$(date '+%Y-%m-%d %H:%M:%S')" "$component" "$*"
}

# Convenience logging functions
log_info() { log "INFO" "${LOG_COMPONENT:-GENERAL}" "$@"; }
log_error() { log "ERROR" "${LOG_COMPONENT:-GENERAL}" "$@" >&2; }
log_warn() { log "WARN" "${LOG_COMPONENT:-GENERAL}" "$@" >&2; }
log_success() { log "SUCCESS" "${LOG_COMPONENT:-GENERAL}" "$@"; }
log_debug() { log "DEBUG" "${LOG_COMPONENT:-GENERAL}" "$@"; }

# Runs a command, optionally bounded by a timeout. This is the one place
# that ever invokes timeout(1) for test/hardware processes -- callers
# (run_flow.sh, nextqa_runner.sh, hw_setup.sh) only ever decide *values*,
# never invoke timeout(1) themselves.
# Usage: run_with_timeout <timeout_seconds> <kill_after> <cmd...>
# timeout_seconds empty or <= 0 means "no timeout".
run_with_timeout() {
    local timeout_seconds="$1"
    local kill_after="$2"
    shift 2

    if [[ -n "$timeout_seconds" && "$timeout_seconds" -gt 0 ]]; then
        timeout --kill-after="$kill_after" "${timeout_seconds}s" "$@"
    else
        "$@"
    fi
}

# Section separator
section_separator() {
    local text="$1"
    local total_width=80
    local padding=$(( (total_width - ${#text} - 2) / 2 ))
    local left_pad=$(printf "%*s" $padding "" | tr ' ' '=')
    local right_pad="$left_pad"

    # Adjust for odd total width
    if [ $(( (total_width - ${#text} - 2) % 2 )) -eq 1 ]; then
        right_pad="${right_pad}="
    fi

    printf "\n%s %s %s\n\n" "$left_pad" "$text" "$right_pad"
}
