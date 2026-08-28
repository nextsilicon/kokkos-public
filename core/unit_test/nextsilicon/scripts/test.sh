#!/bin/bash

# Wrapper: dispatches to test_new.sh for --suite nightly01, and to
# test_old.sh for every other suite, forwarding all CLI arguments
# unchanged. This lets nightly01 pilot the new group-based runner while
# every other suite keeps using the proven old one.
set -euo pipefail

SCRIPTS_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
NEW_SCRIPT="$SCRIPTS_DIR/test_new.sh"
OLD_SCRIPT="$SCRIPTS_DIR/test_old.sh"

# Scan the arguments for --suite/-s without consuming/reordering them, so
# the original "$@" can still be forwarded verbatim below.
suite=""
for ((i = 1; i <= $#; i++)); do
    arg="${!i}"
    case "$arg" in
        --suite=*)
            suite="${arg#*=}"
            ;;
        -s|--suite)
            next=$((i + 1))
            suite="${!next:-}"
            ;;
    esac
done

if [[ "$suite" == "pre_merge" ]] || \
    [[ "$suite" == "nightly01" ]] || \
    [[ "$suite" == "nightly02" ]] || \
    [[ "$suite" == "nightly03" ]] || \
    [[ "$suite" == "nightly04" ]] || \
    [[ "$suite" == "nightly05" ]] || \
    [[ "$suite" == "nightly06" ]] || \
    [[ "$suite" == "nightly07" ]] || \
    [[ "$suite" == "nightly08" ]] || \
    [[ "$suite" == "nightly09" ]] || \
    [[ "$suite" == "nightly_death" ]] || \
    [[ "$suite" == "nightly01_kernels" ]] || \
    [[ "$suite" == "nightly02_kernels" ]] || \
    [[ "$suite" == "incremental" ]]; then
    exec "$NEW_SCRIPT" "$@" --quiet
else
    exec "$OLD_SCRIPT" "$@"
fi
