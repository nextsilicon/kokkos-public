#!/usr/bin/env bash
set -u

# ——————————————————————————————————————————————————————
# 1) cd into your project root
# ——————————————————————————————————————————————————————
_ENV_PROJECT_DIR=$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")
cd "$_ENV_PROJECT_DIR"

# ——————————————————————————————————————————————————————
# 2) scan every CTestTestfile.cmake under build/ for set_tests_properties blocks
# ——————————————————————————————————————————————————————
declare -A WILL_FAIL PASS_REGULAR_EXPRESSION ENV_VARS
# declare and initialize each indexed array
declare -a PASSED=()
declare -a FAILED=()
declare -a SKIP=()

echo "Scanning CTestTestfile.cmake..."
# ——————————————————————————————————————————————————————
# fucntions:
# ——————————————————————————————————————————————————————
function set_prop_will_fail() {
  local testname="$1"
  local block="$2"
  if [[ "$block" =~ WILL_FAIL ]]; then
    WILL_FAIL["$testname"]="1"
  else
    WILL_FAIL["$testname"]=""
  fi
}

function set_prop_pass_regular_expression() {
  local testname="$1"
  local block="$2"

  if [[ "$block" =~ PASS_REGULAR_EXPRESSION ]]; then
    # extract the regex value
    if [[ "$block" == *PASS_REGULAR_EXPRESSION* ]]; then
      # strip everything up to PASS_REGULAR_EXPRESSION
      local after="${block#*PASS_REGULAR_EXPRESSION}"
      # strip up to the first double‑quote
      after="${after#*\"}"
      # take everything up to the next double‑quote
      val="${after%%\"*}"

      PASS_REGULAR_EXPRESSION["$testname"]=${val}
    else
      echo "❌ Error: PASS_REGULAR_EXPRESSION not found in block"
    fi
  else
    PASS_REGULAR_EXPRESSION["$testname"]=""
  fi
}

function set_prop_env_vars() {
  local testname="$1"
  local block="$2"

  if [[ "$block" =~ ENVIRONMENT ]]; then
    # extract the regex value
    if [[ "$block" == *ENVIRONMENT* ]]; then
      # strip everything up to ENVIRONMENT
      local after="${block#*ENVIRONMENT}"
      # strip up to the first double‑quote
      after="${after#*\"}"
      # take everything up to the next double‑quote
      val="${after%%\"*}"

      ENV_VARS["$testname"]=${val}
    else
      echo "❌ Error: ENVIRONMENT not found in block"
    fi
  else
    ENV_VARS["$testname"]=""
  fi
}

function check_pass_regular_expression() {
  local testname="$1"
  local result="$2"
  res="0"
  # check if PASS_REGULAR_EXPRESSION is != ""
  if [[ "${PASS_REGULAR_EXPRESSION[$testname]:-}" != "" ]]; then
    # check if output matches the regex
    if grep -qE "${PASS_REGULAR_EXPRESSION[$testname]:-}" "$out_file$testname"; then
      echo "✅ Test failed (exit=$result) and output matches PASS_REGULAR_EXPRESSION"
    else
      echo "❌ Test failed (exit=$result) but output does not match PASS_REGULAR_EXPRESSION"
      echo "❌ the PASS_REGULAR_EXPRESSION: ${PASS_REGULAR_EXPRESSION[$testname]:-}"
      res="1"
    fi
  else
    # no PASS_REGULAR_EXPRESSION, just pass
    echo "✅ Test failed (exit=$result) as expected"
  fi
}

function check_exit_value() {
  local testname="$1"
  local result="$2"
  res="0"
  if (( result == 0 )); then
    echo "✅ Test passed (exit=0)"
  else
    echo "❌ Test failed (exit=$result)"
    res="1"
  fi
}

function check_will_fail() {
  local testname="$1"
  local result="$2"
  res="0"
  if (( result == 0 )); then
    echo "❌ Test passed (exit=0) but expected to fail"
    res="1"
  else
    echo "✅ Test failed (exit=$result) as expected"
  fi
}

function check_test()
{
  local testname="$1"
  local result="$2"

  return_code_exit_value=0
  if [[ "${WILL_FAIL[$testname]:-}" == "1" ]]; then
    check_will_fail "$testname" "$result"
    return_code=$res
  else
    check_exit_value "$testname" "$result"
    return_code=$res
  fi

  if [[ "${PASS_REGULAR_EXPRESSION[$testname]:-}" != "" ]]; then
    check_pass_regular_expression "$testname" "$result"
    return_code2=$res
    if [[ "$return_code2" == "0" ]]; then
      PASSED+=("$testname")
    else
      FAILED+=("$testname (exit $result) (pass_reg_expr $return_code2)")
    fi
  else
    if [[ "$return_code" == "0" ]]; then
      PASSED+=("$testname")
    else
      FAILED+=("$testname (exit $result)")
    fi
  fi
}

# ——————————————————————————————————————————————————————
# fill arrays & maps:
# ——————————————————————————————————————————————————————
while IFS= read -r cmake_file; do
  # echo "→ $cmake_file"
  inblock=0
  block=""
  while IFS= read -r ln; do
    # detect start of block
    if [[ $ln =~ set_tests_properties\(\[=\[[[:alnum:]_]+\]=\] ]]; then
      inblock=1
      block="$ln"
      # if it also closes on same line, handle immediately
      if [[ $ln == *\)* ]]; then
        # echo "→ found start of block in line: $ln"
        inblock=0
        # process it below
      else
        continue
      fi
    fi

    # if inside a block, append
    if (( inblock )); then
      block+=" $ln"
      # detect end of block
      if [[ $ln == *\)* ]]; then
        inblock=0
      else
        continue
      fi
    fi

    # if we have a full block, parse it
    if [[ -n $block ]]; then
      if [[ $block =~ ^[[:space:]]*([^[:space:]]+)[[:space:]]+PROPERTIES[[:space:]]+([^[:space:]]+)[[:space:]]+\"([^\"]+)\" ]]; then
        # echo "✅ success parsing the block"
        name="${BASH_REMATCH[1]}"
        name=$(echo "$name" | cut -d'(' -f2)

        props="${BASH_REMATCH[2]}"
        val="${BASH_REMATCH[3]}"

        set_prop_will_fail "$name" "$block"
        set_prop_pass_regular_expression "$name" "$block"
        set_prop_env_vars "$name" "$block"
      fi
      block=""  # reset for next block
    fi
  done < "$cmake_file"
done < <(find build/ -name CTestTestfile.cmake)

# ——————————————————————————————————————————————————————
# 3) collect all add_test lines
# ——————————————————————————————————————————————————————
tests_file=$(mktemp)
find build/ -name CTestTestfile.cmake -exec grep 'add_test' {} \; > "$tests_file"

# ——————————————————————————————————————————————————————
# 4) run each test, show its regex props, stream & capture output
# ——————————————————————————————————————————————————————
out_file="${_ENV_PROJECT_DIR}/outputfile.tmp."
while read -r line; do
  if [[ $line =~ add_test\(\s*([^[:space:]]+)[[:space:]]+(.*)\) ]]; then
    testname="${BASH_REMATCH[1]}"
    cmdline="${BASH_REMATCH[2]}"
    # strip any trailing “)”
    cmdline="${cmdline%)}"

    # print regex properties if present
    if [[ \
      "${testname}" == "[=[Kokkos_Benchmark_Atomic_MinMax]=]"   || \
      "${testname}" == "[=[Kokkos_PerformanceTest_Atomic]=]"    || \
      "${testname}" == "[=[Kokkos_PerformanceTest_Benchmark]=]" || \
      "${testname}" == "[=[Kokkos_PerformanceTest_Mempool]=]"  \
      ]]; then
      SKIP+=("$testname")
      continue
    else
      echo "===================================="
      echo "→ Run the test: $testname"
      echo "command: $cmdline"
      echo "env vars: ${ENV_VARS[$testname]}"
      echo "===================================="
    fi

    # split into args (preserving quotes)
    eval set -- $cmdline

    # ——————————————————————————————————————————————————————
    # Death tests use the in-process SIGABRT/siglongjmp workaround
    # (KOKKOS_ENABLE_NEXTSILICON). A siglongjmp out of an aborting kernel skips
    # destructors and can leak a backend lock, deadlocking every later test in
    # the SAME process. To contain that, enumerate the GoogleTest death-test
    # cases (suites named "*DeathTest") and run each one in its own process; the
    # remaining (non-death) tests still run together in a single process.
    # ——————————————————————————————————————————————————————
    death_tests=()
    if [[ "$testname" == *UnitTest* ]]; then
      while IFS= read -r dt; do
        [[ -n "$dt" ]] && death_tests+=("$dt")
      done < <("$@" --gtest_list_tests --gtest_filter='*DeathTest*' 2>/dev/null | awk '
        /^[A-Za-z_][A-Za-z0-9_\/]*\.$/ { suite=$1; next }
        /^  [A-Za-z_]/                 { print suite $1 }')
    fi

    # stream & tee into a temp file
    set +e
    if (( ${#death_tests[@]} > 0 )); then
      echo "→ ${#death_tests[@]} death test(s) detected — running each in its own process"
      # 1) everything except death tests, in a single process
      env ${ENV_VARS[$testname]} "$@" --gtest_filter='-*DeathTest*' 2>&1 \
        | tee "${out_file}$testname"
      result=${PIPESTATUS[0]}
      # 2) each death test isolated in a fresh process so a siglongjmp leak
      #    cannot affect the others
      for dt in "${death_tests[@]}"; do
        echo "→ Isolated death test: $dt"
        env ${ENV_VARS[$testname]} "$@" --gtest_filter="$dt" 2>&1 \
          | tee -a "${out_file}$testname"
        dt_result=${PIPESTATUS[0]}
        (( dt_result != 0 )) && result=$dt_result
      done
    else
      env ${ENV_VARS[$testname]} "$@" 2>&1 | tee "${out_file}$testname"
      # echo "test: $@"
      result=${PIPESTATUS[0]}
    fi
    set -e

    echo "→ Exit code: $result"
    check_test "$testname" "$result"
    echo "===================================="
  fi
done < "$tests_file"

rm -f "$tests_file"

# ——————————————————————————————————————————————————————
# 5) summary + exit
# ——————————————————————————————————————————————————————
echo ""
echo "===================="
echo "   TEST SUMMARY     "
echo "===================="

echo ""
echo "✅ Passed tests (${#PASSED[@]}):"
for t in "${!PASSED[@]}"; do
  echo "  ${PASSED[$t]}"
done

echo ""
echo "❌ Failed tests (${#FAILED[@]}):"
for t in "${!FAILED[@]}"; do
  echo "  ${FAILED[$t]}"
done

echo ""
echo "⚠️ Skipped tests (${#SKIP[@]}):"
for t in "${!SKIP[@]}"; do
  echo "  ${SKIP[$t]}"
done

# ——————————————————————————————————————————————————————
# 6) generate JUnit XML for Jenkins
# ——————————————————————————————————————————————————————
total_tests=$(( ${#PASSED[@]} + ${#FAILED[@]} ))
failures=${#FAILED[@]}

{
  echo '<?xml version="1.0" encoding="UTF-8"?>'
  echo "<testsuite name=\"KokkosTests\" tests=\"$total_tests\" failures=\"$failures\">"

  # PASSED tests
  for t in "${PASSED[@]}"; do
    echo "  <testcase classname=\"Kokkos\" name=\"$t\">"
    # embed stdout+stderr in <system-out>
    echo "    <system-out><![CDATA["
    # check if file exists
    if [[ ! -f "$out_file$t" ]]; then
      echo "❌ Error: output file not found: $out_file$t"
    else
      cat "$out_file$t"   # full output
    fi
    echo "    ]]></system-out>"
    echo "  </testcase>"
  done

  # FAILED tests
  for tf in "${FAILED[@]}"; do
    name=${tf%% *}
    msg=${tf#* }
    echo "  <testcase classname=\"Kokkos\" name=\"$name\">"
    # Jenkins also shows this message in the failures tab
    echo "    <failure message=\"$msg\"><![CDATA["

    # check if file exists
    if [[ ! -f "$out_file$tf" ]]; then
      echo "❌ Error: output file not found: $out_file$tf"
    else
      cat "$out_file$tf"   # full output
    fi
    echo "    ]]></failure>"
    echo "  </testcase>"
  done

  # SKIPPED tests
  for s in "${SKIP[@]}"; do
    echo "  <testcase classname=\"Kokkos\" name=\"$s\">"
    echo "    <skipped/>"
    echo "  </testcase>"
  done

  echo "</testsuite>"
} > "${_ENV_PROJECT_DIR}/test-results.xml"


echo ""
echo "Generated JUnit report: ${_ENV_PROJECT_DIR}/test-results.xml"

if (( ${#FAILED[@]} > 0 )); then
  echo
  echo "❌ Some tests FAILED. Exiting with error."
  exit 1
else
  echo
  echo "✅ All tests PASSED successfully."
  exit 0
fi
