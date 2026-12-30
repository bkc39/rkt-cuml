#!/usr/bin/env bash
# timed-tests.sh <path>...: raco test, one file at a time, with a per-file limit
# of 180 s (45 s in CI), then one `slow: <seconds> s <file>` line for each file
# that took over 45 s. TIMED_TESTS_LIMIT and TIMED_TESTS_SLOW replace the two
# bounds, for timed-tests-test.rkt.
set -euo pipefail

slow=${TIMED_TESTS_SLOW:-45}
limit=180
[ -z "${CI:-}" ] || limit=45
limit=${TIMED_TESTS_LIMIT:-$limit}

# raco test's header, which follows a test's last output on the same line when
# that output lacks its newline.
header='raco test: (\(submod )?\(file "([^"]+)"\)( [^() ]+\))?$'

report() {
  local line file='' start=0 over=()
  charge() {
    local took=$((SECONDS - start))
    if [ -n "$file" ] && [ "$took" -gt "$slow" ]; then over+=("slow: $took s $file"); fi
  }
  while IFS= read -r line || [ -n "$line" ]; do
    printf '%s\n' "$line"
    [[ $line =~ $header ]] || continue
    [ "${BASH_REMATCH[2]}" != "$file" ] || continue
    charge
    file=${BASH_REMATCH[2]}
    start=$SECONDS
  done
  charge
  echo "timed-tests: ${#over[@]} files over $slow s, limit $limit s"
  [ "${#over[@]}" -eq 0 ] || printf '%s\n' "${over[@]}"
}

raco test --process --timeout "$limit" "$@" 2>&1 | report
