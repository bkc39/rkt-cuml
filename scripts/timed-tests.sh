#!/usr/bin/env bash
# timed-tests.sh <path>...: raco test, one file at a time, with a per-file limit
# of 180 s (45 s in CI), then one `slow: <seconds> s <file>` line for each file
# that took over 45 s.
set -euo pipefail

slow=45
limit=180
[ -z "${CI:-}" ] || limit=$slow

report() {
  local line next file='' start=0 took over=()
  while IFS= read -r line || [ -n "$line" ]; do
    printf '%s\n' "$line"
    [[ $line == 'raco test: '*'(file "'* ]] || continue
    next=${line#*(file \"}
    next=${next%%\"*}
    [ "$next" != "$file" ] || continue
    took=$((SECONDS - start))
    if [ -n "$file" ] && [ "$took" -gt "$slow" ]; then over+=("slow: $took s $file"); fi
    file=$next
    start=$SECONDS
  done
  took=$((SECONDS - start))
  if [ -n "$file" ] && [ "$took" -gt "$slow" ]; then over+=("slow: $took s $file"); fi
  echo "timed-tests: ${#over[@]} files over $slow s, limit $limit s"
  [ "${#over[@]}" -eq 0 ] || printf '%s\n' "${over[@]}"
}

raco test --process --timeout "$limit" "$@" 2>&1 | report
