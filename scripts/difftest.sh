#!/usr/bin/env bash
set -u
root="$(cd "$(dirname "$0")/.." && pwd)"
csyc="${CSYC:-$root/csyc}"
cases="${1:-$root/tests/cases}"
work="$(mktemp -d)"
trap 'rm -rf "$work"' EXIT
export CSY_JIT_CACHE_DIR="$work/cache"
export CSY_NATIVE_STATS=summary
unset CSY_NO_NATIVE_JIT CSY_NATIVE_BACKEND
modes=(vm c x64 auto)
declare -A calls=([vm]=0 [c]=0 [x64]=0 [auto]=0)
fail=0
total=0

run_mode() {
    local mode="$1" src="$2" out="$3"
    case "$mode" in
        vm) env CSY_NO_NATIVE_JIT=1 "$csyc" "$src" >"$out.out" 2>"$out.err" ;;
        c) env CSY_NATIVE_BACKEND=c "$csyc" "$src" >"$out.out" 2>"$out.err" ;;
        x64) env CC=/nonexistent/csy-no-cc CSY_NATIVE_BACKEND=x64 "$csyc" "$src" >"$out.out" 2>"$out.err" ;;
        auto) "$csyc" "$src" >"$out.out" 2>"$out.err" ;;
    esac
    echo $? >"$out.rc"
    local count
    count=$(sed -nE 's/^\[csy-native-stats\] summary .* completed_calls=([0-9]+).*$/\1/p' "$out.err")
    calls[$mode]=$((calls[$mode] + ${count:-0}))
    grep -vE '^\[csy(-native-stats)?\]' "$out.err" | sed -E 's/^ *(.*\.csy):[0-9]+:[0-9]+/\1/' >"$out.errn"
}

for src in "$cases"/*.csy; do
    name="$(basename "$src" .csy)"
    total=$((total + 1))
    for m in "${modes[@]}"; do run_mode "$m" "$src" "$work/$name.$m"; done
    bad=""
    for m in c x64 auto; do
        cmp -s "$work/$name.vm.out" "$work/$name.$m.out" || bad="$bad $m:stdout"
        cmp -s "$work/$name.vm.rc" "$work/$name.$m.rc" || bad="$bad $m:status"
        cmp -s "$work/$name.vm.errn" "$work/$name.$m.errn" || bad="$bad $m:stderr"
    done
    expected="$cases/$name.expected"
    if [ -f "$expected" ]; then
        for m in "${modes[@]}"; do
            cmp -s "$expected" "$work/$name.$m.out" || bad="$bad $m:expected"
        done
    fi
    if [ -z "$bad" ]; then
        printf 'ok    %s\n' "$name"
    else
        printf 'DIFF  %s (%s )\n' "$name" "${bad# }"
        fail=$((fail + 1))
    fi
done

printf '%d case(s), %d differing\n' "$total" "$fail"
printf 'Native calls completed: VM %d, C %d, standalone x64 %d, auto %d\n' \
       "${calls[vm]}" "${calls[c]}" "${calls[x64]}" "${calls[auto]}"
required="${DIFTEST_REQUIRE_NATIVE:-}"
[ "$required" != 1 ] || required="c x64 auto"
read -ra required_modes <<< "$required"
for mode in "${required_modes[@]}"; do
    case "$mode" in
        0) continue ;;
        c|x64|auto) ;;
        *) printf 'Unknown native test mode %s\n' "$mode" >&2; exit 2 ;;
    esac
    if [ "${calls[$mode]}" -eq 0 ]; then
        printf '%s recorded no native calls\n' "$mode" >&2
        exit 1
    fi
done
[ "$fail" -eq 0 ]
