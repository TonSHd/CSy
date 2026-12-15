#!/usr/bin/env bash
set -euo pipefail
root="$(cd "$(dirname "$0")/../.." && pwd)"
csyc="${CSYC:-$root/csyc}"
if ! command -v "${CC:-cc}" >/dev/null 2>&1; then
    printf 'native cache tests skipped: no C compiler\n'
    exit 0
fi
work="$(mktemp -d /tmp/csyc-native-cache.XXXXXX)"
trap 'rm -rf -- "$work"' EXIT
export CSY_JIT_CACHE_DIR="$work/cache"
export CSY_PROFILE=1
export CSY_NATIVE_BACKEND=c
export CSY_JIT_DEBUG=1
mkdir -p "$work/one" "$work/two"
source_file="$root/tests/cases/native_loc_compound.csy"
cp "$source_file" "$work/one/a.csy"
{ printf '# first\n# second\n# third\n'; cat "$source_file"; } > "$work/one/b.csy"
cp "$source_file" "$work/two/a.csy"

run_program() {
    "$csyc" "$1" >"$2.out" 2>"$2.err" || true
}

run_program "$work/one/a.csy" "$work/first"
grep -q 'cache=miss' "$work/first.err"
grep -q 'one/a.csy:6:10' "$work/first.err"

run_program "$work/one/b.csy" "$work/shifted"
grep -q 'cache=hit' "$work/shifted.err"
grep -q 'one/b.csy:9:10' "$work/shifted.err"

run_program "$work/two/a.csy" "$work/moved"
grep -q 'cache=hit' "$work/moved.err"
grep -q 'two/a.csy:6:10' "$work/moved.err"

"$csyc" build "$work/one/b.csy" -o "$work/b.cso" >"$work/build.out" 2>"$work/build.err"
"$csyc" run "$work/b.cso" >"$work/object.out" 2>"$work/object.err" || true
grep -q 'one/b.csy:9:10' "$work/object.err"

# A same-size damaged cache entry must be replaced from the object, even
# when the machine that runs the object has no C compiler.
embedded=("$CSY_JIT_CACHE_DIR"/obj-*.so)
test "${#embedded[@]}" = 1
cp "${embedded[0]}" "$work/original.so"
printf '\000' | dd of="${embedded[0]}" bs=1 count=1 conv=notrunc status=none
CC="$work/no-cc" "$csyc" run "$work/b.cso" >"$work/repaired.out" 2>"$work/repaired.err" || true
cmp "$work/original.so" "${embedded[0]}"
grep -q 'active from the embedded library' "$work/repaired.err"
grep -q 'one/b.csy:9:10' "$work/repaired.err"

printf 'native cache tests passed\n'
