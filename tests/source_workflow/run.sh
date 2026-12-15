#!/usr/bin/env bash
set -euo pipefail

root="$(cd "$(dirname "$0")/../.." && pwd)"
csyc="$(realpath "${CSYC:-$root/csyc}")"
work="$(mktemp -d)"
cleanup() {
    local status=$?
    if ((status)); then
        for log in "$work"/*.log "$work"/failed.err; do
            if [[ -f "$log" ]]; then
                printf '\n== %s ==\n' "${log##*/}" >&2
                cat "$log" >&2
            fi
        done
    fi
    rm -rf -- "$work"
}
trap cleanup EXIT
export XDG_CONFIG_HOME="$work/config" CSY_JIT_CACHE_DIR="$work/jit"

test "$("$csyc" --version)" = "csyc $(cat "$root/VERSION")"
"$csyc" init "$work/hello project" >"$work/init.log" 2>&1
cd "$work/hello project"
test -f project.csp
grep -Fxq '*.cso' .gitignore
if [[ -n "${CSY_EXPECT_CCM_TABLE:-}" ]]; then
    cmp "$root/ccm_table.bin" ccm_table.bin
fi

# An installed compiler can build and run a project without a C toolchain.
export CC="$work/no-c-compiler"
"$csyc" build >"$work/build.log" 2>&1
test "$("$csyc" run src/main.cso 2>"$work/run.log")" = 'Hello from hello project'

cat >src/main.csy <<'SRC'
#inc basic as bc;
#connect "math.csy";
bc::out>math::twice(21);
SRC
printf 'func twice(n): rt n * 2; ::ext\n' >src/math.csy
printf 'output = "build/app.cso"\n' >>project.csp
mkdir build
"$csyc" build >"$work/build.log" 2>&1
test "$("$csyc" run build/app.cso 2>"$work/run.log")" = 42

mkdir "$work/deploy"
cp build/app.cso "$work/deploy/"
"$csyc" build --legacy-object -o "$work/deploy/legacy.cso" src/main.csy >"$work/legacy.log" 2>&1
printf 'func twice(n): rt n * 3; ::ext\n' >src/math.csy
test "$("$csyc" run build/app.cso 2>"$work/run.log")" = 63

printf 'func twice(:\n' >src/math.csy
if "$csyc" run build/app.cso >"$work/failed.out" 2>"$work/failed.err"; then
    echo 'The project ran with a broken dependency' >&2
    exit 1
fi
test ! -s "$work/failed.out"
test -s "$work/failed.err"
cd "$work/deploy"
test "$(CSY_NO_NATIVE_JIT=1 "$csyc" run app.cso 2>"$work/run.log")" = 42
test "$(CSY_NO_NATIVE_JIT=1 "$csyc" run legacy.cso 2>"$work/run.log")" = 42
printf 'source workflow tests passed\n'
