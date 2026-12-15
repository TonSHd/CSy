#!/usr/bin/env python3
"""Deterministic VM/C/own-x64 differential audit. Saves reproductions and logs.

Usage: python scripts/native_stress.py [--output DIR] [--csyc PATH]
The C backend needs a working C compiler; x64 runs with CC disabled.
"""
import argparse
import difflib
import os
import pathlib
import random
import re
import subprocess
import tempfile


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=pathlib.Path)
    parser.add_argument('--csyc', type=pathlib.Path,
                        default=pathlib.Path(__file__).resolve().parents[1] / 'csyc')
    args = parser.parse_args()
    output = args.output or pathlib.Path(tempfile.mkdtemp(prefix='csy-native-stress-'))
    output = output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    compiler = args.csyc.resolve()
    rng = random.Random(20261207)
    print('Artifacts:', output, flush=True)

    def run_case(name, source, count):
        path = output / (name + '.csy')
        path.write_text(source)
        baseline = None
        for mode in ['vm', 'c', 'x64']:
            env = dict(os.environ)
            env.pop('CSY_NO_NATIVE_JIT', None)
            env.pop('CSY_NATIVE_BACKEND', None)
            env.update(CSY_NATIVE_STATS='1',
                       CSY_JIT_CACHE_DIR=str(output / ('cache-' + mode)))
            if mode == 'vm':
                env['CSY_NO_NATIVE_JIT'] = '1'
            else:
                env['CSY_NATIVE_BACKEND'] = mode
            if mode == 'x64':
                env['CC'] = '/nonexistent/csy-no-cc'
            result = subprocess.run([str(compiler), str(path)], env=env,
                                    capture_output=True, text=True, timeout=180)
            (output / f'{name}-{mode}.out').write_text(result.stdout)
            (output / f'{name}-{mode}.err').write_text(result.stderr)
            if result.returncode:
                raise RuntimeError(f'{name}/{mode}: exit {result.returncode}\n{result.stderr[-3000:]}')
            if baseline is None:
                baseline = result.stdout
            if baseline != result.stdout:
                difference = difflib.unified_diff(baseline.splitlines(True), result.stdout.splitlines(True))
                print(''.join(list(difference)[:70]), flush=True)
                raise RuntimeError(f'{name}/{mode}: differential mismatch')
            summary = next((line for line in result.stderr.splitlines() if '[csy-native-stats] summary' in line), '')
            calls = re.search(r'native_calls=(\d+)', summary)
            if mode != 'vm' and (not calls or int(calls.group(1)) == 0):
                raise RuntimeError(f'{name}/{mode}: no native calls; backend coverage is missing')
            print('PASS', name, mode, count, 'checks', summary, flush=True)
        return count

    ops = ['+', '-', '*', '/', '%', '//', '**', '<<', '>>', '&', '|', '^',
           '==', '!=', '<', '<=', '>', '>=']
    values = [
        '(-9223372036854775807 - 1)', '9223372036854775807',
        '9007199254740993', '-9007199254740993', '-2', '-1', '0', '1', '2',
        '3', '62', '63', '64', '-0.0', '0.0', '-2.5', '1.5',
        '9007199254740992.0', 'bc::exp(1000.0)', '-bc::exp(1000.0)',
        'bc::sqrt(-1.0)', 'true', 'false',
    ]

    def observe(expression):
        return (f'try: value = {expression}; bc::out>value; '
                'bc::out>bc::typeof(value); catch error: bc::out>error; ::ext\n')

    count = 0
    for group in range(3):
        source = '#inc basic as bc;\n'
        n = 0
        for op_i, op in enumerate(ops[group * 6:(group + 1) * 6]):
            name = f'op_{op_i}'
            source += f'func {name}(a,b): rt a {op} b; ::ext\n'
            pairs = [(a, b) for a in values for b in values]
            pairs += [(str(rng.randrange(-2**62, 2**62)),
                       str(rng.randrange(-80, 80))) for _ in range(80)]
            for a, b in pairs:
                source += observe(f'{name}({a}, {b})')
                n += 1
        count += run_case('numeric-matrix-' + str(group), source, n)
    # Randomly nested logic and comparisons: tests bool-vs-number and operand-returning semantics.
    source = '#inc basic as bc;\n'
    n = 0
    exprs = [
        '(a || b) == c', '(a && b) != c', '!(a || b)', 'bc::bool(a && b)',
        'bc::int(a || b)', '(a < b) == (b < c)', '(a == b) && (b != c)',
        'a || (b && c)', '(a && b) || c', '((a || b) && c) == true',
        'bc::bool(a || b) == bc::bool(c)', '(a > b) || (c < a)',
    ]
    for i, expression in enumerate(exprs):
        source += f'func check_{i}(a,b,c): rt {expression}; ::ext\n'
        for _ in range(80):
            a, b, c = [rng.choice(values) for _ in range(3)]
            source += observe(f'check_{i}({a},{b},{c})')
            n += 1
    count += run_case('boolean-matrix', source, n)
    source = '''#inc basic as bc;
    func mutate(v, alias, other, n, stop_at, bad_index):
        for i in thru n:
            bc::push(v, i + 1);
            slot = i % bc::len(v);
            alias[slot] += i;
            if i % 3 == 0:
                alias[bc::len(alias) - 1] *= 2;
            ::ext
            bc::push(other, i + 7);
            if i == stop_at: alias[bad_index] += 1; ::ext
        ::ext
        rt bc::len(v);
    ::ext
    func build(n, floating):
        v = [];
        for i in thru n:
            if floating: bc::push(v, i * 1.0); else: bc::push(v, i); ::ext
        ::ext
        rt v;
    ::ext
    '''
    n = 0
    for size in [0, 1, 2, 63, 64, 65, 127, 128, 129, 512, 2048]:
        for floating in ['false', 'true']:
            for same in [False, True]:
                for stop_at in [-1, 0, 67]:
                    other = 'v' if same else '[]'
                    source += f'v = build({size},{floating}); other = {other};\n'
                    source += (f'try: bc::out>mutate(v,v,other,140,{stop_at},999999); '
                               'catch error: bc::out>error; ::ext\n')
                    source += 'bc::out>v; bc::out>other;\n'
                    n += 1
    source += '''v = [1, "mixed", 3]; other = v;
    try: bc::out>mutate(v,v,other,140,-1,999999); catch error: bc::out>error; ::ext
    bc::out>v; bc::out>other;
    '''
    n += 1
    count += run_case('vector-matrix', source, n)

    source = '#inc basic as bc;\n'
    n = 0
    for fn in ['max', 'min', 'pow', 'atan2']:
        source += f'func math_{fn}(a,b): rt bc::{fn}(a,b); ::ext\n'
        for a in values:
            for b in values:
                source += observe(f'math_{fn}({a},{b})')
                n += 1
    source += 'func math_clamp(a,b,c): rt bc::clamp(a,b,c); ::ext\n'
    for _ in range(500):
        a, b, c = [rng.choice(values) for _ in range(3)]
        source += observe(f'math_clamp({a},{b},{c})')
        n += 1
    for fn in ['abs', 'round', 'floor', 'ceil', 'sqrt', 'sin', 'cos', 'tan',
               'asin', 'acos', 'atan', 'exp', 'log', 'log2', 'log10', 'tanh',
               'isnan', 'isinf']:
        source += f'func math_{fn}(a): rt bc::{fn}(a); ::ext\n'
        for a in values:
            source += observe(f'math_{fn}({a})')
            n += 1
    count += run_case('math-matrix', source, n)
    print('TOTAL', count, 'generated checks per mode', flush=True)


if __name__ == '__main__':
    main()
