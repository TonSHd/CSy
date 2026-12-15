#!/usr/bin/env python3
"""Check ignored-call behavior and require native execution in both backends."""
import argparse
import os
from pathlib import Path
import re
import subprocess
import tempfile


def main():
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--csyc', type=Path, default=root / 'csyc')
    parser.add_argument('--cases', type=Path, default=root / 'tests/cases')
    args = parser.parse_args()
    source = args.cases / 'native_ignored_calls.csy'
    expected = source.with_suffix('.expected').read_text()
    required = ['discarded', 'nested', 'grow', 'stop_after_error',
                'argument_error', 'cast_error', 'recurse', 'call_order',
                'math_order', 'grow_then_fail', 'discard_mixed', 'live_registers']
    with tempfile.TemporaryDirectory(prefix='csy-ignored-calls-') as work:
        for mode in ['c', 'x64']:
            env = dict(os.environ, CSY_NATIVE_BACKEND=mode, CSY_NATIVE_STATS='1',
                       CSY_JIT_CACHE_DIR=str(Path(work) / mode))
            env.pop('CSY_NO_NATIVE_JIT', None)
            if mode == 'x64':
                env['CC'] = '/nonexistent/csy-no-cc'
            run = subprocess.run([str(args.csyc.resolve()), str(source)], env=env,
                                 capture_output=True, text=True, timeout=120)
            if run.returncode or run.stdout != expected:
                raise RuntimeError(f'{mode}: output/status mismatch ({run.returncode})\n{run.stderr}\n{run.stdout}')
            for name in required:
                pattern = r'__csy_u\d+_' + name + r'\s+\S+\s+calls=[1-9]'
                if not re.search(pattern, run.stderr):
                    raise RuntimeError(f'{mode}: {name} did not execute natively\n{run.stderr}')
            if not re.search(r'__loop_\w+\s+\S+\s+calls=[1-9]', run.stderr):
                raise RuntimeError(f'{mode}: outlined loop did not execute natively')
            print(f'PASS {mode}: results and native execution')


if __name__ == '__main__':
    main()
