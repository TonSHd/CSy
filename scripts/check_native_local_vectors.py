#!/usr/bin/env python3
"""Check vector ownership behavior and native execution in C and own x64."""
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
    cases = {
        'native_local_vectors': ['empty', 'literal', 'build', 'branch', 'floating',
                                 'compose', 'replace', 'mutate_then_fail',
                                 'forwarded', 'direct', 'mixed', 'bytes', 'borrowed'],
        'native_vector_lifetime': ['branches', 'recursive', 'replace_many', 'ordered',
                                   'append_fail', 'typed_fallback', 'large_numbers', 'consumed'],
    }
    with tempfile.TemporaryDirectory(prefix='csy-local-vectors-') as work:
        for mode in ['c', 'x64']:
            env = dict(os.environ, CSY_NATIVE_BACKEND=mode, CSY_NATIVE_STATS='1',
                       CSY_JIT_CACHE_DIR=str(Path(work) / mode))
            env.pop('CSY_NO_NATIVE_JIT', None)
            if mode == 'x64':
                env['CC'] = '/nonexistent/csy-no-cc'
            for case, required in cases.items():
                source = args.cases / (case + '.csy')
                run = subprocess.run([str(args.csyc.resolve()), str(source)], env=env,
                                     capture_output=True, text=True, timeout=180)
                if run.returncode or run.stdout != source.with_suffix('.expected').read_text():
                    raise RuntimeError(f'{mode}/{case}: output/status mismatch ({run.returncode})\n{run.stderr}\n{run.stdout}')
                variants = run.stderr.split('[csy-native-stats] declined calls')[0]
                for name in required:
                    pattern = r'^  __csy_u\d+_' + name + r'\s+[^\n]*calls=[1-9]'
                    if not re.search(pattern, variants, re.MULTILINE):
                        raise RuntimeError(f'{mode}: {name} did not execute natively\n{run.stderr}')
                # sum_local grows a vector through a helper before iterating it.
                # The conservative eligibility check keeps this combination in the VM.
                if case == 'native_local_vectors' and re.search(
                        r'^  __csy_u\d+_sum_local\s+[^\n]*calls=[1-9]', variants, re.MULTILINE):
                    raise RuntimeError(f'{mode}: sum_local should run in the VM\n{run.stderr}')
                print(f'PASS {mode}/{case}: results and native execution')


if __name__ == '__main__':
    main()
