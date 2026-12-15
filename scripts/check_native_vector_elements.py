#!/usr/bin/env python3
"""Check native collections, none returns, and output in both backends."""
import argparse
import os
from pathlib import Path
import re
import subprocess
import tempfile


def check_output_limit(binary, mode, env, work):
    source = Path(work) / 'output_limit.csy'
    piece = '0123456789abcdef'
    source.write_text(f'''#inc basic as bc;
func report_many(v,n):
    v[0] += 1;
    for i in thru n: bc::out>"{piece}"; ::ext
    rt v[0];
::ext
external = [0];
bc::out>report_many(external,3);
bc::out>report_many(external,4000);
bc::out>external;
''')
    expected = (piece + '\n') * 3 + '1\n' + (piece + '\n') * 4000 + '2\n[2]\n'
    run = subprocess.run([str(binary), str(source)], env=env, capture_output=True, text=True, timeout=180)
    if run.returncode or run.stdout != expected:
        raise RuntimeError(f'{mode}: output limit changed output or replayed a write\n{run.stderr}')
    completed = re.findall(r"'__csy_u\d+_report_many' called through native code", run.stderr)
    attempted = re.search(r'^  __csy_u\d+_report_many\s+jI\s+calls=2', run.stderr, re.MULTILINE)
    if len(completed) != 1 or not attempted:
        raise RuntimeError(f'{mode}: output limit did not exercise native retry\n{run.stderr}')
    print(f'PASS {mode}/output_limit: output and mutation happen once', flush=True)


def check_dict_limit(binary, mode, env, work):
    source = Path(work) / 'dict_limit.csy'
    source.write_text('''#inc basic as bc;
func count_with_locals(counts,n):
    counts["hits"] += 1;
    bc::out>counts;
    for i in thru n:
        bucket = {"count": i};
    ::ext
    rt counts["hits"];
::ext
external = {"hits": 0};
bc::out>count_with_locals(external,65536);
bc::out>count_with_locals(external,65537);
bc::out>external;
''')
    expected = '{"hits": 1}\n1\n{"hits": 2}\n2\n{"hits": 2}\n'
    run = subprocess.run([str(binary), str(source)], env=env, capture_output=True, text=True, timeout=180)
    completed = re.findall(r"'__csy_u\d+_count_with_locals' called through native code", run.stderr)
    attempted = re.search(r'^  __csy_u\d+_count_with_locals\s+DI\s+calls=2', run.stderr, re.MULTILINE)
    if run.returncode or run.stdout != expected or len(completed) != 1 or not attempted:
        raise RuntimeError(f'{mode}: dictionary limit did not restore writes and output on retry\n{run.stdout}\n{run.stderr}')
    print(f'PASS {mode}/dict_limit: output and mutation happen once', flush=True)


def main():
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--csyc', type=Path, default=root / 'csyc')
    parser.add_argument('--cases', type=Path, default=root / 'tests/cases')
    args = parser.parse_args()
    cases = {'native_vector_elements': ['flip', 'first_flag', 'local_flags', 'make_flags', 'grow_assign', 'replace_flag'],
             'native_nested_access': ['row_at', 'change', 'local_rows', 'nested_order', 'first_sum', 'root_alias', 'displaced', 'walk_rows', 'walk_record'],
             'native_none_calls': ['run', 'bump', 'relay', 'result_local', 'early', 'recur', 'clear_flag', 'run_rows', 'empty_none', 'bare_none', 'literal_none']}
    cases['native_chained_index'] = ['matrix_sum', 'preserve_target', 'assign_growing', 'read_local',
                                     'float_rows', 'bool_rows', 'cube_value', 'literal_float_rows',
                                     'literal_bool_rows', 'float_copy', 'preserve_read', 'replace_deep']
    cases['native_vector_truth'] = ['truth', 'neg', 'as_bool', 'local_truth', 'guarded', 'read_row']
    cases['native_output'] = ['report_n', 'report_order', 'report_none', 'quiet']
    cases['native_strings'] = ['selected', 'assemble', 'local_text', 'check_string', 'exact_strings',
                               'append_string', 'invalid_byte', 'make_many', 'change_strings', 'show_local_vector', 'keep_string']
    cases['native_dicts'] = ['build_count', 'read_key', 'write_key', 'inner_dict', 'indexed_order',
                             'stats', 'local_string_dict', 'float_dict', 'bool_dict']
    cases['native_string_chars'] = ['count_indexed', 'count_loop', 'last_after', 'rebuild', 'twice']
    error_calls = {'native_vector_elements': ['bool_fail', 'dense_flags'],
                   'native_nested_access': ['nested_fail'],
                   'native_none_calls': ['fail_after']}
    error_calls['native_chained_index'] = ['matrix_fail', 'skip_index', 'mixed_rows']
    error_calls['native_output'] = ['report_fail']
    error_calls['native_strings'] = ['fail_after_string', 'retry_string_vector']
    error_calls['native_dicts'] = ['fail_after_write', 'typed_retry']
    error_calls['native_string_chars'] = ['bad_index', 'many_distinct']
    cases['native_new_arrays'] = ['squares', 'filled', 'sieve', 'pick', 'tail', 'sized', 'walk']
    error_calls['native_new_arrays'] = ['past_end', 'read_at', 'bad_initial']
    with tempfile.TemporaryDirectory(prefix='csy-vector-elements-') as work:
        for mode in ['c', 'x64']:
            env = dict(os.environ, CSY_NATIVE_BACKEND=mode, CSY_NATIVE_STATS='1',
                       CSY_JIT_DEBUG='1', CSY_JIT_CACHE_DIR=str(Path(work) / mode))
            env.pop('CSY_NO_NATIVE_JIT', None)
            if mode == 'x64':
                env['CC'] = '/nonexistent/csy-no-cc'
            for case, required in cases.items():
                source = args.cases / (case + '.csy')
                run = subprocess.run([str(args.csyc.resolve()), str(source)], env=env,
                                     capture_output=True, text=True, timeout=180)
                if run.returncode or run.stdout != source.with_suffix('.expected').read_text():
                    raise RuntimeError(f'{mode}/{case}: result mismatch ({run.returncode})\n{run.stdout}\n{run.stderr}')
                for name in required:
                    pattern = r"'__csy_u\d+_" + name + r"' called through native code"
                    if not re.search(pattern, run.stderr):
                        raise RuntimeError(f'{mode}/{case}: {name} never completed natively\n{run.stderr}')
                variants = run.stderr.split('[csy-native-stats] variants')[-1].split('[csy-native-stats] declined calls')[0]
                for name in error_calls.get(case, []):
                    if not re.search(r'^  __csy_u\d+_' + name + r'\s+[^\n]*calls=[1-9]', variants, re.MULTILINE):
                        raise RuntimeError(f'{mode}/{case}: {name} did not exercise native error recovery\n{run.stderr}')
                if case == 'native_vector_truth':
                    for name, count in [('truth', 7), ('neg', 2), ('as_bool', 2), ('guarded', 2)]:
                        pattern = r"'__csy_u\d+_" + name + r"' called through native code"
                        if len(re.findall(pattern, run.stderr)) != count:
                            raise RuntimeError(f'{mode}/{case}: not all truthiness calls completed natively\n{run.stderr}')
                print(f'PASS {mode}/{case}: results and completed native calls', flush=True)
            check_output_limit(args.csyc.resolve(), mode, env, work)
            check_dict_limit(args.csyc.resolve(), mode, env, work)


if __name__ == '__main__':
    main()
