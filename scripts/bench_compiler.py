#!/usr/bin/env python3
import argparse
import json
import os
import re
import shutil
import statistics
import subprocess
import sys
import tempfile
import threading
import time

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
PROFILE_LINE = re.compile(r"\[csy-profile\]\s+(native\s+)?(.*)")
PAIR = re.compile(r"(\w+)=([^\s]+)")


def numeric_function(k):
    if k % 3 == 0:
        return (
            f"func n{k}(a, b):\n"
            "    s = 0;\n"
            "    for i in thru a:\n"
            "        if i % 3 == 0:\n"
            "            s += i * b;\n"
            "        else:\n"
            "            s -= i;\n"
            "        ::ext\n"
            "    ::ext\n"
            f"    rt s + {k};\n"
            "::ext\n"
        )
    if k % 3 == 1:
        return (
            f"func n{k}(x, y):\n"
            "    t = 0.0;\n"
            "    i = 0;\n"
            "    while i < x:\n"
            f"        t += (i * 0.5) / (y + 1.0) + {k % 97}.25;\n"
            "        i += 1;\n"
            "    ::ext\n"
            "    rt t;\n"
            "::ext\n"
        )
    return (
        f"func n{k}(a, b):\n"
        "    if a < 2:\n"
        f"        rt a + b + {k};\n"
        "    ::ext\n"
        f"    rt n{k}(a - 1, b) + n{k}(a - 2, b) + {k % 13};\n"
        "::ext\n"
    )


def text_function(k):
    return (
        f"func s{k}(n):\n"
        '    acc = "";\n'
        "    for i in thru n:\n"
        f'        acc = acc + bc::str(i + {k}) + ",";\n'
        "    ::ext\n"
        "    rt bc::len(acc);\n"
        "::ext\n"
    )


def dict_function(k):
    return (
        f"func d{k}(n):\n"
        "    d = {};\n"
        "    for i in thru n:\n"
        f'        key = "k" + bc::str(i % {7 + k % 5});\n'
        "        if bc::has(d, key):\n"
        "            d[key] = d[key] + 1;\n"
        "        else:\n"
        "            d[key] = 1;\n"
        "        ::ext\n"
        "    ::ext\n"
        "    rt bc::len(bc::keys(d));\n"
        "::ext\n"
    )


def function_set(count, prefix_calls=40):
    parts = []
    calls = []
    for k in range(count):
        if k % 5 in (0, 1, 2):
            parts.append(numeric_function(k))
            if k % 3 != 2:
                calls.append(f"n{k}(30, 3)")
        elif k % 5 == 3:
            parts.append(text_function(k))
            calls.append(f"s{k}(20)")
        else:
            parts.append(dict_function(k))
            calls.append(f"d{k}(50)")
    step = max(1, len(calls) // prefix_calls)
    return "".join(parts), calls[::step]


def single_file_program(count):
    body, calls = function_set(count)
    main = "total = 0;\n" + "".join(f"total += {c};\n" for c in calls) + "say>total;\n"
    return "#inc basic as bc;\nusing bc::out as say;\n\n" + body + "\n" + main


def write_project(directory, files, per_file):
    os.makedirs(os.path.join(directory, "src"), exist_ok=True)
    main = ["#inc basic as bc;", "using bc::out as say;"]
    calls = []
    for f in range(files):
        body, local_calls = function_set(per_file, prefix_calls=2)
        name = f"mod{f}"
        with open(os.path.join(directory, "src", name + ".csy"), "w") as handle:
            handle.write("#inc basic as bc;\n\n" + body)
        main.append(f'#connect "{name}.csy";')
        calls.extend(f"{name}::{c}" for c in local_calls)
    main.append("total = 0;")
    main.extend(f"total += {c};" for c in calls)
    main.append("say>total;")
    with open(os.path.join(directory, "src", "main.csy"), "w") as handle:
        handle.write("\n".join(main) + "\n")
    with open(os.path.join(directory, "project.csp"), "w") as handle:
        handle.write('entry = "src/main.csy"\n')
    return os.path.join(directory, "project.csp")


AI_PROGRAM = """#inc basic as bc;
#inc ai as ai;
using bc::out as say;
batch = 16;
m = ai::model(batch, 32);
ai::sequential(m, [{"layer": "dense", "units": 64, "act": "tanh"}, {"layer": "dense", "units": 8}], 5);
tr = ai::compile(m, "mse", "mean");
x = bc::f64_array(batch * 32);
t = bc::f64_array(batch * 8);
for i in thru batch * 32:
    x[i] = ((i * 7) % 13) * 0.05;
::ext
for i in thru batch * 8:
    t[i] = ((i * 5) % 11) * 0.04;
::ext
for step in thru 20:
    ai::step(tr, x, t, 0.05);
::ext
say>ai::loss(tr, x, t);
"""


def parse_profile(text):
    merged = {}
    for line in text.splitlines():
        m = PROFILE_LINE.search(line)
        if not m or m.group(2).startswith("mem "):
            continue
        prefix = "native_" if m.group(1) else ""
        for key, value in PAIR.findall(m.group(2)):
            try:
                merged[prefix + key] = float(value)
            except ValueError:
                merged[prefix + key] = value
    return merged


def run_once(cmd, env_extra, cwd, timeout):
    env = dict(os.environ)
    env.update(env_extra)
    with tempfile.TemporaryFile() as out, tempfile.TemporaryFile() as err:
        started = time.perf_counter()
        proc = subprocess.Popen(cmd, stdout=out, stderr=err, env=env, cwd=cwd)
        watchdog = None
        if timeout is not None:
            watchdog = threading.Timer(timeout, proc.kill)
            watchdog.start()
        _, status, usage = os.wait4(proc.pid, 0)
        wall = (time.perf_counter() - started) * 1000.0
        if watchdog is not None:
            watchdog.cancel()
        proc.returncode = 0
        err.seek(0)
        stderr = err.read().decode("utf-8", "replace")
    return {
        "wall_ms": wall,
        "user_ms": usage.ru_utime * 1000.0,
        "sys_ms": usage.ru_stime * 1000.0,
        "rss_kib": usage.ru_maxrss,
        "exit": os.waitstatus_to_exitcode(status),
        "profile": parse_profile(stderr),
    }


def summarize(runs):
    keys = ["wall_ms", "user_ms", "sys_ms", "rss_kib"]
    result = {k: statistics.median(r[k] for r in runs) for k in keys}
    result["exit"] = runs[0]["exit"]
    profile = {}
    for key in runs[0]["profile"]:
        values = [r["profile"].get(key) for r in runs]
        if all(isinstance(v, float) for v in values):
            profile[key] = statistics.median(values)
        else:
            profile[key] = values[0]
    result["profile"] = profile
    result["runs"] = len(runs)
    return result


class Bench:
    def __init__(self, csyc, work, runs, cold_runs, timeout):
        self.csyc = csyc
        self.work = work
        self.runs = runs
        self.cold_runs = cold_runs
        self.timeout = timeout
        self.results = []
        self.counter = 0

    def fresh_cache(self):
        self.counter += 1
        path = os.path.join(self.work, f"cache{self.counter}")
        shutil.rmtree(path, ignore_errors=True)
        return path

    def measure(self, workload, mode, cmd, env, cold, cwd=None, runs=None):
        samples = []
        count = runs if runs is not None else (self.cold_runs if cold else self.runs)
        shared = None if cold else self.fresh_cache()
        base_env = dict(env)
        base_env["CSY_PROFILE"] = "1"
        if not cold:
            base_env["CSY_JIT_CACHE_DIR"] = shared
            run_once(cmd, base_env, cwd, self.timeout)
        for _ in range(count):
            e = dict(base_env)
            if cold:
                e["CSY_JIT_CACHE_DIR"] = self.fresh_cache()
            samples.append(run_once(cmd, e, cwd, self.timeout))
        summary = summarize(samples)
        summary.update({"workload": workload, "mode": mode})
        self.results.append(summary)
        return summary


def measure_edit(bench, workload, prime_cmd, edited_cmd, cwd):
    samples = []
    for _ in range(bench.cold_runs):
        env = {"CSY_PROFILE": "1", "CSY_JIT_CACHE_DIR": bench.fresh_cache()}
        run_once(prime_cmd, env, cwd, bench.timeout)
        samples.append(run_once(edited_cmd, env, cwd, bench.timeout))
    summary = summarize(samples)
    summary.update({"workload": workload, "mode": "build after edit"})
    bench.results.append(summary)
    return summary


def compile_ms(row):
    profile = row["profile"]
    if "main_total_ms" in profile and "vm_run_ms" in profile:
        return profile["main_total_ms"] - profile["vm_run_ms"]
    if "build_total_ms" in profile:
        return profile["build_total_ms"]
    return row["wall_ms"]


def print_table(results):
    header = ["workload", "mode", "wall", "cpu", "rss MiB", "lex", "parse", "sem", "codegen", "native", "cc", "cache"]
    rows = [header]
    for r in results:
        p = r["profile"]

        def f(key, scale=1.0):
            v = p.get(key)
            return f"{v * scale:.1f}" if isinstance(v, float) else "-"

        rows.append([
            r["workload"],
            r["mode"],
            f"{r['wall_ms']:.1f}",
            f"{r['user_ms'] + r['sys_ms']:.1f}",
            f"{r['rss_kib'] / 1024.0:.1f}",
            f("lex_cpu_ms"),
            f("parse_cpu_ms"),
            f("semantic_ms"),
            f("codegen_ms"),
            f("native_jit_ms"),
            f("native_cc_ms"),
            str(p.get("native_cache", "-")),
        ])
    widths = [max(len(row[i]) for row in rows) for i in range(len(header))]
    for index, row in enumerate(rows):
        print("  ".join(cell.ljust(widths[i]) if i < 2 else cell.rjust(widths[i]) for i, cell in enumerate(row)))
        if index == 0:
            print("  ".join("-" * w for w in widths))


def main():
    parser = argparse.ArgumentParser(description="Measure csyc compile time, startup and memory.")
    parser.add_argument("--csyc", default=os.path.join(ROOT, "csyc"))
    parser.add_argument("--runs", type=int, default=5)
    parser.add_argument("--cold-runs", type=int, default=3)
    parser.add_argument("--sizes", default="20,200,2000", help="function counts for generated single-file programs")
    parser.add_argument("--project", default="40x25", help="FILESxFUNCTIONS for the generated multi-file project, or none")
    parser.add_argument("--huge", type=int, default=0, help="function count for one very large program (0 skips it)")
    parser.add_argument("--timeout", type=float, default=900.0)
    parser.add_argument("--only", default="", help="comma separated workload name prefixes to run")
    parser.add_argument("--out", default="")
    parser.add_argument("--keep", action="store_true")
    args = parser.parse_args()

    csyc = os.path.abspath(args.csyc)
    if not os.access(csyc, os.X_OK):
        print(f"csyc not found at {csyc}; build it first", file=sys.stderr)
        return 2
    work = tempfile.mkdtemp(prefix="csyc-bench-")
    bench = Bench(csyc, work, args.runs, args.cold_runs, args.timeout)
    only = [p for p in args.only.split(",") if p]

    def wanted(name):
        return not only or any(name.startswith(p) for p in only)

    workloads = []
    hello = os.path.join(work, "hello.csy")
    with open(hello, "w") as handle:
        handle.write("#inc basic as bc;\nbc::out>1;\n")
    workloads.append(("hello", hello, "file"))
    for name in ("fib", "sieve", "dict_count", "matmul"):
        path = os.path.join(ROOT, "tests", "bench", name + ".csy")
        if os.path.exists(path):
            workloads.append((name, path, "file"))
    for size in [int(s) for s in args.sizes.split(",") if s]:
        path = os.path.join(work, f"gen{size}.csy")
        with open(path, "w") as handle:
            handle.write(single_file_program(size))
        workloads.append((f"gen{size}", path, "file"))
    if args.huge > 0:
        path = os.path.join(work, f"huge{args.huge}.csy")
        with open(path, "w") as handle:
            handle.write(single_file_program(args.huge))
        workloads.append((f"huge{args.huge}", path, "file"))
    if args.project != "none":
        files, per_file = [int(v) for v in args.project.split("x")]
        project_dir = os.path.join(work, "project")
        workloads.append((f"proj{files}x{per_file}", write_project(project_dir, files, per_file), "project"))
    ai_path = os.path.join(work, "ai_small.csy")
    with open(ai_path, "w") as handle:
        handle.write(AI_PROGRAM)
    workloads.append(("ai_small", ai_path, "file"))

    if wanted("startup"):
        bench.measure("startup", "csyc (usage)", [csyc], {}, cold=False)

    for name, path, kind in workloads:
        if not wanted(name):
            continue
        size = os.path.getsize(path)
        print(f"[bench] {name}  ({size / 1024.0:.1f} KiB)", file=sys.stderr, flush=True)
        cwd = os.path.dirname(path)
        out_object = os.path.join(work, name + ".cso")
        bench.measure(name, "build native cold", [csyc, "build", path, "-o", out_object], {}, cold=True, cwd=cwd)
        bench.measure(name, "build native warm", [csyc, "build", path, "-o", out_object], {}, cold=False, cwd=cwd)
        if kind == "file":
            edited = os.path.join(work, name + "_edited.csy")
            with open(path) as source, open(edited, "w") as target:
                target.write("# edited\n" + source.read())
            measure_edit(
                bench,
                name,
                [csyc, "build", path, "-o", out_object],
                [csyc, "build", edited, "-o", out_object + ".edited"],
                cwd,
            )
        bench.measure(name, "build c cold", [csyc, "build", path, "-o", out_object], {"CSY_NATIVE_BACKEND": "c"}, cold=True, cwd=cwd)
        bench.measure(name, "build x64 cold", [csyc, "build", path, "-o", out_object], {"CSY_NATIVE_BACKEND": "x64"}, cold=True, cwd=cwd)
        bench.measure(name, "build no native", [csyc, "build", path, "-o", out_object[:-4] + ".plain.cso"], {"CSY_NO_NATIVE_JIT": "1"}, cold=False, cwd=cwd)
        bench.measure(name, "run native warm", [csyc, path], {}, cold=False, cwd=cwd)
        bench.measure(name, "run object", [csyc, "run", out_object], {}, cold=False, cwd=cwd)
        bench.measure(name, "run plain object", [csyc, "run", out_object[:-4] + ".plain.cso"], {}, cold=False, cwd=cwd)

    if wanted("hello"):
        exe = os.path.join(work, "hello_exe")
        subprocess.run([csyc, "build", hello, "--exe", "-o", exe], capture_output=True)
        if os.path.exists(exe):
            bench.measure("hello", "standalone exe", [exe], {}, cold=False)

    print_table(bench.results)
    if args.out:
        with open(args.out, "w") as handle:
            json.dump(bench.results, handle, indent=1)
    if args.keep:
        print(f"[bench] files kept in {work}", file=sys.stderr)
    else:
        shutil.rmtree(work, ignore_errors=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
