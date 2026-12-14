#!/usr/bin/env python3
"""check.py -- validate a showcase record and catch a hand-edited field.

  check.py RECORD --grxgpu PATH --tooldir PATH [--build DIR]
  check.py RECORD --static

The static checks open every file the record names: the source digest, the
trace digest, and the launches against the trace's launch slices. They also
hold the pass mark to the rule in tools/showcase/README.md. A hand edit to
cycles, pass or stdout fails here when it disagrees with another field or with
the trace.

The re-run repeats the recording into a temporary directory and compares every
field a run decides: source, backend, build, grxcc, sysroot, device, result
and launches. recorded_at and the trace digest are not compared -- the trace's
ts and dur fields are host-clock time and change on every run. A hand edit
that rewrote a field and every cross-reference still fails here.
"""
import argparse
import hashlib
import json
import os
import pathlib
import re
import subprocess
import sys
import tempfile

ROOT = pathlib.Path(__file__).resolve().parents[2]
RECORD_SH = ROOT / "tools/showcase/record.sh"
WORKLOAD = ROOT / "tools/showcase/workload.json"

TOP_KEYS = {
    "schema", "sample", "source", "backend", "build", "grxcc", "sysroot",
    "device", "recorded_at", "result", "launches", "trace",
}
RERUN_COMPARED = (
    "sample", "source", "backend", "build", "grxcc", "sysroot", "device",
    "result", "launches",
)
TIMESTAMP = re.compile(r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}Z$")
HEX64 = re.compile(r"^[0-9a-f]{64}$")


class CheckError(Exception):
    pass


def require(cond, msg):
    if not cond:
        raise CheckError(msg)


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 16), b""):
            h.update(chunk)
    return h.hexdigest()


def exact_keys(obj, keys, where):
    require(isinstance(obj, dict), f"{where} is not an object")
    got = set(obj)
    missing = sorted(keys - got)
    extra = sorted(got - keys)
    require(not missing, f"{where} is missing {missing}")
    require(not extra, f"{where} has unknown fields {extra}")


def launch_slices(trace):
    launches = []
    for event in trace.get("traceEvents", []):
        if event.get("ph") == "X" and event.get("cat") == "launch":
            args = event.get("args", {})
            cycles = args.get("device.cycles")
            launches.append({
                "name": event.get("name", ""),
                "cycles": None if cycles is None else int(cycles),
            })
    return launches


def check_pass_mark(result, kind):
    if kind == "sanitizer":
        lines = [line.strip() for line in result["stderr"].splitlines() if line.strip()]
        mark = lines[-1] if lines else ""
        require(result["mark"] == mark,
                f"mark {result['mark']!r} is not the last non-empty stderr line {mark!r}")
        want = (result["exit_code"] != 0
                and re.match(r"^grx-sanitize: \d+ findings?$", mark) is not None
                and "=== grx-sanitize:" in result["stderr"])
        require(result["pass"] is want,
                f"pass is {result['pass']!r} but exit code {result['exit_code']}, "
                f"mark {mark!r} and the report give {want!r}")
        return
    lines = [line.strip() for line in result["stdout"].splitlines() if line.strip()]
    mark = lines[-1] if lines else ""
    require(result["mark"] == mark,
            f"mark {result['mark']!r} is not the last non-empty stdout line {mark!r}")
    want = result["exit_code"] == 0 and mark.startswith("PASSED")
    require(result["pass"] is want,
            f"pass is {result['pass']!r} but exit code {result['exit_code']} "
            f"and mark {mark!r} give {want!r}")


def static_check(record, record_path):
    with open(WORKLOAD, encoding="utf-8") as f:
        workload = json.load(f)
    by_name = {item["name"]: item for item in workload["items"]}

    exact_keys(record, TOP_KEYS, "record")
    require(type(record["schema"]) is int and record["schema"] == 1,
            "schema is not 1")
    sample = record["sample"]
    require(isinstance(sample, str) and sample in by_name,
            f"sample {sample!r} is not in tools/showcase/workload.json")
    item = by_name[sample]
    require(pathlib.Path(record_path).name == f"{sample}.json",
            f"record file is not named {sample}.json")

    source = record["source"]
    exact_keys(source, {"path", "sha256"}, "source")
    require(source["path"] == item["source"],
            f"source path {source['path']!r} is not the workload's {item['source']!r}")
    src = ROOT / source["path"]
    require(src.is_file(), f"source {source['path']} does not exist")
    require(HEX64.match(source["sha256"] or "") is not None, "source.sha256 is not a sha256")
    require(sha256_file(src) == source["sha256"],
            f"source digest does not match {source['path']}")

    backend = record["backend"]
    require(isinstance(backend, str) and backend, "backend is empty")
    require(isinstance(record["recorded_at"], str)
            and TIMESTAMP.match(record["recorded_at"]) is not None,
            "recorded_at is not a UTC timestamp")

    build = record["build"]
    exact_keys(build, {"sha", "dirty"}, "build")
    require(isinstance(build["sha"], str) and re.match(r"^[0-9a-f]{40}$", build["sha"]),
            "build.sha is not a git SHA")
    require(type(build["dirty"]) is bool, "build.dirty is not true or false")

    exact_keys(record["grxcc"], {"sha256"}, "grxcc")
    require(HEX64.match(record["grxcc"]["sha256"] or "") is not None,
            "grxcc.sha256 is not a sha256")

    sysroot = record["sysroot"]
    exact_keys(sysroot, {"version", "device_configs", "toolchain"}, "sysroot")
    require(isinstance(sysroot["version"], str) and sysroot["version"],
            "sysroot.version is empty")
    for key in ("device_configs", "toolchain"):
        require(sysroot[key] is None or isinstance(sysroot[key], str),
                f"sysroot.{key} is not a string or null")

    device = record["device"]
    require(isinstance(device, dict), "device is not an object")
    require(device.get("name"), "device.name is empty")
    require(device.get("backend") == backend,
            f"device.backend {device.get('backend')!r} is not the record's {backend!r}")

    result = record["result"]
    exact_keys(result, {"exit_code", "pass", "mark", "stdout", "stderr"}, "result")
    require(type(result["exit_code"]) is int, "result.exit_code is not an integer")
    require(type(result["pass"]) is bool, "result.pass is not true or false")
    for key in ("mark", "stdout", "stderr"):
        require(isinstance(result[key], str), f"result.{key} is not a string")
    check_pass_mark(result, item["kind"])

    trace = record["trace"]
    exact_keys(trace, {"path", "sha256"}, "trace")
    trace_rel = trace["path"]
    require(isinstance(trace_rel, str) and trace_rel, "trace.path is empty")
    trace_parts = pathlib.PurePosixPath(trace_rel)
    require(not trace_parts.is_absolute() and ".." not in trace_parts.parts,
            "trace.path must stay beside the record")
    trace_path = pathlib.Path(record_path).resolve().parent / trace_parts
    require(trace_path.is_file(), f"trace {trace_rel} does not exist")
    require(HEX64.match(trace["sha256"] or "") is not None, "trace.sha256 is not a sha256")
    require(sha256_file(trace_path) == trace["sha256"],
            f"trace digest does not match {trace_rel}")
    try:
        with open(trace_path, encoding="utf-8") as f:
            trace_doc = json.load(f)
    except (OSError, ValueError) as exc:
        raise CheckError(f"trace {trace_rel} is not readable JSON: {exc}")

    launches = record["launches"]
    require(isinstance(launches, list), "launches is not a list")
    for i, launch in enumerate(launches):
        exact_keys(launch, {"name", "cycles"}, f"launches[{i}]")
        require(isinstance(launch["name"], str), f"launches[{i}].name is not a string")
        require(launch["cycles"] is None
                or (type(launch["cycles"]) is int and launch["cycles"] >= 0),
                f"launches[{i}].cycles is not a non-negative integer or null")
    from_trace = launch_slices(trace_doc)
    require(launches == from_trace,
            f"launches {launches!r} disagree with the trace's launch slices {from_trace!r}")

    print(f"  ok    source digest matches {source['path']}")
    print(f"  ok    trace digest matches and {len(launches)} launch slice(s) agree")
    print("  ok    pass mark agrees with its verdict stream and exit code")


def diff(a, b, path=""):
    if type(a) is not type(b):
        return [(path or "record", a, b)]
    if isinstance(a, dict):
        out = []
        for key in sorted(set(a) | set(b)):
            sub = f"{path}.{key}" if path else key
            if key not in a or key not in b:
                out.append((sub, a.get(key, "<missing>"), b.get(key, "<missing>")))
            else:
                out += diff(a[key], b[key], sub)
        return out
    if isinstance(a, list):
        if len(a) != len(b):
            return [(path or "record", a, b)]
        out = []
        for i, (x, y) in enumerate(zip(a, b)):
            out += diff(x, y, f"{path}[{i}]")
        return out
    if a != b:
        return [(path or "record", a, b)]
    return []


def short(value):
    text = json.dumps(value)
    return text if len(text) <= 120 else text[:117] + "..."


def rerun_check(record, record_path, args):
    require(args.grxgpu, "--grxgpu <path> is required unless --static is given")
    with open(WORKLOAD, encoding="utf-8") as f:
        items = {item["name"]: item for item in json.load(f)["items"]}
    volatile = items[record["sample"]].get("stdout_volatile")
    require(os.environ.get("VORTEX_PATH"),
            "VORTEX_PATH must point at an installed GRX-G100 sysroot")
    env = os.environ.copy()
    with tempfile.TemporaryDirectory() as tmp:
        cmd = [
            "bash", str(RECORD_SH),
            "--grxgpu", args.grxgpu,
            "--tooldir", args.tooldir,
            "--out", tmp,
            "--backend", record["backend"],
            "--build", args.build,
            record["sample"],
        ]
        proc = subprocess.run(cmd, env=env, capture_output=True, text=True)
        if proc.returncode != 0:
            raise CheckError(
                "re-run failed:\n" + (proc.stderr or proc.stdout).rstrip())
        fresh_path = pathlib.Path(tmp) / pathlib.Path(record_path).name
        with open(fresh_path, encoding="utf-8") as f:
            fresh = json.load(f)
    def comparable(rec):
        # A program that prints a host-clock duration cannot print the same
        # number twice. The record keeps what it printed; only the comparison
        # masks that span, and the workload entry says which span.
        out = json.loads(json.dumps(rec))
        if volatile:
            out["result"]["stdout"] = re.sub(volatile, "<volatile>",
                                             out["result"]["stdout"])
            out["result"]["mark"] = re.sub(volatile, "<volatile>",
                                           out["result"]["mark"])
        return out

    record_cmp, fresh_cmp = comparable(record), comparable(fresh)
    problems = []
    for key in RERUN_COMPARED:
        for where, want, got in diff(record_cmp[key], fresh_cmp[key], key):
            problems.append(f"{where}: record has {short(want)}, re-run has {short(got)}")
    if problems:
        raise CheckError("re-run disagrees with the record:\n" + "\n".join(
            f"        {p}" for p in problems))
    note = " (stdout compared with the elapsed time masked)" if volatile else ""
    print("  ok    re-run reproduces source, build, device, result and launches" + note)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("record", help="path to the record JSON file")
    parser.add_argument("--static", action="store_true",
                        help="check the record against its files only; do not re-run")
    parser.add_argument("--grxgpu", default=os.environ.get("GRXGPU", ""))
    parser.add_argument("--tooldir", default=os.environ.get("TOOLDIR",
                                                            os.path.expanduser("~/tools")))
    parser.add_argument("--build", default=str(ROOT / "build-showcase"))
    args = parser.parse_args()

    record_path = pathlib.Path(args.record)
    try:
        require(record_path.is_file(), f"no record at {args.record}")
        with open(record_path, encoding="utf-8") as f:
            record = json.load(f)
        static_check(record, record_path)
        if not args.static:
            rerun_check(record, record_path, args)
    except CheckError as exc:
        print(f"  FAIL  {args.record}: {exc}")
        return 1
    except (OSError, ValueError) as exc:
        print(f"  FAIL  {args.record}: {exc}")
        return 1
    print(f"  ok    {args.record} checked")
    return 0


if __name__ == "__main__":
    sys.exit(main())
