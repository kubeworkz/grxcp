#!/usr/bin/env python3
"""bundle.py -- build and validate a showcase bundle.

  bundle.py build --records DIR --out DIR --backend NAME
  bundle.py validate --bundle DIR

A bundle is a manifest.json plus one record and one trace per workload item.
The manifest carries the build SHA, the tool versions and a digest for every
file. validate opens every file, runs the record's static checks, and requires
the verdicts the showcase promises: every sample PASSED, the sanitizer run
found its planted bug, and the library run recorded. The library run's own
verdict is the bench's, and it is red on this sysroot by design.
"""
import argparse
import datetime
import hashlib
import json
import pathlib
import re
import shutil
import subprocess
import sys

ROOT = pathlib.Path(__file__).resolve().parents[2]
WORKLOAD = ROOT / "tools/showcase/workload.json"
CHECK = ROOT / "tools/showcase/check.py"

MANIFEST_KEYS = {"schema", "backend", "build", "grxcc", "sysroot",
                 "created_at", "items"}
ITEM_KEYS = {"name", "kind", "pass", "mark", "record", "record_sha256",
             "trace", "trace_sha256"}
TIMESTAMP = re.compile(r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}Z$")
HEX64 = re.compile(r"^[0-9a-f]{64}$")


class BundleError(Exception):
    pass


def require(cond, msg):
    if not cond:
        raise BundleError(msg)


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 16), b""):
            h.update(chunk)
    return h.hexdigest()


def workload_items():
    with open(WORKLOAD, encoding="utf-8") as f:
        return json.load(f)["items"]


def exact_keys(obj, keys, where):
    require(isinstance(obj, dict), f"{where} is not an object")
    missing = sorted(keys - set(obj))
    extra = sorted(set(obj) - keys)
    require(not missing, f"{where} is missing {missing}")
    require(not extra, f"{where} has unknown fields {extra}")


def static_check(record_path):
    proc = subprocess.run(
        [sys.executable, str(CHECK), str(record_path), "--static"],
        capture_output=True, text=True)
    if proc.returncode != 0:
        raise BundleError(
            f"{record_path.name} fails its static checks:\n"
            + (proc.stdout or proc.stderr).rstrip())


def verdict_ok(item, record):
    if item["kind"] == "sample":
        return record["result"]["pass"] is True
    if item["kind"] == "sanitizer":
        return record["result"]["pass"] is True
    return True   # the library run records the bench's own verdict


def build(records, out, backend):
    items = workload_items()
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    manifest_items = []
    base = None
    for item in items:
        rec_path = records / f"{item['name']}.json"
        require(rec_path.is_file(), f"missing record {rec_path}")
        static_check(rec_path)
        with open(rec_path, encoding="utf-8") as f:
            rec = json.load(f)
        require(rec["sample"] == item["name"],
                f"{rec_path.name} names {rec['sample']!r}, not {item['name']!r}")
        require(rec["backend"] == backend,
                f"{rec_path.name} was recorded on {rec['backend']!r}, not {backend!r}")
        if base is None:
            base = {k: rec[k] for k in ("build", "grxcc", "sysroot")}
        else:
            for key in base:
                require(rec[key] == base[key],
                        f"{rec_path.name} has a different {key} from the first record")
        trace_rel = rec["trace"]["path"]
        trace_path = rec_path.parent / trace_rel
        require(trace_path.is_file(), f"missing trace {trace_path}")
        shutil.copyfile(rec_path, out / rec_path.name)
        shutil.copyfile(trace_path, out / trace_path.name)
        manifest_items.append({
            "name": item["name"],
            "kind": item["kind"],
            "pass": rec["result"]["pass"],
            "mark": rec["result"]["mark"],
            "record": rec_path.name,
            "record_sha256": sha256_file(out / rec_path.name),
            "trace": trace_path.name,
            "trace_sha256": sha256_file(out / trace_path.name),
        })
        require(verdict_ok(item, rec),
                f"{item['name']} did not pass: {rec['result']['mark']!r}")

    manifest = {
        "schema": 1,
        "backend": backend,
        "build": base["build"],
        "grxcc": base["grxcc"],
        "sysroot": base["sysroot"],
        "created_at": datetime.datetime.now(datetime.timezone.utc)
                              .strftime("%Y-%m-%dT%H:%M:%SZ"),
        "items": manifest_items,
    }
    with open(out / "manifest.json", "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)
        f.write("\n")
    print(f"  ok    bundle {out}: {len(items)} items, backend {backend}, "
          f"build {base['build']['sha'][:7]}")


def validate(bundle):
    manifest_path = bundle / "manifest.json"
    require(manifest_path.is_file(), f"no manifest at {manifest_path}")
    with open(manifest_path, encoding="utf-8") as f:
        manifest = json.load(f)
    exact_keys(manifest, MANIFEST_KEYS, "manifest")
    require(type(manifest["schema"]) is int and manifest["schema"] == 1,
            "manifest schema is not 1")
    require(isinstance(manifest["backend"], str) and manifest["backend"],
            "manifest backend is empty")
    require(isinstance(manifest["created_at"], str)
            and TIMESTAMP.match(manifest["created_at"]) is not None,
            "manifest created_at is not a UTC timestamp")
    for key in ("build", "grxcc", "sysroot"):
        require(isinstance(manifest[key], dict), f"manifest {key} is not an object")
    require(isinstance(manifest["build"].get("sha"), str)
            and re.match(r"^[0-9a-f]{40}$", manifest["build"]["sha"]),
            "manifest build.sha is not a git SHA")
    require(HEX64.match(manifest["grxcc"].get("sha256") or "") is not None,
            "manifest grxcc.sha256 is not a sha256")
    require(isinstance(manifest["items"], list), "manifest items is not a list")

    items = workload_items()
    by_name = {item["name"]: item for item in items}
    seen = set()
    for entry in manifest["items"]:
        exact_keys(entry, ITEM_KEYS, "manifest item")
        name = entry["name"]
        require(name in by_name, f"manifest names unknown item {name!r}")
        require(name not in seen, f"manifest lists {name!r} twice")
        seen.add(name)
        item = by_name[name]
        require(entry["kind"] == item["kind"],
                f"{name}: manifest kind {entry['kind']!r} is not {item['kind']!r}")
        require(entry["record"] == f"{name}.json",
                f"{name}: record is {entry['record']!r}")
        require(entry["trace"] == f"{name}.trace.json",
                f"{name}: trace is {entry['trace']!r}")
        rec_path = bundle / entry["record"]
        trace_path = bundle / entry["trace"]
        require(rec_path.is_file(), f"{name}: missing {entry['record']}")
        require(trace_path.is_file(), f"{name}: missing {entry['trace']}")
        require(sha256_file(rec_path) == entry["record_sha256"],
                f"{name}: record digest does not match the manifest")
        require(sha256_file(trace_path) == entry["trace_sha256"],
                f"{name}: trace digest does not match the manifest")
        static_check(rec_path)
        with open(rec_path, encoding="utf-8") as f:
            rec = json.load(f)
        require(rec["backend"] == manifest["backend"],
                f"{name}: record backend is {rec['backend']!r}")
        for key in ("build", "grxcc", "sysroot"):
            require(rec[key] == manifest[key],
                    f"{name}: record {key} does not match the manifest")
        require(rec["result"]["pass"] is entry["pass"]
                and rec["result"]["mark"] == entry["mark"],
                f"{name}: manifest verdict does not match the record")
        require(verdict_ok(item, rec),
                f"{name} did not pass: {rec['result']['mark']!r}")
    require(seen == set(by_name),
            "manifest is missing " + ", ".join(sorted(set(by_name) - seen)))
    print(f"  ok    bundle {bundle}: {len(seen)} items, backend "
          f"{manifest['backend']}, build {manifest['build']['sha'][:7]}")


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    p_build = sub.add_parser("build")
    p_build.add_argument("--records", required=True)
    p_build.add_argument("--out", required=True)
    p_build.add_argument("--backend", required=True)
    p_check = sub.add_parser("validate")
    p_check.add_argument("--bundle", required=True)
    args = parser.parse_args()
    try:
        if args.command == "build":
            build(pathlib.Path(args.records), pathlib.Path(args.out),
                  args.backend)
        else:
            validate(pathlib.Path(args.bundle))
    except BundleError as exc:
        print(f"  FAIL  {exc}")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
