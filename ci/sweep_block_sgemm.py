#!/usr/bin/env python3
"""Does grxBLAS pick the right sgemm kernel for the block, IN THE BLOCK?

tests/bench/sgemm_sweep.cpp answers the same question for GEMMs measured alone.
That is not the same question, and for most of a year the two appeared to give
opposite answers: the sweep said blocking wins at attention's 8x8x8 batch-2
shape by 1.39x, and the block profile said shipping that rule cost 3766 cycles.
The rule that loses in isolation was kept on the strength of the block number.

The block number was wrong. Attention is four launches sharing one probe
buffer, MCYCLE is not comparable across launches, and the "cost of attention"
was a maximum over four unrelated clocks -- see include/grx/grx_cycles.h. The
conflict was never real.

WHAT THIS DOES INSTEAD, and why it is not just the sweep again. It runs the
whole transformer block, flips EXACTLY ONE of its sgemm calls to a different
kernel, and runs it again -- once per call per alternative, at every shape the
bench measures. Nothing else moves. That is the only way to price one stage's
kernel choice where the stage actually lives, next to the launches it shares a
machine with.

Every flip is CONFIRMED against the trace rather than assumed. Asking for a
kernel is not the same as getting one: a floor in the decision, a module without
that entry point, and a misspelled variable all look identical from out here,
and all three would show up as "this flip changed nothing" -- which reads like
evidence about the kernel and is evidence about the harness.

ONLY CALLS INSIDE A MEASURED STAGE ARE PRICED, and finding out why took a wrong
turn worth recording. The block bench makes one sgemm before any probe is
attached -- an availability check, 1x1x1 -- and flipping THAT call moved the
block total by 659 cycles. It is in no stage; its only route into a stage-sum is
the machine state it leaves for the first stage that runs. The first attempt at
a fix was to warm both kernel paths before measuring, on the theory that a
profiler should not measure its own warm-up. It did not work: the warm-up calls
simply became the last thing to run before stage one, and flipping THEM moved
the total instead. The artifact is structural -- whatever runs last before the
first measured stage perturbs it -- so the honest response is to price only what
is measured. The library reports which calls carried a probe; those are the
ones.

Calls are selected by INDEX, not by shape, because shape does not tell the
block's stages apart: at S=8 attention's two GEMMs are both 8x8x8, and at S=16
the qkv projection and attention's output GEMM are both 8x16x16. See the
measurement-hook note in src/libs/grxblas/grxblas.cpp.

THE GATE: no single flip may make the block faster. A flip that helps is the
rule picking the slower kernel for that call, in place, with everything else
held still -- which is the only kind of wrongness that can make a program
slower than it was before the tuned kernel existed. Declining a win is
reported, not gated, for the same reason the isolated sweep does that.
"""

import argparse
import csv
import glob
import json
import os
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)


def totals_of(doc):
    """Block total per shape, from the same valid stages the bench reports."""
    return [sum(st["span"] for st in sh["stages"] if st["valid"])
            for sh in doc["shapes"]]


def score(flips):
    """Split priced flips into the ones that helped and the ones that hurt.

    Pure, so it can be self-tested without a device. A flip is priced against a
    baseline of its OWN shape -- the sweep runs one sequence length at a time --
    so there is nothing here to sum across shapes and nothing to dilute.
    """
    helped = sorted([f for f in flips if f["delta"] < 0],
                    key=lambda f: f["delta"])
    hurt = sorted([f for f in flips if f["delta"] > 0],
                  key=lambda f: -f["delta"])
    return helped, hurt


KERNELS = ("naive", "rb", "2d", "4x2", "4x4")

# The measurement hook that forces each kernel. Not API -- see the note in
# src/libs/grxblas/grxblas.cpp. Each takes a list of call indices.
ENV_FOR = {
    "naive": "GRXBLAS_SGEMM_NAIVE",
    "rb": "GRXBLAS_SGEMM_RB",
    "2d": "GRXBLAS_SGEMM_2D",
    "4x2": "GRXBLAS_SGEMM_4X2",
    "4x4": "GRXBLAS_SGEMM_4X4",
}


# A HANGING FLIP MUST COST ONE RUN, NOT THE SWEEP. A clean block run takes a
# few seconds on simx. sgemm_4x4 at S=16 call 6 once spun without end, and the
# sweep waited with it until it was killed from outside, having checked fewer
# calls than it set out to. The bound is generous so a slow machine is not taken
# for a hang; it exists to turn a stuck kernel into a reported result.
RUN_TIMEOUT_S = 120.0

# A DUMP COMES FROM THE LIVE PROCESS, so the watchdog fires AT the bound and the
# kill waits a few seconds longer than it. Without the margin the timeout would
# reap the process before it could read its own threads and queue.
DUMP_GRACE_S = 5.0
WATCHDOG_SRC = os.path.join(HERE, "stall_watchdog.c")


class RunTimeout(Exception):
    """A block run was killed after RUN_TIMEOUT_S seconds."""

    def __init__(self, message, dump=None):
        super().__init__(message)
        self.dump = dump


def build_watchdog(tmp):
    """The preload that dumps a stalled run; None when gcc cannot build it."""
    out = os.path.join(tmp, "libstall_watch.so")
    try:
        r = subprocess.run(["gcc", "-O2", "-shared", "-fPIC", "-o", out,
                            WATCHDOG_SRC, "-lpthread"],
                           capture_output=True, text=True)
    except OSError:
        return None
    return out if r.returncode == 0 else None


def find_stall_dump(prefix):
    """The dump the watchdog wrote for this run, or None.

    The watchdog adds the pid, because the bench forks and two processes
    sharing one file would interleave the maps of two address spaces.
    """
    for path in sorted(glob.glob(prefix + ".*")):
        try:
            with open(path, errors="replace") as f:
                if "=== HOST" in f.read():
                    return path
        except OSError:
            continue
    return None


def run_block(binary, env_extra, out_json, trace=None, shape=None,
              watchdog=None, dump=None):
    env = dict(os.environ)
    for k in list(ENV_FOR.values()) + ["GRXBLAS_SGEMM_TRACE"]:
        env.pop(k, None)
    env.update(env_extra)
    if trace:
        env["GRXBLAS_SGEMM_TRACE"] = trace
    timeout = RUN_TIMEOUT_S
    if watchdog and dump:
        preload = env.get("LD_PRELOAD", "")
        env["LD_PRELOAD"] = f"{watchdog} {preload}".strip()
        env["STALL_WATCH_SECONDS"] = f"{RUN_TIMEOUT_S:.0f}"
        env["STALL_WATCH_OUT"] = dump
        timeout += DUMP_GRACE_S
    # --sweep: the bench's differential control is about the block as it ships,
    # and every run here has one of its GEMMs forced onto another kernel. See
    # the flag's note in tests/bench/block_cycles.cpp. Nothing else is
    # suppressed and the JSON is the same.
    #
    # --only-shape: a flipped call belongs to exactly one sequence length, so
    # running the other one cannot change the answer. It also makes each flip a
    # comparison against a baseline of its own configuration.
    argv = [binary, "--out", out_json, "--sweep"]
    if shape is not None:
        argv += ["--only-shape", str(shape)]
    try:
        r = subprocess.run(argv, env=env, capture_output=True, text=True,
                           timeout=timeout)
    except subprocess.TimeoutExpired:
        # subprocess.run() kills and reaps the child before it raises this.
        raise RunTimeout(
            f"killed after {RUN_TIMEOUT_S:.0f}s") from None
    found = find_stall_dump(dump) if dump else None
    if found:
        raise RunTimeout(f"stopped at {RUN_TIMEOUT_S:.0f}s", found)
    if r.returncode == 77:
        return None, 77
    if r.returncode != 0:
        sys.stdout.write(r.stdout[-2000:])
        return None, r.returncode
    with open(out_json) as f:
        return json.load(f), 0


def read_trace(path):
    """call index -> the row the library wrote for it."""
    with open(path) as f:
        return {int(r["call"]): r for r in csv.DictReader(f)}


def shape_of(row):
    return (f'{row["m"]}x{row["n"]}x{row["k"]}'
            + (f'b{row["batch"]}' if row["batch"] != "1" else "")
            + ("T" if row["transa"] == "1" else ""))


def sweep(binary, out_path=None):
    tmp = tempfile.mkdtemp(prefix="blocksweep.")
    watchdog = build_watchdog(tmp)
    if watchdog is None:
        print("  note: no stall dump this sweep; gcc did not build "
              "ci/stall_watchdog.c")
    flips, unreachable, outside, timed_out = [], 0, 0, 0
    baselines, shape_seqs = [], []
    ok_overall = True

    # ONE SHAPE AT A TIME. Each sequence length gets its own baseline, its own
    # call numbering, and its own flips -- see --only-shape in
    # tests/bench/block_cycles.cpp. The alternative, running both shapes for
    # every flip, spent 405 seconds to compute a column of zeros.
    for shape in (0, 1):
        trace = os.path.join(tmp, f"census{shape}.csv")
        try:
            base, rc = run_block(
                binary, {}, os.path.join(tmp, f"base{shape}.json"),
                trace, shape=shape, watchdog=watchdog,
                dump=os.path.join(tmp, f"stall{shape}_base"))
        except RunTimeout as exc:
            print(f"  shape {shape}: the block bench {exc}; nothing can be "
                  f"priced")
            if exc.dump:
                print(f"  stall dump: {exc.dump}")
            return 1
        if rc == 77:
            print("  no device or no kernels; skipping")
            return 77
        if base is None:
            print("  the block bench failed before any flip was tried")
            return rc or 1
        baseline = totals_of(base)
        census = read_trace(trace)
        seq = base["shapes"][shape]["seq"]
        baselines.append(baseline[shape])
        shape_seqs.append(seq)

        print(f"  S={seq}: {len(census)} sgemm calls, baseline "
              f"{baseline[shape]}")
        print(f"  {'call':>4}  {'shape':<14} {'ran':>5}  {'instead':>7} "
              f"{'d(block)':>9}")

        for call in sorted(census):
            row = census[call]
            ran = row["kernel"]
            if row.get("probed") != "1":
                # Outside every measured stage. Named rather than dropped: a
                # sweep that silently skips calls reads as coverage it does not
                # have.
                print(f"  {call:>4}  {shape_of(row):<14} {ran:>5}  {'--':>7} "
                      f"{'--':>9}  no probe: in no measured stage")
                outside += 1
                continue
            for alt in KERNELS:
                if alt == ran:
                    continue
                ftrace = os.path.join(tmp, f"t{shape}_{call}_{alt}.csv")
                try:
                    doc, rc = run_block(
                        binary, {ENV_FOR[alt]: f"#{call}"},
                        os.path.join(tmp, f"f{shape}_{call}_{alt}.json"),
                        ftrace, shape=shape, watchdog=watchdog,
                        dump=os.path.join(
                            tmp, f"stall{shape}_{call}_{alt}"))
                except RunTimeout as exc:
                    timed_out += 1
                    print(f"  {call:>4}  {shape_of(row):<14} {ran:>5}  "
                          f"{alt:>7} {'--':>9}  failed: no answer in "
                          f"{RUN_TIMEOUT_S:.0f}s, not priced")
                    if exc.dump:
                        print(f"        stall dump: {exc.dump}")
                    continue
                if doc is None:
                    print(f"  {call:>4}  flip to {alt} failed (rc={rc})")
                    return rc or 1
                got = read_trace(ftrace).get(call, {})
                if got.get("kernel") != alt:
                    unreachable += 1
                    print(f"  {call:>4}  {shape_of(row):<14} {ran:>5}  "
                          f"{alt:>7} {'--':>9}  not reachable: "
                          f"{got.get('why', '?')}")
                    continue
                t = totals_of(doc)
                d = t[shape] - baseline[shape]
                flips.append(dict(call=call, seq=seq, shape=shape_of(row),
                                  frm=ran, to=alt, delta=d))
                print(f"  {call:>4}  {shape_of(row):<14} {ran:>5}  {alt:>7} "
                      f"{d:>+9d}")

    helped, hurt = score(flips)
    print()
    print(f"  {len(flips)} flips measured, one call at a time; "
          f"{unreachable} alternatives were not reachable; "
          f"{timed_out} timed out; {outside} calls sat outside every "
          f"measured stage.")
    print(f"  {len(hurt)} made the block slower (the rule was right there).")
    print(f"  {len(helped)} made it FASTER (the rule picked a slower kernel).")
    for h in helped:
        print(f"      S={h['seq']} call {h['call']} {h['shape']}: {h['frm']} -> "
              f"{h['to']} saves {-h['delta']} cycles")

    if out_path:
        with open(out_path, "w") as f:
            json.dump(dict(baselines=baselines, seqs=shape_seqs, flips=flips),
                      f, indent=1)
        print(f"  wrote {out_path}")

    ok_overall = not helped
    print()
    print(f"  {'ok  ' if ok_overall else 'FAIL'}  no call's kernel choice can "
          f"be improved by changing it in place")
    if timed_out:
        print(f"  FAIL  {timed_out} alternative"
              f"{'s' if timed_out != 1 else ''} did not finish within "
              f"{RUN_TIMEOUT_S:.0f}s and was not priced")
        ok_overall = False
    return 0 if ok_overall else 1


def self_test():
    """The scoring, without a device. Planted answers, checked both ways."""
    fails = 0

    def check(what, got, want):
        nonlocal fails
        ok = got == want
        print(f"  {'ok  ' if ok else 'FAIL'}  {what}")
        if not ok:
            print(f"          got {got!r}, wanted {want!r}")
            fails += 1

    helped, hurt = score([dict(call=1, delta=100)])
    check("a flip that costs is scored as the rule being right",
          (len(helped), len(hurt)), (0, 1))

    helped, hurt = score([dict(call=2, delta=-100)])
    check("a flip that helps is caught", len(helped), 1)
    check("and named with the saving", helped[0]["delta"], -100)

    helped, _ = score([dict(call=3, delta=-10), dict(call=4, delta=-500)])
    check("savings are ranked by size", [h["call"] for h in helped], [4, 3])

    _, hurt = score([dict(call=5, delta=7), dict(call=6, delta=70)])
    check("and so are the costs", [h["call"] for h in hurt], [6, 5])

    # A flip that moves nothing is not evidence either way, and must not be
    # counted as the rule being right -- that would let a kernel selection
    # that did nothing look like a confirmation.
    helped, hurt = score([dict(call=7, delta=0)])
    check("a flip that moves nothing is not counted",
          (len(helped), len(hurt)), (0, 0))
    return 1 if fails else 0


def main(argv):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--bin", help="path to the block_cycles bench")
    ap.add_argument("--json", help="write the measured flips here")
    ap.add_argument("--self-test", action="store_true",
                    help="check the scoring without a device")
    a = ap.parse_args(argv[1:])
    if a.self_test:
        return self_test()
    if not a.bin:
        print("error: --bin <block_cycles> is required", file=sys.stderr)
        return 2
    return sweep(a.bin, a.json)


if __name__ == "__main__":
    sys.exit(main(sys.argv))
