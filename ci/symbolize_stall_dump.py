#!/usr/bin/env python3
"""Resolve the program counters in a stall_watchdog dump.

ci/stall_watchdog.c records every thread's backtrace and prints the maps of the
process it read, so a dump can be read after the process is gone. This opens
those maps and the symbol tables `nm` prints for each library, and prints
symbol+offset for every frame.

    python3 ci/symbolize_stall_dump.py /tmp/stall-dump.<pid>.log

Use the libraries the dump came from. A rebuilt library gives wrong names, and
a dump taken without maps prints its frames as addresses.
"""
import bisect
import re
import subprocess
import sys

MAP_LINE = re.compile(
    r'^=== MAP ([0-9a-f]+)-([0-9a-f]+) (\S+) ([0-9a-f]+) (\S+) (\d+) +(.+)$')
PC_LINE = re.compile(r'^  ([0-9a-f]+)$')

_cache = {}


def load_symbols(path):
    addrs, table = _cache.get(path, ([], []))
    if addrs or table:
        return addrs, table
    try:
        out = subprocess.run(['nm', '-C', '-n', path], capture_output=True,
                             text=True, check=False).stdout
    except OSError:
        out = ''
    for line in out.splitlines():
        parts = line.split(None, 2)
        if len(parts) == 3 and re.fullmatch(r'[0-9a-f]+', parts[0]):
            table.append((int(parts[0], 16), parts[2]))
    table.sort()
    addrs = [a for a, _ in table]
    _cache[path] = (addrs, table)
    return addrs, table


def resolve(pc, maps):
    for start, end, base, path in maps:
        if start <= pc < end:
            offset = pc - base
            addrs, table = load_symbols(path)
            i = bisect.bisect_right(addrs, offset) - 1
            name = table[i][1] if i >= 0 else '?'
            return '%s+0x%x  (%s)' % (name, offset, path.rsplit('/', 1)[-1])
    return '0x%x  (no map)' % pc


def main():
    if len(sys.argv) != 2:
        print('usage: symbolize_stall_dump.py <dump.log>', file=sys.stderr)
        return 2
    try:
        lines = open(sys.argv[1], 'r', errors='replace').read().splitlines()
    except OSError as exc:
        print('cannot read: %s' % exc, file=sys.stderr)
        return 2

    maps = []
    for line in lines:
        m = MAP_LINE.match(line)
        if m:
            start, end = int(m.group(1), 16), int(m.group(2), 16)
            maps.append((start, end, start - int(m.group(4), 16), m.group(7)))

    for line in lines:
        if line.startswith('=== MAP '):
            continue
        m = PC_LINE.match(line)
        if m:
            print('  ' + resolve(int(m.group(1), 16), maps))
        else:
            print(line)
    return 0


if __name__ == '__main__':
    sys.exit(main())
