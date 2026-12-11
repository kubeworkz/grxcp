#!/usr/bin/env python3
"""Offline PTX census for Z0 of the ZLUDA investigation.

The census answers what a CUDA workload needs from the device, without a GPU
and without the CUDA toolkit:

  * PTX and cubin images per binary
  * atom/red, mma/wmma, shfl/vote, ld.const, tex and printf counts
  * PTX version, target SM, and the number of kernels

Input is one or more of:

  * a CUDA fatbin (magic 0xBA55ED50)
  * an ELF or PE executable, shared library, or object with .nv_fatbin/.nv_fatb
  * a raw PTX text file
  * a .zip or .whl containing any of the above
  * a directory, which is walked for the usual CUDA suffixes

A CUDA trace log can be added with --trace. It supplies the one number a static
scan cannot: how many modules a process loads. The log only has to contain the
driver call names; every line naming cuModuleLoad* or cuLibraryLoad* is counted.

A cuobjdump or nvdisasm text dump is read with --sass. It is counted per
function; --top N prints the largest functions, and --filter REGEX keeps only
functions whose name matches (--invert keeps the rest). SASS keeps no wmma/mma
distinction, so every tensor-core opcode is counted as mma; the IMMA, HMMA,
OMMA and QMMA kinds are reported separately.

zstd-compressed images use the standard library on Python 3.14 or newer. On an
older Python the tool uses the zstandard package, pyzstd, or the zstd command.
If none is present it reports the image as uncensused and prints the install
step: python -m pip install zstandard. --self-test forces that older-Python
path on every version, so it needs one of the three backends.

Examples:

  python tools/ptx_census.py build/app.exe
  python tools/ptx_census.py --json build/app.exe lib/libmycuda.so
  python tools/ptx_census.py --trace zluda.log build/app.exe
  python tools/ptx_census.py --sass --top 10 sass-sm86.txt
  python tools/ptx_census.py --sass --filter 'mul_mat_q|flash' --top 10 sass-sm86.txt
  python tools/ptx_census.py --self-test
"""

from __future__ import annotations

import argparse
import io
import json
import re
import shutil
import struct
import subprocess
import sys
import tempfile
import zipfile
import zlib
from collections import Counter

try:
    from compression import zstd as _stdlib_zstd
except ImportError:
    _stdlib_zstd = None
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, Optional

FATBIN_MAGIC = 0xBA55ED50
FATBIN_WRAPPER_MAGIC = 0x466243B1
FATBIN_FILE_KIND_PTX = 0x01
FATBIN_FILE_KIND_ELF = 0x02

FATBIN_HEADER = struct.Struct("<IHHQ")
FATBIN_FILE_HEADER = struct.Struct("<HHIIIIIIIIIQQQ")
assert FATBIN_HEADER.size == 16
assert FATBIN_FILE_HEADER.size == 64

FLAG_IS_64_BIT = 0x0000000000000001
FLAG_CUDA = 0x0000000000000004
FLAG_LINUX = 0x0000000000000010
FLAG_WINDOWS = 0x0000000000000040
FLAG_ZSTD = 0x0000000000008000
FLAG_COMPRESSION = {
    0x0000000000001000: "deflate",
    0x0000000000002000: "lz4",
    FLAG_ZSTD: "zstd",
}

# zstd.compress(ZSTD_PTX, level=3) on Python 3.14; fixed here so the self-test
# does not need a compressor at run time.
ZSTD_PTX = b""".version 8.0
.target sm_75
.address_size 64
.visible .entry zstd_fixture(.param .u64 out) {
  .reg .b32 %r<2>;
  .reg .b64 %rd<2>;
  atom.global.add.u32 %r1, [%rd1], %r1;
  shfl.sync.idx.b32 %r1, %r1, 0, 31, 0xffffffff;
  ret;
}
"""
ZSTD_PTX_FRAME = bytes.fromhex(
    "28b52ffd20e5750500320b25216049d50160a015fd4d3cf2def68968989f0cc3"
    "08284d3908b0a5cdea4482270639ab612d2fd5a90e3304617634afd03d4152ec"
    "214761edb5300404d5383043a823b643ad99a0e7d1f41aaae144590c0e056af8"
    "8068ee27f5f66270c0a326270a75474ddbc20152a9573987c1b70b2bf4497927"
    "d4b87589af44712edc32bba988ed4b608089d62f1f6defeb3881a5c9ad66e201"
    "08005405804b74aa81497d80b97aaac4ba99cbb56d9a01"
)
ZSTD_HINT = (
    "zstd support is not available; use Python 3.14+, install zstandard "
    "(python -m pip install zstandard), or put zstd on PATH"
)

TRACE_LOG = """\
cuInit(0) = 0
cuModuleLoadData(&module, 0x7f0000000000) = 0
cuModuleLoadDataEx(&module2, 0x7f0000001000, 0, 0, 0) = 0
cuModuleGetFunction(&kernel, module, "kernel") = 0
cuLibraryLoadData(&library, 0x7f0000002000, 0, 0, 0, 0) = 0
cuLibraryLoadFromFile(&library2, "lib.so", 0, 0, 0, 0) = 0
cuLaunchKernel(kernel, 1, 1, 1, 32, 1, 1, 0, 0, 0, 0) = 0
cuLaunchKernelEx(&config, kernel, 0, 0, 0) = 0
cudaLaunchKernel(kernel, 1, 1, 1, 32, 1, 1, 0, 0, 0) = 0
"""

SCAN_SUFFIXES = {
    ".fatbin",
    ".cubin",
    ".bin",
    ".ptx",
    ".exe",
    ".dll",
    ".so",
    ".o",
    ".a",
    ".whl",
    ".zip",
}

MAX_FILE_BYTES = 1 << 30
MAX_ZIP_MEMBER_BYTES = 1 << 28

COMMENT_RE = re.compile(r"/\*.*?\*/", re.S)
TARGET_RE = re.compile(r"\bsm_(\d+)\b")
MODULE_CALL_RE = re.compile(r"\b(cuModuleLoad\w*|cuLibraryLoad\w*)\b")
LAUNCH_CALL_RE = re.compile(r"\b(cuLaunchKernel\w*|cudaLaunchKernel\w*)\b")

SASS_FUNCTION_RE = re.compile(r"^\s*Function\s*:\s*(\S+)\s*$")
SASS_LABEL_RE = re.compile(r"^\.text\.([^,\s:]+):\s*$")
SASS_INSN_RE = re.compile(
    r"^\s*/\*\s*[0-9a-fA-F]+\s*\*/\s+(?:@!?U?P\w+\s+)?([A-Z][A-Z0-9._]*)"
)
SASS_ARCH_RE = re.compile(r"^\s*(?:arch\s*=\s*|\.target\s+)sm_(\d+)")


@dataclass
class PtxStats:
    instructions: int = 0
    atom: int = 0
    red: int = 0
    mma: int = 0
    imma: int = 0
    hmma: int = 0
    omma: int = 0
    qmma: int = 0
    wmma: int = 0
    shfl: int = 0
    vote: int = 0
    ld_const: int = 0
    st_const: int = 0
    tex: int = 0
    printf: int = 0
    entries: int = 0
    version: str = ""
    target: str = ""
    address_size: str = ""

    def add(self, other: "PtxStats") -> None:
        for name in (
            "instructions",
            "atom",
            "red",
            "mma",
            "imma",
            "hmma",
            "omma",
            "qmma",
            "wmma",
            "shfl",
            "vote",
            "ld_const",
            "st_const",
            "tex",
            "printf",
            "entries",
        ):
            setattr(self, name, getattr(self, name) + getattr(other, name))
        self.version = self.version or other.version
        self.target = self.target or other.target
        self.address_size = self.address_size or other.address_size

    def as_dict(self) -> dict:
        return {
            "instructions": self.instructions,
            "atom": self.atom,
            "red": self.red,
            "mma": self.mma,
            "imma": self.imma,
            "hmma": self.hmma,
            "omma": self.omma,
            "qmma": self.qmma,
            "wmma": self.wmma,
            "shfl": self.shfl,
            "vote": self.vote,
            "ld_const": self.ld_const,
            "st_const": self.st_const,
            "tex": self.tex,
            "printf": self.printf,
            "entries": self.entries,
            "version": self.version,
            "target": self.target,
            "address_size": self.address_size,
        }


@dataclass
class Image:
    source: str
    kind: str
    sm_version: int
    bit_width: int
    stored_size: int
    payload_size: int
    compression: str
    stats: Optional[PtxStats] = None
    error: str = ""


@dataclass
class Container:
    source: str
    format: str
    wrappers: int = 0
    images: list[Image] = field(default_factory=list)
    functions: list[tuple[str, PtxStats]] = field(default_factory=list)
    function_total: int = 0


def count_ptx(text: str) -> PtxStats:
    stats = PtxStats()
    text = COMMENT_RE.sub("", text)
    for raw in text.splitlines():
        line = raw.split("//", 1)[0].replace("\x00", "").strip()
        if not line or line in ("{", "}"):
            continue
        if line.endswith(":"):
            continue
        if line.startswith("."):
            if ".entry" in line:
                stats.entries += 1
            elif line.startswith(".version"):
                parts = line.split()
                if len(parts) > 1:
                    stats.version = parts[1]
            elif line.startswith(".target"):
                stats.target = line[len(".target") :].strip()
            elif line.startswith(".address_size"):
                parts = line.split()
                if len(parts) > 1:
                    stats.address_size = parts[1]
            continue
        if line.startswith("@"):
            parts = line.split(None, 1)
            if len(parts) < 2:
                continue
            line = parts[1].strip()
        opcode = line.split(None, 1)[0].rstrip(";")
        if not opcode or opcode.startswith(".") or opcode.endswith(":"):
            continue
        stats.instructions += 1
        head = opcode.split(".", 1)[0]
        if head == "atom":
            stats.atom += 1
        elif head == "red":
            stats.red += 1
        elif head == "mma":
            stats.mma += 1
        elif head == "wmma":
            if opcode.startswith("wmma.mma"):
                stats.wmma += 1
        elif head == "shfl":
            stats.shfl += 1
        elif head == "vote":
            stats.vote += 1
        elif opcode.startswith("ld.const"):
            stats.ld_const += 1
        elif opcode.startswith("st.const"):
            stats.st_const += 1
        elif head == "tex":
            stats.tex += 1
        elif head in ("printf", "vprintf"):
            stats.printf += 1
    return stats


def count_sass(
    lines: Iterable[str],
) -> tuple[PtxStats, list[tuple[str, PtxStats]], int]:
    functions: list[tuple[str, PtxStats]] = []
    current: Optional[PtxStats] = None
    sm_version = 0
    for raw in lines:
        arch = SASS_ARCH_RE.match(raw)
        if arch and not sm_version:
            sm_version = int(arch.group(1))
        match = SASS_FUNCTION_RE.match(raw) or SASS_LABEL_RE.match(raw)
        if match:
            current = PtxStats()
            functions.append((match.group(1), current))
            continue
        match = SASS_INSN_RE.match(raw)
        if not match or current is None:
            continue
        opcode = match.group(1)
        current.instructions += 1
        head = opcode.split(".", 1)[0]
        if head.startswith("ATOM"):
            current.atom += 1
        elif head.startswith("RED"):
            current.red += 1
        elif head.endswith("MMA"):
            current.mma += 1
            if head == "IMMA":
                current.imma += 1
            elif head == "HMMA":
                current.hmma += 1
            elif head == "OMMA":
                current.omma += 1
            elif head == "QMMA":
                current.qmma += 1
        elif head == "SHFL":
            current.shfl += 1
        elif head.startswith("VOTE"):
            current.vote += 1
        elif head.startswith("TEX") or head.startswith("TLD"):
            current.tex += 1
    totals = PtxStats()
    for _name, stats in functions:
        totals.add(stats)
    totals.entries = len(functions)
    if sm_version:
        totals.target = f"sm_{sm_version}"
    return totals, functions, sm_version


def _compression(flags: int) -> str:
    for bit, name in FLAG_COMPRESSION.items():
        if flags & bit:
            return name
    return ""


def _zstd_decompress(payload: bytes, use_stdlib: bool = True) -> bytes:
    if use_stdlib and _stdlib_zstd is not None:
        return _stdlib_zstd.decompress(payload)
    try:
        import zstandard
    except ImportError:
        zstandard = None
    if zstandard is not None:
        try:
            return zstandard.ZstdDecompressor().decompress(payload)
        except zstandard.ZstdError:
            with zstandard.ZstdDecompressor().stream_reader(io.BytesIO(payload)) as reader:
                return reader.read()
    try:
        import pyzstd
    except ImportError:
        pyzstd = None
    if pyzstd is not None:
        return pyzstd.decompress(payload)
    zstd_cli = shutil.which("zstd")
    if zstd_cli:
        result = subprocess.run(
            [zstd_cli, "-d", "-c", "-q"],
            input=payload,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            check=False,
        )
        if result.returncode == 0:
            return result.stdout
        message = result.stderr.decode("utf-8", "replace").strip()
        raise ValueError(message or "zstd failed")
    raise ValueError(ZSTD_HINT)


def _decompress(payload: bytes, compression: str, use_stdlib: bool = True) -> bytes:
    if compression == "deflate":
        return zlib.decompress(payload)
    if compression == "zstd":
        return _zstd_decompress(payload, use_stdlib=use_stdlib)
    raise ValueError(f"unsupported compression: {compression}")


def _align8(value: int) -> int:
    return (value + 7) & ~7


def parse_fatbin(data: bytes, source: str) -> Optional[Container]:
    container = Container(source, "fatbin")
    offset = 0
    while offset + FATBIN_HEADER.size <= len(data):
        magic, version, header_size, files_size = FATBIN_HEADER.unpack_from(data, offset)
        if magic == FATBIN_WRAPPER_MAGIC:
            offset += 24
            continue
        if magic != FATBIN_MAGIC:
            break
        if header_size < FATBIN_HEADER.size:
            break
        body = offset + header_size
        end = body + files_size
        if end > len(data):
            break
        container.wrappers += 1
        _parse_fatbin_body(data, body, end, source, container)
        offset = end
    if not container.images:
        return None
    return container


def _parse_fatbin_body(
    data: bytes, start: int, end: int, source: str, container: Container
) -> None:
    offset = start
    while offset + FATBIN_FILE_HEADER.size <= end:
        kind, version, header_size, payload_size = struct.unpack_from("<HHII", data, offset)
        if kind not in (FATBIN_FILE_KIND_PTX, FATBIN_FILE_KIND_ELF):
            break
        if header_size < FATBIN_FILE_HEADER.size:
            break
        (
            _kind,
            _version,
            _header_size,
            _payload_size,
            _unknown0,
            compressed_size,
            _unknown1,
            _unknown2,
            sm_version,
            bit_width,
            _unknown3,
            flags,
            _unknown5,
            uncompressed_size,
        ) = FATBIN_FILE_HEADER.unpack_from(data, offset)
        compression = _compression(flags)
        stored_size = compressed_size if compression and compressed_size else payload_size
        payload_start = offset + header_size
        payload_end = payload_start + stored_size
        if payload_end > end:
            break
        payload = data[payload_start:payload_end]
        error = ""
        if compression:
            try:
                payload = _decompress(payload, compression)
            except Exception as exc:
                payload = b""
                error = str(exc) or exc.__class__.__name__
        if kind == FATBIN_FILE_KIND_PTX:
            if payload and _looks_like_ptx(payload):
                text = payload.rstrip(b"\0").decode("utf-8", "replace")
                stats = count_ptx(text)
            else:
                stats = None
            image_kind = "ptx"
        else:
            stats = None
            image_kind = "cubin"
        effective_bits = 64 if flags & FLAG_IS_64_BIT else (bit_width or 32)
        container.images.append(
            Image(
                source=source,
                kind=image_kind,
                sm_version=sm_version,
                bit_width=effective_bits,
                stored_size=payload_size,
                payload_size=uncompressed_size or len(payload),
                compression=compression,
                stats=stats,
                error=error,
            )
        )
        offset = _align8(payload_start + payload_size)


def _elf_sections(data: bytes) -> list[tuple[str, bytes]]:
    if data[:4] != b"\x7fELF" or len(data) < 0x40:
        return []
    elf_class = data[4]
    endian = "<" if data[5] == 1 else ">"
    if elf_class == 2:
        shoff = struct.unpack_from(endian + "Q", data, 0x28)[0]
        shentsize = struct.unpack_from(endian + "H", data, 0x3A)[0]
        shnum = struct.unpack_from(endian + "H", data, 0x3C)[0]
        shstrndx = struct.unpack_from(endian + "H", data, 0x3E)[0]
        sh_fmt = endian + "IIQQQQIIQQ"
        if shentsize == 0:
            shentsize = 64
    else:
        shoff = struct.unpack_from(endian + "I", data, 0x20)[0]
        shentsize = struct.unpack_from(endian + "H", data, 0x2E)[0]
        shnum = struct.unpack_from(endian + "H", data, 0x30)[0]
        shstrndx = struct.unpack_from(endian + "H", data, 0x32)[0]
        sh_fmt = endian + "IIIIIIIIII"
        if shentsize == 0:
            shentsize = 40
    if shoff == 0 or shnum == 0 or shoff + shnum * shentsize > len(data):
        return []
    headers = []
    for index in range(shnum):
        offset = shoff + index * shentsize
        if offset + shentsize > len(data):
            break
        values = struct.unpack_from(sh_fmt, data, offset)
        name, _type, _flags, _addr, sec_offset, sec_size = values[:6]
        headers.append((name, sec_offset, sec_size))
    if shstrndx >= len(headers):
        return []
    str_offset = headers[shstrndx][1]
    sections = []
    for name, sec_offset, sec_size in headers:
        if sec_offset + sec_size > len(data):
            continue
        end = data.find(b"\0", str_offset + name)
        if end < 0:
            continue
        section_name = data[str_offset + name : end].decode("ascii", "replace")
        sections.append((section_name, data[sec_offset : sec_offset + sec_size]))
    return sections


def _pe_sections(data: bytes) -> list[tuple[str, bytes]]:
    if data[:2] != b"MZ" or len(data) < 0x40:
        return []
    pe_offset = struct.unpack_from("<I", data, 0x3C)[0]
    if pe_offset + 24 > len(data) or data[pe_offset : pe_offset + 4] != b"PE\0\0":
        return []
    coff = pe_offset + 4
    num_sections = struct.unpack_from("<H", data, coff + 2)[0]
    optional_size = struct.unpack_from("<H", data, coff + 16)[0]
    section_table = coff + 20 + optional_size
    sections = []
    for index in range(num_sections):
        offset = section_table + index * 40
        if offset + 40 > len(data):
            break
        name = data[offset : offset + 8].split(b"\0", 1)[0].decode("ascii", "replace")
        raw_size, raw_offset = struct.unpack_from("<II", data, offset + 16)
        if raw_size and raw_offset + raw_size <= len(data):
            sections.append((name, data[raw_offset : raw_offset + raw_size]))
    return sections


def _looks_like_ptx(data: bytes) -> bool:
    head = data[:4096].decode("utf-8", "ignore").lstrip()
    if head.startswith(".version") or head.startswith(".target"):
        return True
    return ".entry" in head and ".reg" in head


def _ptx_container(data: bytes, source: str) -> Optional[Container]:
    data = data.rstrip(b"\0")
    try:
        text = data.decode("utf-8")
    except UnicodeDecodeError:
        return None
    stats = count_ptx(text)
    if not stats.instructions:
        return None
    image = Image(
        source=source,
        kind="ptx",
        sm_version=int(TARGET_RE.search(stats.target).group(1))
        if TARGET_RE.search(stats.target)
        else 0,
        bit_width=64 if stats.address_size == "64" else 32,
        stored_size=len(data),
        payload_size=len(data),
        compression="",
        stats=stats,
    )
    return Container(source, "ptx", wrappers=1, images=[image])


def census_blob(data: bytes, source: str) -> list[Container]:
    containers: list[Container] = []
    if data[:4] == b"\x7fELF":
        for name, section in _elf_sections(data):
            if name.lower() in (".nv_fatbin", ".nv_fatb") and section:
                container = parse_fatbin(section, f"{source}:{name}")
                if container:
                    containers.append(container)
        if not containers:
            containers.extend(_scan_for_fatbins(data, source))
        return containers
    if data[:2] == b"MZ":
        for name, section in _pe_sections(data):
            if name.lower() in (".nv_fatb", ".nv_fatbin") and section:
                container = parse_fatbin(section, f"{source}:{name}")
                if container:
                    containers.append(container)
        if not containers:
            containers.extend(_scan_for_fatbins(data, source))
        return containers
    container = parse_fatbin(data, source)
    if container:
        return [container]
    if _looks_like_ptx(data):
        ptx_container = _ptx_container(data, source)
        if ptx_container:
            return [ptx_container]
    return _scan_for_fatbins(data, source)


def _scan_for_fatbins(data: bytes, source: str) -> list[Container]:
    magic = struct.pack("<I", FATBIN_MAGIC)
    containers = []
    offset = 0
    for _ in range(16):
        found = data.find(magic, offset)
        if found < 0:
            break
        container = parse_fatbin(data[found:], source)
        if container:
            containers.append(container)
        offset = found + 4
    return containers


def _sass_container(
    lines: Iterable[str],
    source: str,
    size: int,
    pattern: Optional[re.Pattern] = None,
    invert: bool = False,
) -> Optional[Container]:
    totals, functions, sm_version = count_sass(lines)
    function_total = len(functions)
    if not function_total:
        return None
    if pattern is not None:
        functions = [
            (name, stats)
            for name, stats in functions
            if bool(pattern.search(name)) != invert
        ]
        totals = PtxStats()
        for _name, stats in functions:
            totals.add(stats)
        totals.entries = len(functions)
        if sm_version:
            totals.target = f"sm_{sm_version}"
    image = Image(
        source=source,
        kind="cubin",
        sm_version=sm_version,
        bit_width=64,
        stored_size=size,
        payload_size=size,
        compression="",
        stats=totals,
    )
    return Container(
        source,
        "sass",
        images=[image],
        functions=functions,
        function_total=function_total,
    )


def census_sass_file(
    path: Path,
    pattern: Optional[re.Pattern] = None,
    invert: bool = False,
) -> list[Container]:
    try:
        with path.open("r", errors="replace") as handle:
            container = _sass_container(
                handle, str(path), path.stat().st_size, pattern, invert
            )
    except OSError as error:
        print(f"skip {path}: {error}", file=sys.stderr)
        return []
    return [container] if container else []


def iter_sass_paths(arguments: Iterable[str]) -> Iterable[Path]:
    for argument in arguments:
        path = Path(argument)
        if path.is_file():
            yield path
        elif path.is_dir():
            for candidate in path.rglob("*"):
                if candidate.is_file() and candidate.suffix.lower() in (
                    ".sass",
                    ".cuobjdump",
                    ".txt",
                ):
                    yield candidate
        else:
            print(f"skip {path}: not a file or directory", file=sys.stderr)


def census_file(path: Path) -> list[Container]:
    if path.stat().st_size > MAX_FILE_BYTES:
        print(f"skip {path}: larger than {MAX_FILE_BYTES} bytes", file=sys.stderr)
        return []
    data = path.read_bytes()
    if zipfile.is_zipfile(io.BytesIO(data)):
        containers = []
        with zipfile.ZipFile(io.BytesIO(data)) as archive:
            for member in archive.infolist():
                if member.is_dir() or member.file_size > MAX_ZIP_MEMBER_BYTES:
                    continue
                try:
                    member_data = archive.read(member)
                except (OSError, RuntimeError, zipfile.BadZipFile):
                    continue
                containers.extend(census_blob(member_data, f"{path}!{member.filename}"))
        return containers
    return census_blob(data, str(path))


def iter_paths(arguments: Iterable[str]) -> Iterable[Path]:
    seen = set()
    for argument in arguments:
        path = Path(argument)
        if path.is_file():
            key = str(path.resolve())
            if key not in seen:
                seen.add(key)
                yield path
        elif path.is_dir():
            for candidate in path.rglob("*"):
                if candidate.is_file() and candidate.suffix.lower() in SCAN_SUFFIXES:
                    key = str(candidate.resolve())
                    if key not in seen:
                        seen.add(key)
                        yield candidate
        else:
            print(f"skip {path}: not a file or directory", file=sys.stderr)


def container_counts(container: Container) -> Counter:
    counts = Counter()
    counts["wrappers"] = container.wrappers
    for image in container.images:
        counts["images"] += 1
        counts[image.kind] += 1
        if image.stats:
            for name, value in image.stats.as_dict().items():
                if isinstance(value, int):
                    counts[name] += value
    return counts


def totals_from(containers: Iterable[Container]) -> Counter:
    totals = Counter()
    for container in containers:
        totals.update(container_counts(container))
    return totals


def trace_counts(path: Path) -> dict:
    module_calls = 0
    launch_calls = 0
    try:
        text = path.read_text(errors="replace")
    except OSError as error:
        return {"path": str(path), "error": str(error)}
    for line in text.splitlines():
        if MODULE_CALL_RE.search(line):
            module_calls += 1
        if LAUNCH_CALL_RE.search(line):
            launch_calls += 1
    return {
        "path": str(path),
        "module_loads": module_calls,
        "launch_calls": launch_calls,
        "modules_per_process": module_calls,
    }


def _print_table(
    containers: list[Container],
    totals: Counter,
    trace: Optional[dict],
    top: int = 0,
    filter_text: str = "",
) -> None:
    header = (
        f"{'source':<44} {'fmt':<7} {'wrap':>4} {'img':>4} {'ptx':>4} {'cub':>4} "
        f"{'kern':>4} {'instr':>6} {'atom':>5} {'red':>4} {'mma':>4} {'wmma':>4} "
        f"{'shfl':>4} {'vote':>4} {'ldc':>4} {'tex':>4}"
    )
    print(header)
    print("-" * len(header))
    for container in containers:
        counts = container_counts(container)
        source = container.source
        if len(source) > 44:
            source = "..." + source[-41:]
        print(
            f"{source:<44} {container.format:<7} {counts['wrappers']:>4} "
            f"{counts['images']:>4} {counts['ptx']:>4} {counts['cubin']:>4} "
            f"{counts['entries']:>4} {counts['instructions']:>6} "
            f"{counts['atom']:>5} {counts['red']:>4} {counts['mma']:>4} "
            f"{counts['wmma']:>4} {counts['shfl']:>4} {counts['vote']:>4} "
            f"{counts['ld_const']:>4} {counts['tex']:>4}"
        )
    print("-" * len(header))
    print(
        f"{'TOTAL':<44} {'':<7} {totals['wrappers']:>4} {totals['images']:>4} "
        f"{totals['ptx']:>4} {totals['cubin']:>4} {totals['entries']:>4} "
        f"{totals['instructions']:>6} {totals['atom']:>5} {totals['red']:>4} "
        f"{totals['mma']:>4} {totals['wmma']:>4} {totals['shfl']:>4} "
        f"{totals['vote']:>4} {totals['ld_const']:>4} {totals['tex']:>4}"
    )
    uncensused = sum(
        1
        for container in containers
        for image in container.images
        if image.kind == "ptx" and image.stats is None
    )
    undisassembled = sum(
        1
        for container in containers
        for image in container.images
        if image.kind == "cubin" and image.stats is None
    )
    if undisassembled:
        print(
            f"note: {undisassembled} cubin image(s) were not disassembled; "
            "PTX counts do not cover them"
        )
    if any(container.format == "sass" for container in containers):
        print(
            "note: SASS tensor-core opcodes are counted as mma; "
            "wmma is not distinguishable in SASS"
        )
        kinds = ("imma", "hmma", "omma", "qmma")
        parts = [f"{name.upper()} {totals[name]}" for name in kinds]
        other = totals["mma"] - sum(totals[name] for name in kinds)
        if other:
            parts.append(f"other {other}")
        print("mma kinds: " + ", ".join(parts))
    if filter_text:
        kept = sum(
            len(container.functions)
            for container in containers
            if container.format == "sass"
        )
        total = sum(
            container.function_total
            for container in containers
            if container.format == "sass"
        )
        print(f"filter '{filter_text}': {kept} of {total} SASS functions kept")
    if top:
        rows = [
            (stats.instructions, stats, name)
            for container in containers
            for name, stats in container.functions
        ]
        rows.sort(key=lambda row: -row[0])
        print()
        print(f"top {min(top, len(rows))} SASS functions by instruction count")
        for instructions, stats, name in rows[:top]:
            print(
                f"  {instructions:>8} {stats.mma:>6}mma {stats.shfl:>5}shfl "
                f"{stats.atom:>4}atom {stats.red:>3}red {stats.vote:>4}vote {name}"
            )
    errors = sorted(
        {
            image.error
            for container in containers
            for image in container.images
            if image.error
        }
    )
    if uncensused:
        print(f"note: {uncensused} PTX image(s) could not be decompressed or parsed")
        for error in errors:
            print(f"  {error}")
    if trace:
        print()
        if "error" in trace:
            print(f"trace {trace['path']}: {trace['error']}")
        else:
            print(
                f"trace {trace['path']}: module_loads={trace['module_loads']} "
                f"launch_calls={trace['launch_calls']}"
            )


def _json_report(
    containers: list[Container],
    totals: Counter,
    trace: Optional[dict],
    filter_text: str = "",
) -> dict:
    inputs = []
    for container in containers:
        counts = container_counts(container)
        entry = {
            "source": container.source,
            "format": container.format,
            "fatbin_wrappers": container.wrappers,
            "images": [
                {
                    "kind": image.kind,
                    "sm_version": image.sm_version,
                    "bit_width": image.bit_width,
                    "stored_size": image.stored_size,
                    "payload_size": image.payload_size,
                    "compression": image.compression,
                    "error": image.error,
                    "counts": image.stats.as_dict() if image.stats else None,
                }
                for image in container.images
            ],
            "counts": dict(counts),
        }
        if container.format == "sass":
            entry["functions_total"] = container.function_total
        if container.functions:
            entry["functions"] = [
                {"name": name, "counts": stats.as_dict()}
                for name, stats in container.functions
            ]
        inputs.append(entry)
    report = {
        "inputs": inputs,
        "totals": dict(totals),
    }
    if filter_text:
        report["filter"] = filter_text
    if trace:
        report["trace"] = trace
    return report


def _make_fatbin(
    images: list[tuple[int, bytes, int, int]],
    compression_flag: int = 0,
    uncompressed_size: int = 0,
) -> bytes:
    body = bytearray()
    for kind, payload, sm_version, bit_width in images:
        flags = FLAG_CUDA | FLAG_LINUX | compression_flag
        if bit_width == 64:
            flags |= FLAG_IS_64_BIT
        stored_size = _align8(len(payload))
        header = FATBIN_FILE_HEADER.pack(
            kind,
            0x101,
            64,
            stored_size,
            0,
            len(payload) if compression_flag else 0,
            0,
            0,
            sm_version,
            bit_width,
            0,
            flags,
            0,
            uncompressed_size or len(payload),
        )
        body.extend(header)
        body.extend(payload)
        body.extend(b"\0" * (stored_size - len(payload)))
    return FATBIN_HEADER.pack(FATBIN_MAGIC, 1, 16, len(body)) + bytes(body)


def _make_elf(fatbin: bytes) -> bytes:
    section_names = b"\0.nv_fatbin\0.shstrtab\0"
    fat_offset = 64
    shstr_offset = fat_offset + len(fatbin)
    shstr_offset = _align8(shstr_offset)
    shoff = _align8(shstr_offset + len(section_names))
    header = struct.pack(
        "<16sHHIQQQIHHHHHH",
        b"\x7fELF" + bytes([2, 1, 1, 0]) + b"\0" * 8,
        1,
        0x3E,
        1,
        0,
        0,
        shoff,
        0,
        64,
        0,
        0,
        64,
        3,
        2,
    )
    data = bytearray(header)
    data.extend(fatbin)
    data.extend(b"\0" * (shstr_offset - len(data)))
    data.extend(section_names)
    data.extend(b"\0" * (shoff - len(data)))
    data.extend(struct.pack("<IIQQQQIIQQ", 0, 0, 0, 0, 0, 0, 0, 0, 0, 0))
    data.extend(
        struct.pack(
            "<IIQQQQIIQQ", 1, 1, 0, 0, fat_offset, len(fatbin), 0, 0, 8, 0
        )
    )
    data.extend(
        struct.pack(
            "<IIQQQQIIQQ",
            11,
            3,
            0,
            0,
            shstr_offset,
            len(section_names),
            0,
            0,
            1,
            0,
        )
    )
    return bytes(data)


def self_test() -> None:
    ptx = r"""
.version 8.0
.target sm_75
.address_size 64
.visible .entry test(.param .u64 p) {
  .reg .b32 %r<4>;
  atom.global.add.u32 %r1, [%rd1], %r2;
  red.global.add.f32 [%rd1], %f1;
  mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%f1, %f2}, {%r1}, {%r2}, {%f3};
  wmma.mma.sync.aligned.m16n16k16.row.col.f32.f16.f16.f32 {%f1}, {%r1}, {%r2}, {%f3};
  shfl.sync.idx.b32 %r1, %r2, %r3, %r4, %r5;
  vote.sync.ballot.b32 %r1, %p1, %r2;
  ld.const.u32 %r1, [%rd1];
  tex.1d.v4.f32.f32 {%f1, %f2, %f3, %f4}, [%rd1, {%f5}];
  ret;
}
"""
    stats = count_ptx(ptx)
    assert stats.atom == 1, stats
    assert stats.red == 1, stats
    assert stats.mma == 1, stats
    assert stats.wmma == 1, stats
    assert stats.shfl == 1, stats
    assert stats.vote == 1, stats
    assert stats.ld_const == 1, stats
    assert stats.tex == 1, stats
    assert stats.entries == 1, stats
    assert stats.version == "8.0", stats
    assert stats.target.startswith("sm_75"), stats
    fatbin = _make_fatbin([(FATBIN_FILE_KIND_PTX, ptx.encode(), 75, 64)])
    containers = census_blob(fatbin, "<fatbin>")
    assert len(containers) == 1, containers
    assert containers[0].wrappers == 1, containers[0]
    assert len(containers[0].images) == 1, containers[0]
    assert containers[0].images[0].stats.atom == 1, containers[0]
    elf = _make_elf(fatbin)
    containers = census_blob(elf, "<elf>")
    assert len(containers) == 1, containers
    assert containers[0].source.endswith(":.nv_fatbin"), containers[0]
    assert containers[0].images[0].stats.mma == 1, containers[0]
    sass = """
.target sm_86
Function : hot
        /*0000*/ IMAD.MOV.U32 R1, RZ, RZ, c[0x0][0x28] ;
        /*0010*/ ATOMG.E.ADD.U32 RZ, [R2], R3 ;
        /*0020*/ RED.E.ADD.F32 [R2], R4 ;
        /*0030*/ HMMA.16816.F32 R5, R6, R7, R8 ;
        /*0040*/ IMMA.16816.S8 R9, R10, R11, R12 ;
        /*0050*/ SHFL.IDX PT, R1, R2, 0x1f, R3 ;
        /*0060*/ VOTEU.ANY PT, P0, R4 ;
        /*0070*/ EXIT ;
"""
    stats, functions, sm_version = count_sass(sass.splitlines())
    assert len(functions) == 1, functions
    assert stats.instructions == 8, stats
    assert stats.atom == 1, stats
    assert stats.red == 1, stats
    assert stats.mma == 2, stats
    assert stats.imma == 1, stats
    assert stats.hmma == 1, stats
    assert stats.omma == 0, stats
    assert stats.qmma == 0, stats
    assert stats.shfl == 1, stats
    assert stats.vote == 1, stats
    assert stats.entries == 1, stats
    assert sm_version == 86, sm_version
    container = _sass_container(sass.splitlines(), "<sass>", len(sass))
    assert container.format == "sass", container
    assert container.images[0].sm_version == 86, container
    assert container.images[0].stats.mma == 2, container
    filtered = _sass_container(
        sass.splitlines(), "<sass>", len(sass), re.compile("hot")
    )
    assert filtered.functions and filtered.function_total == 1, filtered
    inverted = _sass_container(
        sass.splitlines(), "<sass>", len(sass), re.compile("hot"), invert=True
    )
    assert inverted is not None and not inverted.functions, inverted
    assert inverted.function_total == 1, inverted
    label_sass = sass.replace("Function : hot", ".text.hot:")
    label_stats, _functions, _arch = count_sass(label_sass.splitlines())
    assert label_stats.shfl == 1, label_stats
    if _stdlib_zstd is not None:
        assert _zstd_decompress(ZSTD_PTX_FRAME) == ZSTD_PTX
    # Force the pre-3.14 backend chain even when the stdlib zstd module exists,
    # so every run covers the path older Pythons take.
    try:
        assert _zstd_decompress(ZSTD_PTX_FRAME, use_stdlib=False) == ZSTD_PTX
    except Exception as error:
        raise SystemExit(f"self-test: FAIL zstd fatbin: {error}") from None
    fatbin = _make_fatbin(
        [(FATBIN_FILE_KIND_PTX, ZSTD_PTX_FRAME, 75, 64)],
        compression_flag=FLAG_ZSTD,
        uncompressed_size=len(ZSTD_PTX),
    )
    containers = census_blob(fatbin, "<zstd-fatbin>")
    assert len(containers) == 1, containers
    assert len(containers[0].images) == 1, containers[0]
    image = containers[0].images[0]
    if image.error:
        raise SystemExit(f"self-test: FAIL zstd fatbin: {image.error}")
    assert image.compression == "zstd", image
    assert image.stats is not None, image
    assert image.stats.atom == 1, image
    assert image.stats.shfl == 1, image
    print("self-test: zstd fatbin ok (atom 1, shfl 1, pre-3.14 path)")
    with tempfile.TemporaryDirectory() as tmp:
        trace_path = Path(tmp) / "trace.log"
        trace_path.write_text(TRACE_LOG, encoding="utf-8")
        trace = trace_counts(trace_path)
        assert trace["module_loads"] == 4, trace
        assert trace["launch_calls"] == 3, trace
        assert trace["modules_per_process"] == 4, trace
        missing = trace_counts(Path(tmp) / "missing.log")
        assert "error" in missing, missing
    print("self-test: trace ok (module_loads 4, launch_calls 3)")
    print("self-test: ok (PTX, fatbin, ELF, SASS, trace)")


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Offline PTX census for CUDA binaries (Z0).",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument("paths", nargs="*", help="files or directories to census")
    parser.add_argument("--json", action="store_true", help="emit JSON, not a table")
    parser.add_argument("--trace", type=Path, help="CUDA trace log, for module loads")
    parser.add_argument(
        "--sass", action="store_true", help="inputs are cuobjdump or nvdisasm dumps"
    )
    parser.add_argument(
        "--filter", metavar="REGEX", help="keep SASS functions whose name matches"
    )
    parser.add_argument(
        "--invert", action="store_true", help="keep SASS functions that do not match --filter"
    )
    parser.add_argument(
        "--top", type=int, default=0, metavar="N", help="print the N largest SASS functions"
    )
    parser.add_argument("--self-test", action="store_true", help="run the built-in test")
    arguments = parser.parse_args()

    if arguments.self_test:
        self_test()
        return 0
    if not arguments.paths:
        parser.error("no input paths; pass a CUDA binary, fatbin, PTX file, or a directory")
    if arguments.invert and not arguments.filter:
        parser.error("--invert needs --filter")
    if arguments.filter and not arguments.sass:
        parser.error("--filter needs --sass")
    try:
        pattern = re.compile(arguments.filter) if arguments.filter else None
    except re.error as error:
        parser.error(f"bad --filter regex: {error}")

    containers = []
    if arguments.sass:
        for path in iter_sass_paths(arguments.paths):
            containers.extend(census_sass_file(path, pattern, arguments.invert))
    else:
        for path in iter_paths(arguments.paths):
            containers.extend(census_file(path))
    totals = totals_from(containers)
    trace = trace_counts(arguments.trace) if arguments.trace else None
    filter_text = ""
    if arguments.filter:
        filter_text = arguments.filter + (" (inverted)" if arguments.invert else "")

    if arguments.json:
        json.dump(
            _json_report(containers, totals, trace, filter_text), sys.stdout, indent=2
        )
        sys.stdout.write("\n")
    else:
        _print_table(containers, totals, trace, arguments.top, filter_text)

    if not containers:
        message = (
            "no SASS instructions found"
            if arguments.sass
            else "no CUDA fatbins or PTX found"
        )
        print(message, file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
