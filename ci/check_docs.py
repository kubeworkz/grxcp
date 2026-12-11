#!/usr/bin/env python3
"""Check that every reference the documentation makes to this tree resolves.

This exists because a sweep done by hand found six dangling references that
several careful readings had not: `tests/bench/sgemm_cycles.cpp` renamed out
from under two documents, three GRXGPU paths written as if they were ours, and
a phase 6 exit clause quoting a Phase 4 target that was never set. None of them
were wrong when written. They rotted, quietly, because nothing checked them.

Reading does not catch this class of drift. Only a machine that opens every
path does. So:

  1. every `path/like/this` in backticks that names something in this tree
     resolves to a file or directory that exists;
  2. every markdown link to a local page resolves, relative to the page that
     makes the link;
  3. every reference of the form `some_doc.md 7.13` names a section that
     some_doc.md actually has;
  4. every bare `§7.13` or `(section 7.13)` names a section number in the
     nearest document named before it on its line, when that line names exactly
     one and the mention is not only inside a markdown link (inline,
     reference-style or image); a short, explicit alias table binds phrases
     such as `CPU document` and `GRXCP architecture` only when they immediately
     precede the number; with no document in scope, the number must exist in
     SOME document here;
  5. every markdown link carrying a `#fragment` names a heading that exists in
     the target page, by GitHub's slug rules;
  6. the six statuses in `docs/index.md` are generated from their documents'
     headers, and the evidence paths named for them exist;
  7. every backticked `path:line` reference to a local file names a line that
     file actually has.

WHAT EACH CHECK DOES NOT PROVE, stated because a gate that overstates itself is
worse than no gate:

  * Check 1 adjudicates a path only when its first component is a directory of
    this repository. `grxgpu/...` and `c930/...` name other repositories and
    cannot be resolved from here; `hw/dpi` and `kernels/sgemm.cpp` are
    fragments relative to a tree this checkout does not contain. Those are
    counted and printed, not silently dropped -- if `tests/` were ever deleted,
    all 70-odd `tests/...` references would move from checked to unchecked and
    the count would say so.
  * Check 3 is skipped when the named .md is not in this repository, for the
    same reason.
  * Check 4 binds a bare number to a document only when that document is named
    on the same line before the number, and no other document is. A paragraph is
    too coarse: a citation at its start would make every later number its
    responsibility, which is how the first version of this check produced
    fifteen wrong-document failures. When the mention is missing or ambiguous,
    the reference is counted as unbound and falls back to the pooled check: the
    number exists somewhere, not necessarily where the writer meant. Bound
    failures are failures; unbound successes are printed in the unchecked count
    rather than silently counted as proof.
  * Check 4 aliases are an explicit, source-scoped table. A phrase not in it --
    notably bare `architecture` -- remains unbound, so a GPU architecture
    reference cannot resolve to the core architecture document by accident.
  * A filename that appears only inside a markdown link -- inline, reference
    style, or image -- is a citation, not the subject of the sentence, so it
    does not bind a later number. The board plan's "[doc](doc.md), §4.3 and
    §3.3" means the plan's own sections; binding those numbers to doc.md was
    wrong every time.
  * Check 5 proves a heading with that slug exists. It does not prove the
    heading still says what the link promised, and it cannot catch a link whose
    anchor survives a rewrite of the section's contents.
  * Check 5 does not implement GitHub's `-1` suffixes for duplicate headings:
    two headings with the same text both slug to the same value here. No
    document uses an anchor today, so nothing measured changes; it is a limit
    for the first one that does.
  * Check 6 proves that each index status is the status sentence in its source
    document, limited to the clauses the index presents, plus the one declared
    qualifier. It also proves that each declared evidence path exists. It does
    **not** prove that the status is true, that the evidence is sufficient, or
    that no unlisted capability exists. A path is a witness, not a verdict.
  * Check 7 validates a line number only when the path resolves to a local
    file from the citing page or the repository root. It proves that the file
    has that many lines, not that the named line still contains the promised
    code; an optional column is parsed but not checked, and a bare filename
    that resolves nowhere is counted as unchecked, the same as the other
    cross-repository references.
  * Fenced blocks are not read at all. They hold intended-layout diagrams and
    shell transcripts -- grxcp_architecture.md 9 lists a dozen files nobody has
    written yet -- and opening those would report a plan as a defect. This
    excludes nothing today: measured against the current tree, zero
    reference-shaped strings live inside a fence. It is a rule for the next
    person who puts one there.
  * A bare `filename.md` in backticks, with no directory, is not checked --
    too many of those are other repositories' files.

--self-test plants a broken reference of each kind in a fixture tree and fails
unless every one is caught, because a gate nobody has watched fail is not a
gate. It runs first, every time.

  ./ci/check_docs.py [--list-unchecked] [--sync-index-status] [--self-test]
"""

import pathlib
import re
import sys
import tempfile

# Build outputs hold copies of the sources and would be checked twice, with the
# second copy resolving against the wrong root.
SKIP_DIRS = {".git", "_sync", "_to_delete", "__pycache__"}

BACKTICK_PATH = re.compile(r"`([A-Za-z0-9_][A-Za-z0-9_./+*-]*/[A-Za-z0-9_./+*-]*)`")
# A trailing :column is accepted but not checked; only line and range bounds
# are validated.
PATH_LINE = re.compile(
    r"`(?P<path>[A-Za-z0-9_][A-Za-z0-9_./+-]*\.[A-Za-z0-9_+-]+)"
    r":(?P<line>\d+)(?:(?::\d+)|-(?P<end>\d+))?`"
)
MD_LINK = re.compile(r"\]\(([^)\s]+)\)")
# Every form a filename can be cited in: inline links and images, full or
# collapsed reference links, shortcut references, and reference images.
LINK_SPAN = re.compile(
    r"!?\[[^\]]*\]\([^)]*\)"
    r"|!?\[[^\]]*\]\[[^\]]*\]"
    r"|!?\[[^\]]+\]"
)

# Prose aliases for documents whose shorthand is stable enough to check. The
# scope is the source basename; None means every document. "plan" is scoped
# because it means different documents in the board and PTA plans, and
# "baseline" is scoped to the handoffs that use it for the Fotonix baseline.
# "architecture" is deliberately absent: a GPU architecture reference must not
# resolve to the core architecture document.
ALIASES = (
    ("CPU document", None, "pta_cpu_integration.md"),
    ("GPU document", None, "pta_gpu_integration.md"),
    ("PTA plan", None, "pta_program_plan.md"),
    ("program plan", None, "pta_program_plan.md"),
    ("board plan", None, "board_program_plan.md"),
    ("GRXCP architecture", None, "grxcp_architecture.md"),
    ("plan", "board_program_plan.md", "board_program_plan.md"),
    ("plan", "pta_chiplet_regmap.md", "board_program_plan.md"),
    ("plan", "pta_chiplet_calibration.md", "board_program_plan.md"),
    ("baseline", "pta_handoff_grxgpu.md", "pta_fotonix_baseline.md"),
    ("baseline", "pta_handoff_review.md", "pta_fotonix_baseline.md"),
)

FIXTURE_ALIASES = (
    ("CPU document", None, "c.md"),
    ("GRXCP architecture", None, "d.md"),
    ("plan", "a.md", "d.md"),
)

# The six statuses in docs/index.md are derived, not a second hand-written
# copy. `parts` keeps the first N comma-separated clauses from the document's
# status sentence; parenthetical citations are removed first. `qualifier` is
# the only text the header cannot supply -- for example, the review's title
# says it is a review, while the index also says nothing was built. The gate
# prints the generated status when the index disagrees, so a status edit shows
# exactly what changed.
#
# Evidence paths are presence checks only. They keep a status from pointing at
# an invented artifact; they do not prove that the artifact is enough to make
# the status true. See the limitation in the module docstring and ci/README.md.
STATUS_INDEX = (
    {
        "label": "Heterogeneous devices",
        "doc": "docs/designs/heterogeneous_devices.md",
        "source": "status",
        "parts": 2,
        "qualifier": None,
        "evidence": ("src/backends/npu_c930", "src/runtime/context.cpp"),
    },
    {
        "label": "PTA on the CPU",
        "doc": "docs/designs/pta_cpu_integration.md",
        "source": "status",
        "parts": 2,
        "qualifier": None,
        "evidence": (
            "src/backends/npu_c930",
            "tests/libs/test_grxblas_npu.cpp",
            "tests/unit/test_npu_analog_property.cpp",
        ),
    },
    {
        "label": "PTA on the GPU",
        "doc": "docs/designs/pta_gpu_integration.md",
        "source": "status",
        "parts": 2,
        "qualifier": None,
        "evidence": ("docs/designs/pta_gpu_sched.py",),
    },
    {
        "label": "TPA-QCN PTA review",
        "doc": "docs/designs/pta_tpaqcn_review.md",
        "source": "title",
        "parts": 1,
        "qualifier": "nothing built",
        "evidence": (
            "docs/designs/pta_tpaqcn_audit.py",
            "docs/designs/pta_tpaqcn_measured.py",
        ),
    },
    {
        "label": "The GRXCP developer interface",
        "doc": "docs/designs/developer_interface.md",
        "source": "status",
        "parts": 1,
        "qualifier": "not built",
        "evidence": ("tests/bench/block_cycles.cpp",),
    },
    {
        "label": "Adapting ZLUDA's approach",
        "doc": "docs/designs/zluda_investigation_plan.md",
        "source": "status",
        "parts": 1,
        "qualifier": "one gate written and unrun",
        "evidence": ("tests/libs/test_two_modules.cpp",),
    },
)

STATUS_LINE = re.compile(r"^\*\*Status:\s*(?P<text>.+?)\*\*", re.M)
TITLE_REVIEW = re.compile(r"^#\s+.*?:\s*(?P<text>.+?)\s+of\b", re.M)
INDEX_ENTRY = re.compile(
    r"^- \[(?P<label>[^\]]+)\]\((?P<target>[^)]+)\)"
    r"\s+\u2014\s+\*\*(?P<status>.+?)\*\*:",
    re.M | re.S,
)

DOC_MENTION = re.compile(r"`?((?:[A-Za-z0-9_./-]*/)?[A-Za-z0-9_]+\.md)`?")

# A named reference takes two forms and they need different strictness. With an
# explicit marker -- `foo.md` §15, foo.md section 7.4 -- any number is a section
# number. Without one, only a DOTTED number is: "foo.md 7.13" is a reference,
# "foo.md and 3 others" is a sentence. Getting this wrong is not academic; the
# first version of this file demanded only dotted numbers, so `gpu_chip_design.md`
# §15 fell through to check 4 and was reported as a section existing in no
# document, when in truth it names a section of a document this checkout does
# not contain and cannot be adjudicated at all.
#
# The leading path is captured, not skipped over, because it decides WHOSE
# document is meant. `grxgpu/AGENTS.md` §4 must not be adjudicated against our
# AGENTS.md -- and would have been, silently and successfully, since ours does
# happen to have a section 4.
NAMED_SECTION = re.compile(
    r"`?((?:[A-Za-z0-9_./-]*/)?[A-Za-z0-9_]+\.md)`?[ ,]*"
    r"(?:(?:§ ?|section |sec\. )(\d+(?:\.\d+)*)|(\d+\.\d+))"
)
BARE_SECTION = re.compile(r"(?:§ ?|section |sec\. )(\d+(?:\.\d+)*)")
HEADING = re.compile(r"^#{2,6}\s+(\d+(?:\.\d+)*)\.?(?:\s+(.*?))?\s*$")
ANY_HEADING = re.compile(r"^#{1,6}\s+(.+?)\s*#*\s*$")


def slug(text: str) -> str:
    """GitHub's heading slug, near enough: lowercase, punctuation removed."""
    s = text.strip().lower().replace("`", "")
    s = re.sub(r"[^\w\s-]", "", s)
    s = re.sub(r"\s+", "-", s)
    return s.strip("-")


def alias_entries(doc_name, aliases):
    """The aliases available in one source document, longest first."""
    selected = {}
    for phrase, scope, target in aliases:
        if scope is None or scope == doc_name:
            selected[phrase] = target
    return sorted(selected.items(), key=lambda item: (-len(item[0]), item[0]))


def alias_pattern(entries):
    """Match an alias only when it immediately precedes a section number."""
    if not entries:
        return None, {}
    alternatives = "|".join(re.escape(phrase) for phrase, _ in entries)
    pattern = re.compile(
        r"(?<![A-Za-z0-9_])(?:the\s+)?(?P<phrase>" + alternatives + r")"
        r"(?:\s+document)?(?:['’]s)?\s*[,;:]?\s*"
        r"(?:§\s*|section\s+)(?P<num>\d+(?:\.\d+)*)",
        re.IGNORECASE,
    )
    return pattern, {phrase.casefold(): target for phrase, target in entries}


def normalize_status(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip().lower()


def generated_status(text: str, entry):
    """The index status a document header generates, or None if it is absent."""
    pattern = TITLE_REVIEW if entry.get("source") == "title" else STATUS_LINE
    match = pattern.search(text)
    if match is None:
        return None
    # Parenthetical citations do not change the status. The GPU entry says
    # "except G1 (§7)"; the index presents the same claim without the citation.
    raw = re.sub(r"\s*\([^)]*\)", "", match.group("text"))
    clauses = [clause.strip() for clause in raw.split(",") if clause.strip()]
    if not clauses:
        return None
    keep = max(1, int(entry.get("parts", 1)))
    status = normalize_status(", ".join(clauses[:keep]).rstrip("."))
    qualifier = entry.get("qualifier")
    if qualifier:
        status = f"{status}, {normalize_status(qualifier)}"
    return status


def index_status_entries(text: str):
    """The link label -> status match for every status-bearing index entry."""
    return {match.group("label"): match for match in INDEX_ENTRY.finditer(text)}


def status_target(entry) -> str:
    doc = entry["doc"].replace("\\", "/")
    return doc[len("docs/"):] if doc.startswith("docs/") else doc


def check_status_registry(root: pathlib.Path, registry=STATUS_INDEX):
    """Check generated index statuses and their declared evidence paths.

    Returns (statuses checked, evidence paths checked, failures). A failure is
    the same (document, line, kind, detail) shape as scan() uses.
    """
    index_path = root / "docs/index.md"
    if not index_path.is_file():
        return 0, 0, [
            ("docs/index.md", 0, "status index", "docs/index.md is missing")
        ]
    index_text = index_path.read_text(encoding="utf-8", errors="replace")
    entries = index_status_entries(index_text)
    failures = []
    statuses_checked = 0
    evidence_checked = 0

    for entry in registry:
        doc_path = root / entry["doc"]
        generated = None
        if doc_path.is_file():
            generated = generated_status(
                doc_path.read_text(encoding="utf-8", errors="replace"), entry
            )
        if generated is None:
            failures.append((
                entry["doc"], 0, "status header",
                f"no {entry.get('source', 'status')} header for {entry['label']}",
            ))

        match = entries.get(entry["label"])
        if match is None:
            failures.append((
                "docs/index.md", 0, "status index",
                f"no status entry for {entry['label']}",
            ))
        else:
            statuses_checked += 1
            lineno = index_text.count("\n", 0, match.start()) + 1
            if match.group("target") != status_target(entry):
                failures.append((
                    "docs/index.md", lineno, "status index",
                    f"{entry['label']} links {match.group('target')}, "
                    f"not {status_target(entry)}",
                ))
            actual = normalize_status(match.group("status"))
            if generated is not None and actual != generated:
                failures.append((
                    "docs/index.md", lineno, "status",
                    f"{entry['label']}: index says {actual!r}; "
                    f"generated {generated!r}",
                ))

        for evidence in entry.get("evidence", ()):
            if (root / evidence).exists():
                evidence_checked += 1
            else:
                failures.append((
                    entry["doc"], 0, "status evidence",
                    f"{entry['label']}: {evidence}",
                ))

    return statuses_checked, evidence_checked, failures


def sync_index_status(root: pathlib.Path, registry=STATUS_INDEX) -> int:
    """Rewrite the six index status spans from their source headers."""
    index_path = root / "docs/index.md"
    if not index_path.is_file():
        print("  FAIL  docs/index.md is missing")
        return 1
    raw = index_path.read_bytes()
    newline = "\r\n" if b"\r\n" in raw else "\n"
    text = raw.decode("utf-8").replace("\r\n", "\n")
    entries = index_status_entries(text)
    replacements = []
    problems = []

    for entry in registry:
        match = entries.get(entry["label"])
        if match is None:
            problems.append(f"no status entry for {entry['label']}")
            continue
        if match.group("target") != status_target(entry):
            problems.append(
                f"{entry['label']} links {match.group('target')}, "
                f"not {status_target(entry)}"
            )
            continue
        doc_path = root / entry["doc"]
        generated = None
        if doc_path.is_file():
            generated = generated_status(
                doc_path.read_text(encoding="utf-8", errors="replace"), entry
            )
        if generated is None:
            problems.append(
                f"no {entry.get('source', 'status')} header for {entry['label']}"
            )
            continue
        if normalize_status(match.group("status")) != generated:
            replacements.append((*match.span("status"), generated))

    if problems:
        for problem in problems:
            print(f"  FAIL  status index: {problem}")
        return 1
    for start, end, generated in reversed(replacements):
        text = text[:start] + generated + text[end:]
    if replacements:
        index_path.write_bytes(text.replace("\n", newline).encode("utf-8"))
    print(
        f"  ok    {len(registry)} index statuses generated from headers"
        + (f"; {len(replacements)} updated" if replacements else "; already current")
    )
    return 0


def resolves(base: pathlib.Path, target: str) -> bool:
    """Does target exist under base? Globs count if they match anything."""
    if any(c in target for c in "*?["):
        try:
            return any(base.glob(target))
        except (ValueError, IndexError):
            return False
    return (base / target).exists()


def scan(root: pathlib.Path, aliases=ALIASES):
    """Returns (docs, checked, unchecked, failures) for one tree."""

    def skipped(path):
        rel = path.relative_to(root)
        parts = rel.parts[:-1]
        for depth in range(1, len(parts) + 1):
            part = parts[depth - 1]
            if part in SKIP_DIRS or part.startswith("build-"):
                return True
            # A checkout of another repository is its own tree, with its own
            # root: its references resolve there, not here.
            if (root.joinpath(*parts[:depth]) / ".git").exists():
                return True
        return False

    docs = sorted(p for p in root.rglob("*.md") if not skipped(p))

    # The set of first components this checker is entitled to adjudicate: the
    # directories that actually exist at the top of this repository. Deriving
    # it rather than hardcoding it means a new top-level directory is covered
    # the day it appears, and -- more to the point -- a path naming a directory
    # that no longer exists stops being adjudicated LOUDLY, in the unchecked
    # count, instead of quietly passing.
    repo_dirs = {
        p.name
        for p in root.iterdir()
        if p.is_dir()
        and not p.name.startswith((".", "build-"))
        and p.name not in SKIP_DIRS
        and not (p / ".git").exists()
    }

    failures = []   # (relative document, line number, kind, what is missing)
    unchecked = {}  # first component -> [(document, line, text)]
    checked = {
        "paths": 0,
        "path_lines": 0,
        "links": 0,
        "anchors": 0,
        "aliased": 0,
        "named": 0,
        "bound": 0,
        "bare": 0,
    }

    def note_unchecked(key, doc, lineno, text):
        unchecked.setdefault(key, []).append((doc, lineno, text))

    # Section numbers and heading slugs, per document. The numbers are what
    # checks 3 and 4 consult; the slugs are what check 5 opens.
    headings = {}
    slugs = {}
    for doc in docs:
        nums = {}
        slugs[doc] = set()
        for line in doc.read_text(encoding="utf-8", errors="replace").splitlines():
            m = HEADING.match(line)
            if m:
                nums[m.group(1)] = (m.group(2) or "").strip().rstrip("#").strip()
            h = ANY_HEADING.match(line)
            if h:
                slugs[doc].add(slug(h.group(1)))
        headings[doc] = nums
    all_headings = set().union(*headings.values()) if headings else set()

    by_basename = {}
    for doc in docs:
        by_basename.setdefault(doc.name, doc)
    path_to_doc = {doc.resolve(): doc for doc in docs}

    def named_doc(name):
        """The document a mention names, if it is one of ours."""
        return by_basename.get(name.rsplit("/", 1)[-1])

    for doc in docs:
        rel = doc.relative_to(root).as_posix()
        here = doc.parent
        text = doc.read_text(encoding="utf-8", errors="replace")
        alias_re, alias_targets = alias_pattern(alias_entries(doc.name, aliases))

        fenced = False
        for lineno, line in enumerate(text.splitlines(), 1):
            # Fenced blocks are skipped. They hold intended-layout diagrams and
            # shell transcripts, where a path is a plan or an example rather
            # than a claim about this tree -- grxcp_architecture.md 9 is a tree
            # listing with a dozen files nobody has written yet. Prose is where
            # a backticked path asserts something, so prose is what is opened.
            if line.lstrip().startswith("```"):
                fenced = not fenced
                continue
            if fenced:
                continue

            links = [(m.start(), m.end()) for m in LINK_SPAN.finditer(line)]
            alias_spans = []
            if alias_re is not None:
                for hit in alias_re.finditer(line):
                    if any(start <= hit.start() < end for start, end in links):
                        continue
                    phrase = hit.group("phrase").casefold()
                    target_doc = by_basename.get(alias_targets[phrase])
                    if target_doc is None or target_doc not in headings:
                        failures.append((
                            rel, lineno, "alias",
                            f"unknown alias target: {hit.group('phrase')}",
                        ))
                        continue
                    before = set()
                    for m in DOC_MENTION.finditer(line, 0, hit.start()):
                        if any(start <= m.start() < end for start, end in links):
                            continue
                        mentioned = named_doc(m.group(1))
                        if mentioned is not None and mentioned in headings:
                            before.add(mentioned)
                    if before and target_doc not in before:
                        note_unchecked(
                            "ambiguous alias", rel, lineno, hit.group(0)
                        )
                        continue
                    alias_spans.append((hit.start(), hit.end()))
                    checked["aliased"] += 1
                    num = hit.group("num")
                    if num not in headings[target_doc]:
                        failures.append((
                            rel, lineno, "alias",
                            f"{target_doc.name} §{num} "
                            f"(alias: {hit.group('phrase')})",
                        ))

            kept = list(line)
            for start, end in alias_spans:
                kept[start:end] = " " * (end - start)
            section_line = "".join(kept)

            # 1. backticked paths
            for target in BACKTICK_PATH.findall(line):
                target = target.rstrip("/")
                if resolves(root, target) or resolves(here, target):
                    checked["paths"] += 1
                    continue
                head = target.split("/", 1)[0]
                if head in repo_dirs:
                    checked["paths"] += 1
                    failures.append((rel, lineno, "path", target))
                else:
                    note_unchecked(head, rel, lineno, target)

            # 1b. backticked file:line references, but only when the file is
            # local. A bare filename that resolves nowhere is another tree's
            # file, exactly like a bare filename without a line number.
            for hit in PATH_LINE.finditer(line):
                target = hit.group("path")
                reference = hit.group(0).strip("`")
                local_file = None
                for base in (here, root):
                    candidate = base / target
                    if candidate.is_file():
                        local_file = candidate
                        break
                if local_file is None:
                    head = target.split("/", 1)[0]
                    if head in repo_dirs:
                        checked["path_lines"] += 1
                        failures.append((rel, lineno, "path", target))
                    else:
                        note_unchecked(head, rel, lineno, reference)
                    continue
                checked["path_lines"] += 1
                first = int(hit.group("line"))
                last = int(hit.group("end") or first)
                total = len(
                    local_file.read_text(
                        encoding="utf-8", errors="replace"
                    ).splitlines()
                )
                if first < 1 or last < first or last > total:
                    failures.append((rel, lineno, "path line", reference))

            # 2. markdown links to local pages
            for raw in MD_LINK.findall(line):
                if raw.startswith(("http:", "https:", "mailto:", "ftp:")):
                    continue
                target, _, frag = raw.partition("#")
                if not target:
                    checked["anchors"] += 1
                    if frag not in slugs.get(doc, set()):
                        failures.append((rel, lineno, "anchor", raw))
                    continue
                if resolves(here, target) or resolves(root, target):
                    checked["links"] += 1
                    if frag:
                        candidate = here / target
                        if not candidate.exists():
                            candidate = root / target
                        target_doc = path_to_doc.get(candidate.resolve())
                        if target_doc is not None:
                            checked["anchors"] += 1
                            if frag not in slugs[target_doc]:
                                failures.append((rel, lineno, "anchor", raw))
                    continue
                head = target.split("/", 1)[0]
                if target.endswith(".md") or head in repo_dirs:
                    checked["links"] += 1
                    failures.append((rel, lineno, "link", target))
                else:
                    note_unchecked(head, rel, lineno, target)

            # 3. "some_doc.md 7.13" -- checked against that document
            for name, marked, dotted in NAMED_SECTION.findall(section_line):
                num = marked or dotted
                if "/" in name:
                    # Qualified: it resolves as written, or it is someone else's.
                    target_doc = next(
                        (b / name for b in (here, root) if (b / name).exists()), None
                    )
                else:
                    target_doc = by_basename.get(name)
                if target_doc is None or target_doc not in headings:
                    note_unchecked(name, rel, lineno, f"{name} {num}")
                    continue
                checked["named"] += 1
                if num not in headings[target_doc]:
                    failures.append((rel, lineno, "section", f"{name} {num}"))

            # 4. bare "§7.13" / "(section 7.13)", bound to a document named
            # earlier on the same line when there is exactly one.
            masked = NAMED_SECTION.sub(
                lambda m: " " * len(m.group(0)), section_line
            )
            mentions = []
            for m in DOC_MENTION.finditer(line):
                if any(start <= m.start() < end for start, end in links):
                    continue
                target = named_doc(m.group(1))
                if target is not None and target in headings:
                    mentions.append((m.start(), target))
            for m in BARE_SECTION.finditer(masked):
                num = m.group(1)
                scope = {d for pos, d in mentions if pos < m.start()}
                if len(scope) == 1:
                    target_doc = next(iter(scope))
                    checked["bound"] += 1
                    if num not in headings[target_doc]:
                        failures.append((
                            rel, lineno, "bound",
                            f"{target_doc.name} §{num} (bound)",
                        ))
                    continue
                checked["bare"] += 1
                if num not in all_headings:
                    failures.append((rel, lineno, "section", f"§{num} (no document)"))
                else:
                    note_unchecked("unbound section", rel, lineno, f"§{num}")

    return docs, checked, unchecked, failures


FIXTURE = {
    "src/real.cpp": "int main() { return 0; }\n",
    "b.md": "# B\n\n## 2. Two\n\n### 2.1 Two point one\n\n## 4. Four (more)\n",
    "c.md": "# C\n\n## 7. Seven\n",
    "d.md": "# D\n\n## 9. Nine\n",
    "a.md": """# A

Good path `src/real.cpp`, bad path `src/gone.cpp`.
Good file:line `src/real.cpp:1`, bad `src/real.cpp:2`.
Good bare file:line `b.md:2`, bad `b.md:99`.
Good file:line:col `src/real.cpp:1:1`.
Good line range `src/real.cpp:1-1`, bad `src/real.cpp:1-2`.
Bad missing local line `src/absent.cpp:2`.
Bad zero line `src/real.cpp:0`.
Bad reversed range `src/real.cpp:2-1`.
Good link [b](b.md), bad link [gone](missing.md).
Good anchor [b2](b.md#2-two), bad anchor [nine](b.md#9-missing).
Good same-page [here](#a), bad same-page [nowhere](#no-such).
Good section b.md 2.1, bad section b.md 9.9.

Reference link [b.md][ref] says §7.
Image link ![b.md](https://example.com/pic.png) says §7.
Reference image ![b.md][img] says §7.
Inline target [text](b.md) says §7.
Image target ![text](b.md) says §7.

b.md says §2.1 and §9.9.

CPU document §7.
CPU document §9.9.
plan's §9.
GRXCP architecture §9.
GRXCP architecture §9.9.
GPU architecture §7.
c930 architecture document §7.
[CPU document](c.md) says §9.

## 5. Unbound

Good bare §2.1, bad bare §8.8.
Not ours: `upstream/thing.cpp:9` and `upstream/notes.md` §4.

```
A planned tree, not a claim: `src/real.cpp:999` [p](planned.md) §7.7
```

[ref]: b.md
[img]: https://example.com/pic.png
""",
}

EXPECTED = {
    ("path", "src/gone.cpp"),
    ("link", "missing.md"),
    ("anchor", "b.md#9-missing"),
    ("anchor", "#no-such"),
    ("section", "b.md 9.9"),
    ("bound", "b.md §9.9 (bound)"),
    ("alias", "c.md §9.9 (alias: CPU document)"),
    ("alias", "d.md §9.9 (alias: GRXCP architecture)"),
    ("section", "§8.8 (no document)"),
    ("path line", "src/real.cpp:2"),
    ("path line", "b.md:99"),
    ("path line", "src/real.cpp:1-2"),
    ("path", "src/absent.cpp"),
    ("path line", "src/real.cpp:0"),
    ("path line", "src/real.cpp:2-1"),
}


STATUS_FIXTURE = {
    "docs/index.md": """# Index

- [A](designs/a.md) — **design, with one part built**: A.
- [B](designs/b.md) — **design, mostly built**: B.
- [C](designs/c.md) — **a review, nothing built**: C.
- [D](designs/d.md) — **a proposal, not built**: D.
- [E](designs/e.md) — **an investigation plan, one gate written and unrun**: E.
- [F](designs/f.md) — **design, staged behind the CPU path except G1**: F.
""",
    "docs/designs/a.md": "# A\n\n**Status: DESIGN, with one part built.**\n",
    "docs/designs/b.md": "# B\n\n**Status: DESIGN, mostly built.**\n",
    "docs/designs/c.md": "# C: a review of something\n",
    "docs/designs/d.md": "# D\n\n**Status: a proposal, and the case.**\n",
    "docs/designs/e.md": "# E\n\n**Status: an investigation plan, and an argument.**\n",
    "docs/designs/f.md": (
        "# F\n\n**Status: DESIGN, staged behind the CPU path except G1 (§7), "
        "nothing built.**\n"
    ),
    "src/ev-a": "evidence\n",
    "src/ev-b": "evidence\n",
    "src/ev-c": "evidence\n",
    "src/ev-d": "evidence\n",
    "src/ev-e": "evidence\n",
    "src/ev-f": "evidence\n",
}

STATUS_FIXTURE_REGISTRY = (
    {"label": "A", "doc": "docs/designs/a.md", "source": "status",
     "parts": 2, "qualifier": None, "evidence": ("src/ev-a",)},
    {"label": "B", "doc": "docs/designs/b.md", "source": "status",
     "parts": 2, "qualifier": None, "evidence": ("src/ev-b",)},
    {"label": "C", "doc": "docs/designs/c.md", "source": "title",
     "parts": 1, "qualifier": "nothing built", "evidence": ("src/ev-c",)},
    {"label": "D", "doc": "docs/designs/d.md", "source": "status",
     "parts": 1, "qualifier": "not built", "evidence": ("src/ev-d",)},
    {"label": "E", "doc": "docs/designs/e.md", "source": "status",
     "parts": 1, "qualifier": "one gate written and unrun",
     "evidence": ("src/ev-e",)},
    {"label": "F", "doc": "docs/designs/f.md", "source": "status",
     "parts": 2, "qualifier": None, "evidence": ("src/ev-f",)},
)


def status_self_test() -> bool:
    """Exercise generation, drift detection, evidence checks, and sync."""
    with tempfile.TemporaryDirectory() as tmp:
        root = pathlib.Path(tmp)
        for name, body in STATUS_FIXTURE.items():
            path = root / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(body, encoding="utf-8")
        index_path = root / "docs/index.md"
        index_text = index_path.read_text(encoding="utf-8")
        ok = True

        checked, evidence, failures = check_status_registry(
            root, STATUS_FIXTURE_REGISTRY
        )
        if failures or checked != 6 or evidence != 6:
            print(
                f"  FAIL  self-test: status registry checked {checked} statuses "
                f"and {evidence} evidence paths, {len(failures)} failures"
            )
            for failure in failures:
                print(f"        {failure}")
            ok = False

        # A stale index status must fail, and must name the generated value.
        index_path.write_text(
            index_text.replace("design, mostly built", "design, mostly done"),
            encoding="utf-8",
        )
        _, _, failures = check_status_registry(root, STATUS_FIXTURE_REGISTRY)
        if not any(kind == "status" for _, _, kind, _ in failures):
            print("  FAIL  self-test: a stale index status was NOT caught")
            ok = False

        # Restore the index so the next case cannot pass on the stale text above.
        index_path.write_text(index_text, encoding="utf-8")

        # A header edit must fail even when the index still has the old text.
        a_path = root / "docs/designs/a.md"
        a_text = a_path.read_text(encoding="utf-8")
        a_path.write_text(
            a_text.replace("one part built", "one part done"), encoding="utf-8"
        )
        _, _, failures = check_status_registry(root, STATUS_FIXTURE_REGISTRY)
        if not any(kind == "status" for _, _, kind, _ in failures):
            print("  FAIL  self-test: a changed status header was NOT caught")
            ok = False
        a_path.write_text(a_text, encoding="utf-8")

        # A missing evidence path must fail. Restore it for the sync check.
        ev_c = root / "src/ev-c"
        ev_c.unlink()
        _, _, failures = check_status_registry(root, STATUS_FIXTURE_REGISTRY)
        if not any(kind == "status evidence" for _, _, kind, _ in failures):
            print("  FAIL  self-test: missing status evidence was NOT caught")
            ok = False
        ev_c.write_text("evidence\n", encoding="utf-8")

        # The generator must put the header-derived value back in the index.
        index_path.write_text(
            index_text.replace("design, mostly built", "design, mostly done"),
            encoding="utf-8",
        )
        if sync_index_status(root, STATUS_FIXTURE_REGISTRY) != 0:
            print("  FAIL  self-test: status sync failed")
            ok = False
        else:
            synced = index_path.read_text(encoding="utf-8")
            if "**design, mostly built**" not in synced:
                print("  FAIL  self-test: status sync did not restore the header value")
                ok = False
            _, _, failures = check_status_registry(root, STATUS_FIXTURE_REGISTRY)
            if failures:
                print("  FAIL  self-test: registry still fails after sync")
                ok = False

        if ok:
            print(
                "  ok    self-test: index statuses are generated from headers, "
                "stale text and missing evidence are caught"
            )
        return ok


def self_test() -> bool:
    """Plant a broken reference of each kind and require every one to be caught."""
    with tempfile.TemporaryDirectory() as tmp:
        root = pathlib.Path(tmp)
        for name, body in FIXTURE.items():
            path = root / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(body, encoding="utf-8")

        _, checked, unchecked, failures = scan(root, FIXTURE_ALIASES)
        got = {(kind, target) for _, _, kind, target in failures}

        ok = True
        for kind, target in sorted(EXPECTED):
            if (kind, target) not in got:
                print(f"  FAIL  self-test: a broken {kind} was NOT caught: {target}")
                ok = False
        for kind, target in sorted(got - EXPECTED):
            print(f"  FAIL  self-test: a sound reference was reported: {kind} {target}")
            ok = False
        # The good half of each pair has to have been checked and passed, or the
        # catches above could come from a checker that fails everything.
        for key, want in (
            ("paths", 1),
            ("path_lines", 10),
            ("links", 1),
            ("anchors", 2),
            ("aliased", 3),
            ("named", 2),
            ("bound", 2),
            ("bare", 2),
        ):
            if checked[key] < want:
                print(
                    f"  FAIL  self-test: only {checked[key]} {key} checked, "
                    f"want {want}"
                )
                ok = False
        if "upstream" not in unchecked or "upstream/notes.md" not in unchecked:
            print("  FAIL  self-test: another repository's paths were adjudicated")
            ok = False
        if not any(
            text == "upstream/thing.cpp:9"
            for items in unchecked.values()
            for _, _, text in items
        ):
            print("  FAIL  self-test: another repository's line reference was adjudicated")

        # A checkout of another repository inside the tree is skipped: its
        # links resolve against its own root. Plant the same broken link twice,
        # without and with the .git that marks a nested checkout, so the case
        # fails in both directions.
        nested = root / "nested"
        nested.mkdir()
        (nested / "README.md").write_text("[gone](missing.md)\n", encoding="utf-8")
        _, _, _, nested_failures = scan(root, FIXTURE_ALIASES)
        if not any(
            rel == "nested/README.md"
            for rel, _, kind, _ in nested_failures if kind == "link"
        ):
            print("  FAIL  self-test: a broken link was NOT caught before .git existed")
            ok = False
        (nested / ".git").mkdir()
        nested_docs, _, _, nested_failures = scan(root, FIXTURE_ALIASES)
        if (nested / "README.md") in nested_docs:
            print("  FAIL  self-test: a nested repository's document was scanned")
            ok = False
        if any(rel == "nested/README.md" for rel, _, _, _ in nested_failures):
            print("  FAIL  self-test: a nested repository's broken link was reported")
            ok = False
        if ok:
            print("  ok    self-test: every planted broken reference is caught")
        status_ok = status_self_test()
        return ok and status_ok


def main() -> int:
    if not self_test():
        return 1

    root = pathlib.Path(__file__).resolve().parent.parent
    if "--sync-index-status" in sys.argv:
        return sync_index_status(root)

    docs, checked, unchecked, failures = scan(root)
    statuses, evidence, status_failures = check_status_registry(root)

    print(f"  {len(docs)} markdown files, {sum(checked.values())} references checked")
    print(
        f"        {statuses} index statuses generated, "
        f"{evidence} status evidence paths checked"
    )
    print(
        f"        {checked['paths']} backticked paths, "
        f"{checked['path_lines']} path:line references, {checked['links']} links, "
        f"{checked['anchors']} anchors, {checked['aliased']} aliased sections, "
        f"{checked['named']} named sections, {checked['bound']} bound sections, "
        f"{checked['bare']} bare sections"
    )

    unbound = unchecked.pop("unbound section", [])
    if unbound:
        print(
            f"  {len(unbound)} bare sections had no document in scope -- "
            "checked only for existence somewhere"
        )
        if "--list-unchecked" in sys.argv:
            for doc, lineno, text in unbound:
                print(f"        {doc}:{lineno}: {text}")

    if unchecked:
        total = sum(len(v) for v in unchecked.values())
        tops = sorted(unchecked.items(), key=lambda kv: (-len(kv[1]), kv[0]))
        # Truncated for the build log, never silently: the total is the count
        # that matters, and --list-unchecked prints every one of them.
        head, rest = tops[:8], tops[8:]
        summary = ", ".join(f"{k} ({len(v)})" for k, v in head)
        if rest:
            summary += f", +{sum(len(v) for _, v in rest)} more in {len(rest)} kinds"
        print(f"  {total} not adjudicated -- not of this tree: {summary}")
        if "--list-unchecked" in sys.argv:
            for key, items in tops:
                for doc, lineno, text in items:
                    print(f"        {doc}:{lineno}: {text}")

    if status_failures:
        print(f"  FAIL  {len(status_failures)} status or evidence checks failed:")
        for rel, lineno, kind, target in status_failures:
            print(f"        {rel}:{lineno}: {kind}: {target}")

    if failures:
        print(f"  FAIL  {len(failures)} references do not resolve:")
        for rel, lineno, kind, target in failures:
            print(f"        {rel}:{lineno}: {kind}: {target}")

    if failures or status_failures:
        return 1

    print(
        "  ok    every documented path, link, anchor, alias and bound section "
        "reference resolves; index statuses and evidence paths agree"
    )
    return 0


if __name__ == "__main__":
    if "--self-test" in sys.argv:
        sys.exit(0 if self_test() else 1)
    sys.exit(main())
