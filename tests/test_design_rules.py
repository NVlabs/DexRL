"""Guard the contributor guide and design-record contract.

A top-level bold
bullet outside fenced code starts an entry, and a heading outside fenced code or a
blank followed by any unindented line, fenced or not, ends it. Details must stay
indented so neither reader drops a constraint or its binds, and `scope: repo`
appears only on the binds line, where the projection reads it.

Citation coverage is explicit: Markdown fragment links whose target, resolved from
the citing file, is the root AGENTS.md or docs/design_record.md, and a double-quoted
or Markdown-emphasised title either after the file name
(``docs/design_record.md "Title"``, ``(docs/design_record.md, *Title*)``) or before
it as an entry or section (``the "Title" entry in docs/design_record.md``), the
name repo-relative and not the tail of a nested guide's path. A title
may wrap across lines, including comment-prefixed ones, and its whitespace is
normalised. The corpus is every tracked text file except this module, whose
literals are fixtures. A record title is a live entry or a heading; an AGENTS.md
title is a heading. Generic file mentions and free-form prose are not references.
"""

import posixpath
import re
import subprocess
from collections import Counter
from collections.abc import Iterator
from pathlib import Path
from urllib.parse import urlsplit

import pytest

ROOT = Path(__file__).resolve().parents[1]
CLOSING = (
    "Before editing a file, read the record entries whose `binds:` name it; "
    "declare any departure under *Departures from the design record* in the MR description."
)
ENTRY = re.compile(r"^- \*\*(.+?)\.\*\* (.+?), because (.+)$")
# The head line is what the record index and a review's bound-entry list carry, so it
# stays readable without the detail under it.
HEAD_BUDGET_BYTES = 600
# The rule is copied into AGENTS.md's Design rules, which loads whole into every
# agent and reviewer context; this keeps each projected line within that guide's budget.
RULE_BUDGET_BYTES = 200
CORPUS_SUFFIXES = {".md", ".py", ".yaml", ".yml", ".sh", ".json", ".toml", ".ini", ".txt", ".cfg"}
AGENTS = "AGENTS.md"
RECORD = "docs/design_record.md"
GUIDES = (AGENTS, RECORD)
# Anchored so a nested guide's path (src/neural_blocks/AGENTS.md) is not read as the root's.
GUIDE = r"(?<![\w./-])`*(" + "|".join(map(re.escape, GUIDES)) + ")`*"
TITLE = r'(?:["“]([^"”\s][^"”]*?)["”]|\*([^*\s][^*]*?)\*)'
TITLE_AFTER = re.compile(GUIDE + r"[ ,(]+" + TITLE)
TITLE_BEFORE = re.compile(TITLE + r" (?:entry|section) (?:in|of) " + GUIDE)


def _fenced(text: str) -> Iterator[tuple[str, bool]]:
    """Yield each line and whether it is a fence marker or inside a fenced block."""
    fence: str | None = None
    for line in text.splitlines():
        marker = re.match(r"^\s*(`{3,}|~{3,})(.*)$", line)
        if marker:
            if fence is None:
                fence = marker[1]
            elif (
                marker[1][0] == fence[0] and len(marker[1]) >= len(fence) and not marker[2].strip()
            ):
                fence = None
            yield line, True
            continue
        yield line, fence is not None
    assert fence is None, "Unclosed fenced block"


def _entries(text: str) -> list[list[str]]:
    """Split the supported Markdown entry grammar.

    Entries and headings start only outside fenced blocks, while a blank line followed by
    an unindented one ends an entry inside a fence too, as the record reader's end rule does.
    """
    entries: list[list[str]] = []
    current: list[str] | None = None
    for line, fenced in _fenced(text):
        if not fenced and re.match(r"^- \*\*(.+?)\*\*", line):
            current = [line]
            entries.append(current)
            continue
        if (not fenced and re.match(r"^#{1,6}(\s|$)", line)) or (
            current and not current[-1].strip() and line and not line[0].isspace()
        ):
            current = None
        if current is not None:
            current.append(line)
    for entry in entries:
        while not entry[-1].strip():
            entry.pop()
    return entries


def _superseded(entry: list[str]) -> bool:
    return "*Superseded by*" in "\n".join(entry)


def _scope_off_binds_line(entry: list[str]) -> bool:
    """Whether `scope: repo` appears on any line but the binds line.

    The record reader takes the marker from anywhere in the entry while the projection reads
    the binds line only, so a marker elsewhere would apply repo-wide with no Design rules line.
    """
    return any("scope: repo" in line for line in entry[:-1])


def _projection(record: str) -> list[str]:
    """The Design rules lines the record's live `scope: repo` entries project, in order.

    Scope is read from the binds line, the only line the record shape lets carry it.
    """
    lines = []
    for entry in _entries(record):
        if _superseded(entry) or not entry[-1].startswith("  scope: repo. binds:"):
            continue
        match = ENTRY.fullmatch(entry[0])
        assert match, f"Repo-wide head is not '- **Title.** rule, because reason.': {entry[0]}"
        lines.append(f"- **{match[1]}.** {match[2]}.")
    return lines


def _headings(text: str) -> list[str]:
    return [
        heading[1]
        for line, fenced in _fenced(text)
        if not fenced and (heading := re.match(r"^#{1,6} (.+)$", line))
    ]


def _heading_slugs(text: str) -> set[str]:
    """GitHub's heading anchors, a repeated heading taking its -1, -2, ... suffix."""
    slugs: set[str] = set()
    seen: Counter[str] = Counter()
    for heading in _headings(text):
        slug = re.sub(r"[^\w\- ]", "", heading.lower()).replace(" ", "-")
        slugs.add(f"{slug}-{seen[slug]}" if seen[slug] else slug)
        seen[slug] += 1
    return slugs


def _citations(text: str) -> list[tuple[str, str]]:
    """The (guide, title) pairs a file cites by title, whitespace-normalised."""
    flat = re.sub(r"\n[ \t]*(?:#+[ \t]*)?", " ", text)
    citations = []
    for name, quoted, emphasized in TITLE_AFTER.findall(flat):
        citations.append((name, " ".join((quoted or emphasized).split())))
    for quoted, emphasized, name in TITLE_BEFORE.findall(flat):
        citations.append((name, " ".join((quoted or emphasized).split())))
    return citations


def _link_citations(citing: str, text: str) -> list[tuple[str, str]]:
    """The (guide, fragment) pairs of Markdown links from ``citing`` to a root guide.

    Targets resolve relative to the repo-relative ``citing`` file, so a link to a nested
    guide is not checked against the root's headings.
    """
    links = []
    for target, fragment in re.findall(r"\]\(([^\s)#]+)#([^)]*)\)", text):
        guide = posixpath.normpath(posixpath.join(posixpath.dirname(citing), target))
        if guide in GUIDES:
            links.append((guide, fragment))
    return links


def _in_repo_binding(binding: str) -> bool:
    """Whether a ``binds:`` path is one the record reader accepts.

    Checked on the raw string, as that reader does: ``Path`` would normalise away ``./``
    and doubled slashes. A directory ends in one ``/``.
    """
    parts = binding.removesuffix("/").split("/")
    return not any(part in ("", ".", "..") for part in parts) and not {"\\", "\0"} & set(binding)


def _tracked(root: Path) -> list[str]:
    """The paths in ``root``'s git index; untracked scratch files are not references."""
    index = subprocess.run(["git", "ls-files", "-z"], cwd=root, capture_output=True, text=True)
    assert index.returncode == 0, (
        f"The citation corpus is the git index, and {root} has none readable: {index.stderr.strip()}"
    )
    return index.stdout.split("\0")


def _design_section(name: str) -> str:
    sections = re.findall(
        r"^## Design rules\n(.*?)(?=^## |\Z)", (ROOT / name).read_text(), re.M | re.S
    )
    assert len(sections) == 1, f"{name} must declare exactly one Design rules section"
    return sections[0].strip()


def test_design_rules_are_the_complete_ordered_projection() -> None:
    section = _design_section(AGENTS)
    declaration = section.splitlines()[0]
    paths = re.findall(r"`([^`]+)`|\[[^\]]*\]\(([^)]+)\)", declaration)
    assert [code or link for code, link in paths] == [RECORD], (
        f"The Design rules section's first line must name only {RECORD}: {declaration}"
    )
    expected = _projection((ROOT / RECORD).read_text())
    assert expected, f"{RECORD} must declare repo-wide rules"
    assert section == declaration + "\n\n" + "\n".join(expected) + "\n\n" + CLOSING, (
        f"{AGENTS} Design rules must be the record's scope: repo heads in record order, "
        "then the closing sentence"
    )


def test_record_entries_have_rules_and_existing_bindings() -> None:
    entries = _entries((ROOT / RECORD).read_text())
    assert entries, f"{RECORD} must contain design entries"
    titles: set[str] = set()
    superseded: list[str] = []
    for entry in entries:
        head = entry[0]
        assert all(not line.strip() or line.startswith("  ") for line in entry[1:]), (
            f"Detail lines must be indented two spaces: {head}"
        )
        binding_lines = [line for line in entry if re.search(r"\bbinds:", line)]
        assert binding_lines == [entry[-1]], (
            f"The binds line must be the entry's only and last: {head}"
        )
        assert re.match(r"^  (?:scope: repo\. )?binds:", entry[-1]), (
            f"The last line must be '  [scope: repo. ]binds: ...': {head}"
        )
        assert not _scope_off_binds_line(entry), (
            f"'scope: repo' may appear only on the binds line: {head}"
        )
        assert len(head.encode()) <= HEAD_BUDGET_BYTES, (
            f"Head line over {HEAD_BUDGET_BYTES} bytes: {head}"
        )
        if _superseded(entry):
            assert entry[-1] == "  binds: none", f"A superseded entry binds none: {head}"
            target = re.search(r"\*Superseded by\* \*\*(.+?)\.\*\*", "\n".join(entry))
            assert target, (
                f"A superseded entry names its successor as *Superseded by* **Title.**: {head}"
            )
            superseded.append(target[1])
            continue
        match = ENTRY.fullmatch(head)
        assert match, f"A live head reads '- **Title.** rule, because reason.': {head}"
        title, rule, _reason = match.groups()
        assert title not in titles, f"Duplicate live title: {title}"
        titles.add(title)
        assert len(rule.encode()) <= RULE_BUDGET_BYTES, (
            f"{title}: rule (head text before ', because') over {RULE_BUDGET_BYTES} bytes"
        )
        assert not rule.endswith("."), f"{title}: the projection adds the sentence's period"
        bindings = re.findall(r"`([^`]+)`", entry[-1])
        assert bindings, f"{title}: live entries require bound paths"
        assert len(bindings) == len(set(bindings)), f"{title}: duplicate bindings"
        for binding in bindings:
            assert _in_repo_binding(binding), (
                f"{title}: binding {binding} must be repo-relative with no empty, '.' or '..' part"
            )
            target_path = ROOT / binding
            assert target_path.exists(), f"{title}: bound path {binding} does not exist"
            assert target_path.is_dir() == binding.endswith("/"), (
                f"{title}: bound path {binding} must end with '/' exactly when it is a directory"
            )
    assert set(superseded) <= titles, f"Unknown supersession targets: {set(superseded) - titles}"


def test_record_relative_links_resolve() -> None:
    source = ROOT / RECORD
    for href in re.findall(r"\]\(([^\s)]+)\)", source.read_text()):
        link = urlsplit(href)
        if link.scheme or link.netloc:
            continue
        destination = source.parent / link.path if link.path else source
        assert destination.is_file(), f"{RECORD}: broken link {href}"
        if link.fragment:
            assert link.fragment in _heading_slugs(destination.read_text()), (
                f"{RECORD}: link {href} names no heading of {destination.name}"
            )


def test_explicit_guidance_citations_resolve() -> None:
    texts = {name: (ROOT / name).read_text() for name in GUIDES}
    titles = {name: set(_headings(text)) for name, text in texts.items()}
    titles[RECORD] |= {
        match[1]
        for entry in _entries(texts[RECORD])
        if not _superseded(entry) and (match := ENTRY.fullmatch(entry[0]))
    }
    fragments = {name: _heading_slugs(text) for name, text in texts.items()}
    corpus = [
        ROOT / name
        for name in _tracked(ROOT)
        if Path(name).suffix in CORPUS_SUFFIXES and name != "tests/test_design_rules.py"
    ]
    assert ROOT / "README.md" in corpus, "The citation corpus must come from this checkout's index"
    for path in corpus:
        text = path.read_text()
        for name, fragment in _link_citations(path.relative_to(ROOT).as_posix(), text):
            assert fragment in fragments[name], (
                f"{path.relative_to(ROOT)}: link to {name}#{fragment} names no heading"
            )
        for name, title in _citations(text):
            assert title in titles[name], (
                f"{path.relative_to(ROOT)}: cites {name} {title!r}, which is no "
                + ("heading" if name == AGENTS else "live entry or heading")
            )


@pytest.mark.parametrize("fence", ["```", "~~~~"])
def test_entry_boundaries_ignore_fenced_examples(fence: str) -> None:
    text = (
        "# Record\n\n- **First.** A rule, because a reason.\n\n"
        f"  {fence}\n{fence}python\n- **Example.** Not a rule.\n# Not a heading\n  {fence}\n\n"
        "  binds: `src/`\n\nOutside the entry.\n\n"
        "- **Second.** Another rule, because a reason.\n  binds: `tests/`\n"
    )
    first, second = _entries(text)
    assert first[-1] == "  binds: `src/`"
    assert "- **Example.** Not a rule." in first
    assert second[-1] == "  binds: `tests/`"
    assert all("Outside the entry." not in entry for entry in (first, second))
    assert _headings(text) == ["Record"]


@pytest.mark.parametrize(
    ("text", "kept"),
    [
        ("\n```python\nx = 1\n```\n", []),
        ("  ```text\n\nunindented, still fenced\n  ```\n", ["  ```text"]),
    ],
)
def test_entry_boundaries_end_at_unindented_lines_inside_fences(text: str, kept: list[str]) -> None:
    head = "- **First.** A rule, because a reason."
    assert _entries(f"{head}\n{text}  binds: `src/`\n") == [[head, *kept]]


def test_projection_reads_scope_from_the_binds_line() -> None:
    record = (
        "- **Local.** A rule, because a reason.\n"
        "  Detail that stays with the bound paths.\n"
        "  binds: `src/`\n\n"
        "- **Wide.** A rule, because a reason.\n"
        "  scope: repo. binds: `src/`\n"
    )
    assert _projection(record) == ["- **Wide.** A rule."]


def test_scope_marker_off_the_binds_line_is_rejected() -> None:
    local, wide = _entries(
        "- **Local.** A rule, because a reason.\n"
        "  Unlike a scope: repo entry, this binds one tree.\n"
        "  binds: `src/`\n\n"
        "- **Wide.** A rule, because a reason.\n"
        "  scope: repo. binds: `src/`\n"
    )
    assert _scope_off_binds_line(local)
    assert not _scope_off_binds_line(wide)


def test_corpus_without_a_git_index_fails_naming_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("GIT_CEILING_DIRECTORIES", str(tmp_path.parent))
    with pytest.raises(AssertionError, match="The citation corpus is the git index"):
        _tracked(tmp_path)


@pytest.mark.parametrize(
    ("text", "citation"),
    [
        (
            '    scope, docs/design_record.md "Two\n    checkpoint verbs").',
            ("docs/design_record.md", "Two checkpoint verbs"),
        ),
        (
            '# see docs/design_record.md\n# ("Exploration (intrinsic reward)") for',
            ("docs/design_record.md", "Exploration (intrinsic reward)"),
        ),
        (
            "See `docs/design_record.md`, *Runtime dims are ??? at the\n  config top level*.",
            ("docs/design_record.md", "Runtime dims are ??? at the config top level"),
        ),
        (
            'the "Config defaults have one\n  source" entry in docs/design_record.md.',
            ("docs/design_record.md", "Config defaults have one source"),
        ),
        ("(AGENTS.md *What NOT to do* records", ("AGENTS.md", "What NOT to do")),
    ],
)
def test_citations_survive_wrapping_and_title_order(text: str, citation: tuple[str, str]) -> None:
    assert _citations(text) == [citation]


def test_citations_ignore_file_name_strings_in_code() -> None:
    code = '(ROOT / "docs/design_record.md").read_text(), "AGENTS.md", "x"\n'
    code += 'f"Move detail into docs/design_record.md " "and keep it"'
    assert _citations(code) == []


def test_citations_skip_a_nested_guide() -> None:
    text = 'See src/neural_blocks/AGENTS.md "Blocks" and the *Blocks* section of\n'
    text += "src/neural_blocks/AGENTS.md; also neural_blocks/docs/design_record.md *Losses*."
    assert _citations(text) == []


@pytest.mark.parametrize(
    ("citing", "text", "links"),
    [
        ("docs/neural_blocks.md", "[Blocks](../src/neural_blocks/AGENTS.md#blocks)", []),
        ("README.md", "[Blocks](src/neural_blocks/AGENTS.md#blocks)", []),
        (
            "docs/neural_blocks.md",
            "[Rules](../AGENTS.md#design-rules)",
            [("AGENTS.md", "design-rules")],
        ),
        ("docs/x.md", "[Entry](design_record.md#core)", [("docs/design_record.md", "core")]),
        ("README.md", "[Entry](docs/design_record.md#core)", [("docs/design_record.md", "core")]),
    ],
)
def test_link_citations_resolve_from_the_citing_file(
    citing: str, text: str, links: list[tuple[str, str]]
) -> None:
    assert _link_citations(citing, text) == links


@pytest.mark.parametrize(
    "binding",
    [
        "./src/dex_rl/core/buffer.py",
        "src//dex_rl/",
        "src/dex_rl//",
        "/src/",
        "src/../tests/",
        "src\\dex_rl/",
        "",
    ],
)
def test_bindings_the_ci_reader_refuses_are_rejected(binding: str) -> None:
    assert not _in_repo_binding(binding)


@pytest.mark.parametrize("binding", ["src/dex_rl/core/buffer.py", "src/dex_rl/"])
def test_canonical_bindings_are_accepted(binding: str) -> None:
    assert _in_repo_binding(binding)


def test_heading_slugs_suffix_repeated_headings() -> None:
    text = "# Notes\n\n## Execution: eager, compiled\n\n## Notes\n"
    assert _heading_slugs(text) == {"notes", "execution-eager-compiled", "notes-1"}
