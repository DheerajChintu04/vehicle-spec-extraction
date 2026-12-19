"""Stage 2 - Split procedures into chunks: the units we embed, search and cite.

A chunk must be:
    * SMALL enough that retrieval is precise (one torque row, a few steps),
    * COMPLETE enough to be understood alone - so every chunk starts with a
      context prefix: [section | procedure title | phase].

Four kinds of chunk, because the manual has four kinds of text:
    torque_row  One row of a "Torque Specifications" table, parsed by CODE into
                structured values: {"Nm": "90", "lb-ft": "66", "lb-in": None}.
    table       A whole "Material" / "General Specifications" table. Their cells wrap
                over several lines, so parsing by code is unreliable - the LLM reads them.
    steps       A group of numbered procedure steps (keeps "Tighten to 90 Nm" together
                with the steps around it, which often name the part).
    text        Descriptions, diagnosis text - anything without step numbers.
"""

from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path

from specx.pdf_loader import Line, Procedure

MAX_CHARS = 900        # body size cap. bge-small reads 512 tokens (~2,000 chars): plenty of margin
OVERLAP_CHARS = 250    # how much of the previous chunk's tail is repeated at the next chunk's start

# --- patterns (found by inspecting data/processed/procedures.jsonl) ---------------
TORQUE_HEADER_RE = re.compile(r"^Description \| ((?:Nm|lb-ft|lb-in)(?: (?:Nm|lb-ft|lb-in))*)$")
ITEM_HEADER_RE = re.compile(r"^Item \| Specification")
VALUE_TOKEN_RE = re.compile(r"^(—|\d+(?:\.\d+)?)$")      # "90", "2.2", or "—" (empty cell)
FOOTNOTE_RE = re.compile(r"^([a-z]) (.+)$")              # "a Refer to the procedure in this section."
STEP_START_RE = re.compile(r"^\d+\.( \||$)")             # "3. | Remove the bolt." or a bare "3."
BULLET_RE = re.compile(r"^z (?=\S)")                     # "z Tighten to..." - a bullet glyph read as "z"

PHASES = {
    "Removal", "Installation", "Removal and Installation", "Disassembly", "Assembly",
    "Inspection and Verification", "Symptom Chart", "Pinpoint Tests",
    "Normal Operation", "Principles of Operation",
}


@dataclass
class Chunk:
    chunk_id: str
    proc_id: str
    kind: str                     # torque_row | table | steps | text
    text: str                     # context prefix + body: this is what gets embedded
    section: str
    section_title: str
    proc_type: str
    title: str
    phase: str = ""
    pages: list[int] = field(default_factory=list)
    values: dict | None = None    # torque_row only: {"Nm": "90", "lb-ft": "66", "lb-in": None}
    component: str = ""           # torque_row only: the row's description


# ---------------------------------------------------------------------------
# "Item | Specification | ..." tables: rebuild wrapped cells from coordinates
# ---------------------------------------------------------------------------
ITEM_TABLE_RE = re.compile(r"^Item \| ")
SAME_ITEM_GAP = 12.5   # measured over all 126 Item tables: wrapped lines are 10-12 pt apart,
TABLE_END_GAP = 20.0   # new items 15-18 pt, and the text after a table starts >= 20 pt below


def _join(fragments: list[str]) -> str:
    """Join wrapped fragments: 'WSS-M6C65-' + 'A1' -> 'WSS-M6C65-A1', but 'Fluid -' + 'Heavy' keeps the space."""
    out = ""
    for f in fragments:
        if out and out.endswith("-") and not out.endswith(" -"):
            out += f
        else:
            out = f"{out} {f}".strip()
    return out


def rebuild_item_tables(lines: list[Line]) -> list[Line]:
    """Rebuild 'Item | Specification | Fill Capacity' tables whose cells wrap over lines.

    The PDF prints a cell like "Motorcraft® SAE 75W-140 Synthetic Rear Axle Lubricant" over
    3 lines, and the columns interleave line by line. Using each fragment's x (which
    column) and y (gap to the line above), we put it back together as ONE line per item:
        "Item: Motorcraft® SAE 75W-140 Synthetic Rear Axle Lubricant | Specification: WSL-M2C192-A
         and GL-5 | Fill Capacity: 2.84L (6.0 pt) (to the bottom of the filler hole)"
    Lines without coordinates (e.g. in tests) pass through unchanged.
    """
    out: list[Line] = []
    i = 0
    while i < len(lines):
        header = lines[i]
        if not (ITEM_TABLE_RE.match(header.text) and header.xs and header.y is not None
                and len(header.xs) == len(header.text.split(" | "))):
            out.append(header)
            i += 1
            continue

        names = header.text.split(" | ")
        bounds = [(a + b) / 2 for a, b in zip(header.xs, header.xs[1:])]   # column borders
        items: list[dict] = []
        prev, j = header, i + 1
        while j < len(lines):
            ln = lines[j]
            if ln.xs is None or ln.y is None or ITEM_TABLE_RE.match(ln.text) or TORQUE_HEADER_RE.match(ln.text):
                break
            same_page = ln.page == prev.page
            gap = ln.y - prev.y if same_page else 0.0
            if same_page and gap >= TABLE_END_GAP:
                break                                            # the table has ended
            cells = ln.text.split(" | ")
            if len(cells) != len(ln.xs):
                break                                            # geometry doesn't match: stop safely
            if not items and prev is header and gap <= SAME_ITEM_GAP:
                for x, text in zip(ln.xs, cells):                # header wraps: "Fill" / "Capacity"
                    col = sum(1 for b in bounds if x > b)
                    names[col] = f"{names[col]} {text}"
                prev, j = ln, j + 1
                continue
            if not items or not same_page or gap > SAME_ITEM_GAP:
                items.append({"cols": [[] for _ in names], "page": ln.page})
            for x, text in zip(ln.xs, cells):
                items[-1]["cols"][sum(1 for b in bounds if x > b)].append(text)
            prev, j = ln, j + 1

        out.append(Line(" | ".join(names), header.page))
        for item in items:
            text = " | ".join(f"{name}: {_join(frags)}" for name, frags in zip(names, item["cols"]) if frags)
            out.append(Line(text, item["page"]))
        i = j
    return out


def clean(text: str) -> str:
    """Turn the 'z' bullet glyph into a real bullet."""
    return BULLET_RE.sub("• ", text)


def prefix(proc: Procedure, heading: str) -> str:
    """Context every chunk carries, e.g. [204-01A Front Suspension — RWD | Lower Arm | Installation].

    SPECIFICATIONS procedures have no real title (their first line is just the first
    table's name, e.g. "Material"), so their chunks use [section | table name] only.
    """
    parts = [f"{proc.section} {proc.section_title}"]
    is_spec = proc.proc_type == "SPECIFICATIONS"
    if not is_spec:
        parts.append(proc.title)
    if heading and (is_spec or heading != proc.title):
        parts.append(heading)
    return "[" + " | ".join(parts) + "] "


# ---------------------------------------------------------------------------
# Torque rows: parsed by code
# ---------------------------------------------------------------------------
def parse_torque_row(text: str, columns: list[str]) -> tuple[str, dict, bool] | None:
    """'Shock absorber lower nuts | 90 | 66 | —'  ->  ('Shock absorber lower nuts', {...}, False)

    Reads value tokens from the RIGHT, because cells sometimes merge ('350 258' or
    '...bracket bolt 12'): whatever is left after taking len(columns) values is the
    description. Returns None if the line doesn't end in enough values (a wrapped
    description line - the caller joins it with the next line).
    """
    tokens = text.replace("|", " ").split()
    values: list[str] = []
    while tokens and len(values) < len(columns) and VALUE_TOKEN_RE.match(tokens[-1]):
        values.insert(0, tokens.pop())
    if len(values) < len(columns) or not tokens:
        return None
    footnote = len(tokens) > 1 and tokens[-1] in {"a", "b", "c"}   # "Differential ring gear bolts a"
    if footnote:
        tokens.pop()
    as_dict = {col: (None if v == "—" else v) for col, v in zip(columns, values)}
    return " ".join(tokens), as_dict, footnote


def torque_sentence(component: str, values: dict, footnote_text: str) -> str:
    present = [f"{v} {unit}" for unit, v in values.items() if v]
    if present:
        return f"{component}: " + ", ".join(present)
    return f"{component}: torque given in the procedure ({footnote_text or 'see procedure'})"


# ---------------------------------------------------------------------------
# Spec procedures: split into tables
# ---------------------------------------------------------------------------
def split_tables(lines: list[Line]) -> list[tuple[str, list[Line]]]:
    """Split a SPECIFICATIONS procedure into (table title, lines) blocks.

    A table starts where a header row ('Description | Nm...' or 'Item | Specification')
    appears; the line just before the header is the table's title.
    """
    starts = [i - 1 for i, ln in enumerate(lines)
              if i > 0 and (TORQUE_HEADER_RE.match(ln.text) or ITEM_HEADER_RE.match(ln.text))]
    if not starts:
        return [("", lines)]
    blocks = []
    if starts[0] > 0:
        blocks.append(("", lines[: starts[0]]))
    for a, b in zip(starts, starts[1:] + [len(lines)]):
        blocks.append((lines[a].text, lines[a + 1: b]))
    return blocks


def chunk_spec_procedure(proc: Procedure) -> list[Chunk]:
    chunks: list[Chunk] = []

    def new_chunk(kind: str, body: str, heading: str, pages: list[int], **extra) -> None:
        n = sum(1 for c in chunks if c.kind == kind) + 1
        tag = {"torque_row": "r", "table": "t"}.get(kind, "c")
        chunks.append(Chunk(
            chunk_id=f"{proc.proc_id}-{tag}{n:02d}", proc_id=proc.proc_id, kind=kind,
            text=prefix(proc, heading) + body, section=proc.section,
            section_title=proc.section_title, proc_type=proc.proc_type, title=proc.title,
            phase=heading, pages=sorted(set(pages)), **extra))

    for title, block in split_tables(proc.lines):
        if not block:
            continue
        header = TORQUE_HEADER_RE.match(block[0].text)
        if not header:   # Material / General Specifications / other: keep as text block(s)
            for body, pages in pack_units([[ln] for ln in block], keep_first=block[0]):
                new_chunk("table", body, title, pages)
            continue

        columns = header.group(1).split()            # e.g. ["Nm", "lb-ft", "lb-in"]
        rows = block[1:]
        notes = {m.group(1): m.group(2) for ln in rows if (m := FOOTNOTE_RE.match(ln.text))}
        pending: list[Line] = []                       # wrapped description lines waiting for values
        for ln in rows:
            if FOOTNOTE_RE.match(ln.text):
                continue
            joined = " ".join(p.text for p in pending + [ln])
            parsed = parse_torque_row(joined, columns)
            if parsed is None:
                pending.append(ln)
                continue
            component, values, has_note = parsed
            note = next(iter(notes.values()), "") if has_note else ""
            new_chunk("torque_row", torque_sentence(component, values, note), title,
                      [p.page for p in pending + [ln]], values=values, component=component)
            pending = []
        if pending:  # leftovers that never got values: keep them, never silently drop text
            new_chunk("table", " ".join(p.text for p in pending), title, [p.page for p in pending])
    return chunks


# ---------------------------------------------------------------------------
# Other procedures: group steps / paragraphs, split at phase headings
# ---------------------------------------------------------------------------
def to_units(lines: list[Line]) -> list[list[Line]]:
    """Group lines into units: a numbered step plus its continuation lines, or a single line."""
    units: list[list[Line]] = []
    for ln in lines:
        if units and not STEP_START_RE.match(ln.text) and STEP_START_RE.match(units[-1][0].text):
            units[-1].append(ln)          # continuation of the current step
        else:
            units.append([ln])
    return units


def pack_units(units: list[list[Line]], keep_first: Line | None = None):
    """Pack units into bodies of <= MAX_CHARS, repeating the previous tail as overlap.

    keep_first: a line (e.g. a table header) repeated at the top of every piece.
    Yields (body_text, pages).
    """
    def unit_text(u):
        return "\n".join(clean(ln.text) for ln in u)

    head = [keep_first] if keep_first else []
    units = [u for u in units if not (keep_first and u == [keep_first])]
    # A unit bigger than a whole chunk (e.g. a final diagnosis step followed by
    # 500 lines of symptom charts) is broken into single lines so it can be packed.
    units = [piece for u in units
             for piece in ([[ln] for ln in u] if len(unit_text(u)) > MAX_CHARS else [u])]
    current: list[list[Line]] = []
    for u in units:
        size = sum(len(unit_text(x)) for x in current) + len(unit_text(u))
        if current and size > MAX_CHARS:
            yield _emit(head, current, unit_text)
            # overlap: carry the last units (up to OVERLAP_CHARS) into the next chunk
            carry, total = [], 0
            for prev in reversed(current):
                total += len(unit_text(prev))
                if carry and total > OVERLAP_CHARS:
                    break
                carry.insert(0, prev)
            current = carry if total <= MAX_CHARS else []
        current.append(u)
    if current:
        yield _emit(head, current, unit_text)


def _emit(head, units, unit_text):
    body = "\n".join([clean(h.text) for h in head] + [unit_text(u) for u in units])
    pages = [ln.page for u in units for ln in u]
    return body, pages


def chunk_procedure(proc: Procedure) -> list[Chunk]:
    proc = Procedure(**{**proc.__dict__, "lines": rebuild_item_tables(proc.lines)})
    if proc.proc_type == "SPECIFICATIONS":
        return chunk_spec_procedure(proc)

    # Split the procedure at phase headings ("Removal", "Installation", ...).
    sections: list[tuple[str, list[Line]]] = [("", [])]
    for ln in proc.lines[1:] if proc.lines and proc.lines[0].text == proc.title else proc.lines:
        if ln.text in PHASES:
            sections.append((ln.text, []))
        else:
            sections[-1][1].append(ln)

    chunks: list[Chunk] = []
    for phase, lines in sections:
        if not lines:
            continue
        units = to_units(lines)
        kind = "steps" if any(STEP_START_RE.match(u[0].text) for u in units) else "text"
        for body, pages in pack_units(units):
            chunks.append(Chunk(
                chunk_id=f"{proc.proc_id}-c{len(chunks) + 1:02d}", proc_id=proc.proc_id,
                kind=kind, text=prefix(proc, phase) + body, section=proc.section,
                section_title=proc.section_title, proc_type=proc.proc_type,
                title=proc.title, phase=phase, pages=sorted(set(pages))))
    return chunks


def chunk_all(procedures: list[Procedure]) -> list[Chunk]:
    return [c for proc in procedures for c in chunk_procedure(proc)]


def save_chunks(chunks: list[Chunk], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for c in chunks:
            f.write(json.dumps(asdict(c), ensure_ascii=False) + "\n")


def load_chunks(path: Path) -> list[Chunk]:
    with path.open(encoding="utf-8") as f:
        return [Chunk(**json.loads(raw)) for raw in f]
