"""Stage 1 - Load the service manual PDF into clean, whole procedures.

What this module does, in order:
    1. visual_rows()   Rebuild each VISUAL line of a page from text coordinates.
                       (PyMuPDF returns text in drawing order, not reading order;
                       grouping by height also re-joins table cells into rows.)
    2. read_page()     Pull metadata out of the header/footer rows, then delete
                       those rows and the watermark - only real content survives.
    3. load_procedures() Stitch pages back into the 177 procedures they came from,
                       using the "Page X sur Y" footer. Every line keeps its page
                       number so later answers can cite their source page.

Output (one JSON object per line in data/processed/procedures.jsonl):
    {"proc_id": "SE241A04", "section": "204-01A", "proc_type": "REMOVAL AND INSTALLATION",
     "title": "Ball Joint — Lower", "pages": [27, 28, 29],
     "lines": [{"text": "1. | Remove the wheel knuckle. ...", "page": 27}, ...]}
"""

from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path

import pymupdf

# ---------------------------------------------------------------------------
# Patterns (all found with scripts/explore_pdf.py - see docs/ARCHITECTURE.md)
# ---------------------------------------------------------------------------
# Rows that are pure page furniture. If ANY cell in a row matches one of these,
# the whole row is metadata, not content, and gets dropped.
PAGE_FOOTER_RE = re.compile(r"^Page (\d+) sur (\d+)$")                  # "Page 2 sur 3" (French "of")
SECTION_RE = re.compile(r"^SECTION (\d{3}-\d{2}[A-Z]?): (.+)$")          # first page of a procedure only
REVISION_RE = re.compile(r"^Procedure revision date: (.+)$")            # same row as the procedure type
FILE_URL_RE = re.compile(r"^file:///.*file=([A-Z0-9]+)\.HTM", re.I)     # browser print footer, has the file id

ROW_KILLERS = (PAGE_FOOTER_RE, SECTION_RE, REVISION_RE, FILE_URL_RE)

# Single cells that are noise wherever they appear (watermark, print date, title).
NOISE_CELLS = re.compile(r"^(repair4less|2014 F-150 Workshop Manual|\d{4}-\d{2}-\d{2})$")

CELL_SEP = " | "  # how cells on the same visual row are joined


# ---------------------------------------------------------------------------
# Data model
# ---------------------------------------------------------------------------
@dataclass
class Line:
    text: str
    page: int                       # 1-based page number in the PDF, used for citations
    y: float | None = None          # vertical position on the page (points from the top)
    xs: list[float] | None = None   # left x of each " | " cell - lets the chunker rebuild
                                    # table columns whose text wraps over several lines


@dataclass
class Procedure:
    proc_id: str
    section: str = ""
    section_title: str = ""
    proc_type: str = ""
    title: str = ""
    revision_date: str = ""
    pages: list[int] = field(default_factory=list)
    lines: list[Line] = field(default_factory=list)


@dataclass
class PageInfo:
    """Everything read_page() learns about one page."""
    page: int
    page_in_proc: int = 0      # X in "Page X sur Y"
    file_id: str = ""
    section: str = ""
    section_title: str = ""
    proc_type: str = ""
    revision_date: str = ""
    content: list[str] = field(default_factory=list)
    geometry: list[tuple[float, list[float]]] = field(default_factory=list)  # (y, cell xs) per content row


# ---------------------------------------------------------------------------
# Step 1: rebuild visual rows from coordinates
# ---------------------------------------------------------------------------
def visual_rows_geo(page: pymupdf.Page, y_tolerance: float = 3.0) -> list[tuple[float, list[tuple[float, str]]]]:
    """Return the page as rows of cells WITH coordinates: [(y, [(x, text), ...]), ...].

    Every text line PyMuPDF finds has a bounding box (x0, y0, x1, y1). Lines whose
    vertical centres are within `y_tolerance` points of each other sit on the same
    visual row - e.g. the cells "Shock absorber lower nuts", "90", "66", "—" of one
    table row, or the step marker "1." and its text.
    """
    pieces = []  # (y_centre, x_left, text)
    for block in page.get_text("dict")["blocks"]:
        for line in block.get("lines", []):  # image blocks have no "lines"
            text = "".join(span["text"] for span in line["spans"]).strip()
            if text:
                x0, y0, _, y1 = line["bbox"]
                pieces.append(((y0 + y1) / 2, x0, text))

    pieces.sort()  # by y first, then x
    rows: list[tuple[float, list[tuple[float, str]]]] = []
    for y, x, text in pieces:
        if rows and abs(rows[-1][0] - y) <= y_tolerance:
            rows[-1][1].append((x, text))           # same row: add a cell
        else:
            rows.append((y, [(x, text)]))           # new row
    return [(y, sorted(cells)) for y, cells in rows]


def visual_rows(page: pymupdf.Page) -> list[list[str]]:
    """Same rows, text only: [["Shock absorber lower nuts", "90", "66", "—"], ...]."""
    return [[text for _, text in cells] for _, cells in visual_rows_geo(page)]


# ---------------------------------------------------------------------------
# Step 2: read metadata, then remove page furniture
# ---------------------------------------------------------------------------
def read_page(rows: list[list[str]], page_number: int,
              geometry: list[tuple[float, list[float]]] | None = None) -> PageInfo:
    """Extract header/footer metadata and keep only content rows.

    geometry (optional): (y, [x of each cell]) for each row, kept for content rows.
    """
    info = PageInfo(page=page_number)

    for row_index, cells in enumerate(rows):
        is_furniture = False
        for i, cell in enumerate(cells):
            if m := PAGE_FOOTER_RE.match(cell):
                info.page_in_proc = int(m.group(1))
                is_furniture = True
            elif m := SECTION_RE.match(cell):
                info.section, info.section_title = m.group(1), m.group(2).strip()
                is_furniture = True
            elif m := REVISION_RE.match(cell):
                info.revision_date = m.group(1).strip()
                # The procedure type is the other cell on this row, e.g. "SPECIFICATIONS".
                others = [c for j, c in enumerate(cells) if j != i]
                info.proc_type = " ".join(others).strip()
                is_furniture = True
            elif m := FILE_URL_RE.match(cell):
                info.file_id = m.group(1).upper()
                is_furniture = True
        if is_furniture:
            continue

        keep = [i for i, c in enumerate(cells) if not NOISE_CELLS.match(c)]
        if keep:
            info.content.append(CELL_SEP.join(cells[i] for i in keep))
            if geometry:
                y, xs = geometry[row_index]
                info.geometry.append((y, [xs[i] for i in keep]))
    return info


# ---------------------------------------------------------------------------
# Step 3: stitch pages into procedures
# ---------------------------------------------------------------------------
def load_procedures(pdf_path: Path) -> list[Procedure]:
    """Read the whole PDF and return one Procedure per 'Page 1 sur N' start."""
    doc = pymupdf.open(pdf_path)
    procedures: list[Procedure] = []
    seen_ids: dict[str, int] = {}

    for index, page in enumerate(doc):
        rows_geo = visual_rows_geo(page)
        rows = [[text for _, text in cells] for _, cells in rows_geo]
        geometry = [(round(y, 1), [round(x, 1) for x, _ in cells]) for y, cells in rows_geo]
        info = read_page(rows, page_number=index + 1, geometry=geometry)

        if info.page_in_proc == 1 or not procedures:  # a new procedure starts here
            proc_id = info.file_id or f"P{index + 1:04d}"
            # One HTML file was printed twice in this PDF -> make ids unique.
            seen_ids[proc_id] = seen_ids.get(proc_id, 0) + 1
            if seen_ids[proc_id] > 1:
                proc_id = f"{proc_id}-{seen_ids[proc_id]}"
            procedures.append(Procedure(
                proc_id=proc_id,
                section=info.section,
                section_title=info.section_title,
                proc_type=info.proc_type,
                revision_date=info.revision_date,
                # The first content row on a procedure's first page is its title.
                title=info.content[0] if info.content else "",
            ))

        current = procedures[-1]
        current.pages.append(info.page)
        current.lines.extend(Line(text, info.page, y, xs)
                             for text, (y, xs) in zip(info.content, info.geometry))

    return procedures


def remove_duplicates(procedures: list[Procedure]) -> tuple[list[Procedure], list[Procedure]]:
    """Drop procedures that are exact copies of an earlier one.

    The PDF contains one HTML procedure printed twice (SE241B12, pages 63-72 and
    84-93). Indexing both would make every related query return the same chunk
    twice, wasting retrieval slots. Returns (kept, removed) so the caller can log it.

    The fingerprint includes the SECTION: short pages like "Front Suspension -
    Refer to Section 204-00" have identical text in the RWD and 4WD sections,
    but they are different entries and must both be kept.
    """
    seen: set[tuple] = set()
    kept, removed = [], []
    for proc in procedures:
        fingerprint = (proc.section, proc.title, tuple(line.text for line in proc.lines))
        if fingerprint in seen:
            removed.append(proc)
        else:
            seen.add(fingerprint)
            kept.append(proc)
    return kept, removed


def save_jsonl(procedures: list[Procedure], path: Path) -> None:
    """Write one JSON object per line - easy to stream, diff and inspect."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for proc in procedures:
            f.write(json.dumps(asdict(proc), ensure_ascii=False) + "\n")


def load_jsonl(path: Path) -> list[Procedure]:
    """Read procedures back (used by the chunker in Session 3)."""
    procedures = []
    with path.open(encoding="utf-8") as f:
        for raw in f:
            d = json.loads(raw)
            d["lines"] = [Line(**ln) for ln in d["lines"]]
            procedures.append(Procedure(**d))
    return procedures
