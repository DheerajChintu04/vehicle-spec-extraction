"""Session 1 - Explore the service manual BEFORE designing the pipeline.

Run from the project root:
    python scripts/explore_pdf.py

Questions this script answers (each one drives a design decision later):
    1. Is the text extractable, or do we need OCR?          -> Session 2
    2. What repeated noise (headers/footers) must be removed? -> Session 2
    3. How is the manual organised (sections, procedures)?    -> Session 3 chunking
    4. What do the spec tables look like as raw text?         -> Session 3 table handling
"""

from collections import Counter
import re

import pymupdf  # PyMuPDF; the old name for the same library is "fitz"

from specx.config import MANUAL_PDF

# Regex patterns for the structure we saw in the manual.
# r"..." = raw string, so backslashes are passed to the regex engine untouched.
SECTION_RE = re.compile(r"SECTION (\d{3}-\d{2}[A-Z]?): (.+)")  # e.g. "SECTION 206-03: Front Disc Brake"
PAGE_FOOTER_RE = re.compile(r"Page (\d+) sur (\d+)")             # "Page 1 sur 3" (French "of")
TORQUE_UNIT_RE = re.compile(r"\b(Nm|N·m|lb-ft|lb-in)\b")
MANUAL_TITLE = "2014 F-150 Workshop Manual"


def header(title: str) -> None:
    print("\n" + "=" * 70)
    print(title)
    print("=" * 70)


def main() -> None:
    doc = pymupdf.open(MANUAL_PDF)
    pages = [page.get_text() for page in doc]  # one string per page

    # ------------------------------------------------------------------ 1
    header("1. BASIC STATS - is there real text, or do we need OCR?")
    lengths = [len(t) for t in pages]
    near_empty = [i + 1 for i, n in enumerate(lengths) if n < 50]
    print(f"Pages:              {len(pages)}")
    print(f"Total characters:   {sum(lengths):,}")
    print(f"Avg chars / page:   {sum(lengths) // len(pages):,}")
    print(f"Near-empty pages:   {len(near_empty)}  {near_empty[:10]}")
    print("-> If near-empty is ~0, the PDF has a text layer and OCR is NOT needed.")

    # ------------------------------------------------------------------ 2
    header("2. REPEATED LINES - candidates for noise removal")
    # A line that appears on a large share of pages is almost certainly a
    # header/footer/watermark, not real content.
    line_counts = Counter()
    for text in pages:
        unique_lines = {ln.strip() for ln in text.splitlines() if ln.strip()}
        line_counts.update(unique_lines)  # count each line once per page
    threshold = 0.15 * len(pages)
    for line, n in line_counts.most_common(15):
        if n >= threshold:
            print(f"{n:4d} pages | {line[:80]}")
    footers = sum(1 for t in pages if PAGE_FOOTER_RE.search(t))
    print(f"\nPages with a 'Page X sur Y' footer: {footers}")

    # ------------------------------------------------------------------ 3
    header("3. STRUCTURE - sections and procedure types")
    sections = {}  # code -> (title, first page)
    for i, text in enumerate(pages):
        for m in SECTION_RE.finditer(text):
            sections.setdefault(m.group(1), (m.group(2).strip(), i + 1))
    print(f"{len(sections)} sections found:")
    for code, (title, first_page) in sections.items():
        print(f"  p.{first_page:<4} {code:<8} {title}")

    # The line right after the manual title tells us the procedure TYPE.
    proc_types = Counter()
    for text in pages:
        lines = [ln.strip() for ln in text.splitlines()]
        for j, ln in enumerate(lines[:-1]):
            if ln == MANUAL_TITLE and lines[j + 1] and not lines[j + 1][0].isdigit():
                proc_types[lines[j + 1]] += 1
    print(f"\n{sum(proc_types.values())} procedures, by type:")
    for kind, n in proc_types.most_common():
        print(f"  {n:4d}  {kind}")

    # ------------------------------------------------------------------ 4
    header("4. WHERE DO SPECS LIVE?")
    spec_pages = [i + 1 for i, t in enumerate(pages)
                  if "Torque Specifications" in t or "SPECIFICATIONS" in t]
    unit_pages = [i + 1 for i, t in enumerate(pages) if TORQUE_UNIT_RE.search(t)]
    print(f"Pages with a spec TABLE:          {len(spec_pages)}  e.g. {spec_pages[:8]}")
    print(f"Pages mentioning Nm/lb-ft at all: {len(unit_pages)}")
    print("-> Specs are ALSO inside procedure steps (e.g. 'Tighten to 90 Nm (66 lb-ft).'),")
    print("   so we can't only index the spec tables.")

    # ------------------------------------------------------------------ 5
    header("5. RAW SPEC TABLE - how a table looks to the computer")
    first_spec = spec_pages[0] - 1
    raw = pages[first_spec]
    start = raw.find("Description")
    print(f"(page {first_spec + 1}, first 25 lines after 'Description', repr() shows hidden chars)\n")
    for ln in raw[start:].splitlines()[:25]:
        print("   ", repr(ln))
    print("\n-> Each table row is split across several lines. The '—' means 'no")
    print("   value in this column'. Session 3 rebuilds these rows properly.")


if __name__ == "__main__":
    main()
