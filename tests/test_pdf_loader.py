"""Tests for stage 1 (pdf_loader). Run from the project root:  pytest -v

Unit tests use small hand-made rows, so they run in milliseconds and pin down
exactly one behaviour each. The last test runs on the real PDF (skipped if absent).
"""

import pytest

from specx.config import MANUAL_PDF
from specx.pdf_loader import Line, Procedure, load_procedures, read_page, remove_duplicates

# A first page of a procedure, as visual_rows() returns it (rows of cells).
FIRST_PAGE = [
    ["2014 F-150 Workshop Manual", "Page 1 sur 3"],
    ["SECTION 204-01A: Front Suspension — Rear Wheel Drive (RWD)", "2014 F-150 Workshop Manual"],
    ["REMOVAL AND INSTALLATION", "Procedure revision date: 10/25/2013"],
    ["Ball Joint — Lower"],
    ["1.", "Remove the wheel knuckle."],
    ["repair4less"],
    ["2."],
    ["file:///C:/TSO/tsocache/VDTOM2_10764/SE2~us~en~file=SE241A04.HTM~gen~ref.H...", "2014-03-01"],
]


def test_metadata_is_read_from_header_and_footer():
    info = read_page(FIRST_PAGE, page_number=27)
    assert info.page_in_proc == 1
    assert info.section == "204-01A"
    assert info.section_title == "Front Suspension — Rear Wheel Drive (RWD)"
    assert info.proc_type == "REMOVAL AND INSTALLATION"
    assert info.revision_date == "10/25/2013"
    assert info.file_id == "SE241A04"


def test_furniture_and_watermark_removed_but_step_numbers_kept():
    info = read_page(FIRST_PAGE, page_number=27)
    # Header/footer rows and the watermark are gone; "2." survives even though it
    # is a short, very frequent line - it is structure, not noise.
    assert info.content == ["Ball Joint — Lower", "1. | Remove the wheel knuckle.", "2."]


def test_watermark_cell_removed_from_a_content_row():
    info = read_page([["Shock rod nut", "repair4less", "55"]], page_number=1)
    assert info.content == ["Shock rod nut | 55"]


def test_duplicates_removed_only_within_same_section():
    lines = [Line("Refer to Section 204-00 .", 1)]
    rwd = Procedure("A03", section="204-01A", title="Front Suspension", lines=lines)
    four_wd = Procedure("B03", section="204-01B", title="Front Suspension", lines=lines)
    reprint = Procedure("A03-2", section="204-01A", title="Front Suspension", lines=lines)

    kept, removed = remove_duplicates([rwd, four_wd, reprint])

    assert [p.proc_id for p in kept] == ["A03", "B03"]   # same text, different section: keep
    assert [p.proc_id for p in removed] == ["A03-2"]     # exact reprint: drop


@pytest.mark.skipif(not MANUAL_PDF.exists(), reason="manual PDF not in data/raw/")
def test_real_manual_loads_completely():
    procedures = load_procedures(MANUAL_PDF)
    kept, removed = remove_duplicates(procedures)

    assert len(procedures) == 177
    assert sum(len(p.pages) for p in procedures) == 852
    assert [p.proc_id for p in removed] == ["SE241B12-2"]
    assert all(p.section and p.proc_type for p in kept)
    assert not any("repair4less" in ln.text for p in kept for ln in p.lines)
