"""Tests for stage 2 (chunker). Run from the project root:  pytest -v"""

import pytest

from specx.chunker import (MAX_CHARS, chunk_procedure, clean, parse_torque_row)
from specx.config import PROCESSED_DIR
from specx.pdf_loader import Line, Procedure, load_jsonl

COLS = ["Nm", "lb-ft", "lb-in"]


# ---------------- torque row parsing ----------------
def test_normal_row():
    assert parse_torque_row("Shock absorber lower nuts | 90 | 66 | —", COLS) == (
        "Shock absorber lower nuts", {"Nm": "90", "lb-ft": "66", "lb-in": None}, False)


def test_merged_number_cell_is_split():
    # The PDF put Nm and lb-ft in one cell: "350 258"
    _, values, _ = parse_torque_row("Lower arm forward and rearward nuts | 350 258 | —", COLS)
    assert values == {"Nm": "350", "lb-ft": "258", "lb-in": None}


def test_number_merged_into_description():
    component, values, _ = parse_torque_row("Wheel speed sensor harness bracket bolt 12 | — | 106", COLS)
    assert component == "Wheel speed sensor harness bracket bolt"
    assert values == {"Nm": "12", "lb-ft": None, "lb-in": "106"}


def test_number_inside_description_is_kept():
    # Read from the right: only the last 3 tokens are values, "205-135" stays in the name.
    component, values, _ = parse_torque_row("Tool 205-135 nut | 7 | — | 62", COLS)
    assert component == "Tool 205-135 nut"
    assert values["Nm"] == "7"


def test_footnote_marker_detected():
    component, values, footnote = parse_torque_row("Differential ring gear bolts a | — | — | —", COLS)
    assert component == "Differential ring gear bolts"
    assert footnote and not any(values.values())


def test_wrapped_description_line_returns_none():
    assert parse_torque_row("Brake tube/parking brake cable", COLS) is None


# ---------------- chunking ----------------
def make_proc(lines, proc_type="REMOVAL AND INSTALLATION"):
    return Procedure("P1", section="204-01A", section_title="Front Suspension", proc_type=proc_type,
                     title="Lower Arm", lines=[Line(t, 30) for t in lines])


def test_bullet_glyph_cleaned():
    assert clean("z Tighten to 175 Nm (129 lb-ft).") == "• Tighten to 175 Nm (129 lb-ft)."


def test_steps_chunk_has_context_prefix_and_phase():
    proc = make_proc(["Lower Arm", "Installation", "1. | Install the arm.", "z Tighten to 175 Nm (129 lb-ft)."])
    [chunk] = chunk_procedure(proc)
    assert chunk.kind == "steps" and chunk.phase == "Installation"
    assert chunk.text.startswith("[204-01A Front Suspension | Lower Arm | Installation] ")
    assert "• Tighten to 175 Nm" in chunk.text


def test_oversized_step_is_split_and_nothing_is_lost():
    # One final step followed by 300 continuation lines (like the diagnosis symptom charts).
    lines = ["1. | If an obvious cause is found, correct it."] + [f"Symptom line {i} " + "x" * 40 for i in range(300)]
    chunks = chunk_procedure(make_proc(lines, proc_type="DIAGNOSIS AND TESTING"))
    assert len(chunks) > 1
    assert all(len(c.text) < MAX_CHARS + 200 for c in chunks)          # + room for the prefix
    joined = "\n".join(c.text for c in chunks)
    assert all(f"Symptom line {i} " in joined for i in range(300))     # every line survives


def test_spec_table_rows_become_structured_chunks():
    proc = make_proc(["Torque Specifications", "Description | Nm lb-ft lb-in",
                      "Filler plug | 52 | 38 | —", "Axle vent | 18 | — | 159"], proc_type="SPECIFICATIONS")
    rows = [c for c in chunk_procedure(proc) if c.kind == "torque_row"]
    assert [c.component for c in rows] == ["Filler plug", "Axle vent"]
    assert rows[0].text.endswith("Filler plug: 52 Nm, 38 lb-ft")


# ---------------- real data ----------------
@pytest.mark.skipif(not (PROCESSED_DIR / "procedures.jsonl").exists(), reason="run scripts/run_loader.py first")
def test_real_torque_rows_pass_unit_conversion():
    rows = [c for p in load_jsonl(PROCESSED_DIR / "procedures.jsonl")
            for c in chunk_procedure(p) if c.kind == "torque_row"]
    assert len(rows) == 138
    for c in rows:
        nm, ft = c.values.get("Nm"), c.values.get("lb-ft")
        if nm and ft:
            assert abs(float(nm) / float(ft) - 1.356) < 0.08, c.chunk_id


# ---------------- wrapped "Item | Specification" tables ----------------
from specx.chunker import rebuild_item_tables  # noqa: E402


def test_wrapped_item_table_rebuilt_from_coordinates():
    # Real geometry from page 606 (brake fluid): two columns that wrap and interleave.
    L = lambda text, y, xs: Line(text, 606, y, xs)
    lines = [
        L("Item | Specification", 228.0, [139.6, 229.5]),
        L("Motorcraft® High Performance | WSS-M6C62-A", 243.8, [81.7, 226.7]),
        L("DOT 3 Motor Vehicle Brake Fluid | or WSS-M6C65-", 254.1, [81.7, 224.4]),
        L("(US) / Motorcraft® Brake Fluid - | A1", 264.4, [81.7, 252.3]),
        L("Heavy Duty DOT 3 (Canada)", 274.6, [81.7]),
        L("specification. Additionally, do not use brake fluid", 340.4, [78.2]),   # after the table
    ]
    out = rebuild_item_tables(lines)
    assert out[1].text == ("Item: Motorcraft® High Performance DOT 3 Motor Vehicle Brake Fluid (US) / "
                           "Motorcraft® Brake Fluid - Heavy Duty DOT 3 (Canada) | "
                           "Specification: WSS-M6C62-A or WSS-M6C65-A1")
    assert out[2].text.startswith("specification. Additionally")   # table end detected by the gap


def test_new_item_starts_on_bigger_gap_and_header_can_wrap():
    L = lambda text, y, xs: Line(text, 258, y, xs)
    lines = [
        L("Item | Specification | Fill", 185.3, [121.9, 193.1, 273.1]),
        L("Capacity", 195.6, [273.1]),                                   # header wraps (10 pt)
        L("Additive Friction | EST-M2C118-A", 211.0, [81.7, 189.3]),
        L("Modifier", 221.3, [81.7]),                                    # same item (10 pt)
        L("Motorcraft® SAE 75W- | WSL-M2C192-A | 2.84L (6.0 pt)", 237.0, [81.7, 188.3, 262.0]),  # new item (16 pt)
        L("140 Synthetic Rear Axle", 247.3, [81.7]),
    ]
    out = rebuild_item_tables(lines)
    assert out[0].text == "Item | Specification | Fill Capacity"
    assert out[1].text == "Item: Additive Friction Modifier | Specification: EST-M2C118-A"
    assert out[2].text == ("Item: Motorcraft® SAE 75W-140 Synthetic Rear Axle | "
                           "Specification: WSL-M2C192-A | Fill Capacity: 2.84L (6.0 pt)")


def test_lines_without_coordinates_pass_through_unchanged():
    lines = [Line("Item | Specification", 1), Line("Grease | XG-3-A", 1)]
    assert rebuild_item_tables(lines) == lines
