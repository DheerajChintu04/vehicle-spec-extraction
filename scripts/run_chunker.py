"""Session 3 - Run stage 2 (procedures.jsonl -> chunks.jsonl) and inspect the result.

Run from the project root (after scripts/run_loader.py):
    python scripts/run_chunker.py
"""

from collections import Counter
import re

from specx.chunker import chunk_all, save_chunks
from specx.config import PROCESSED_DIR
from specx.pdf_loader import load_jsonl

IN_PATH = PROCESSED_DIR / "procedures.jsonl"
OUT_PATH = PROCESSED_DIR / "chunks.jsonl"


def show(chunk) -> None:
    print(f"--- {chunk.chunk_id} [{chunk.kind}] pages {chunk.pages}")
    print("    " + chunk.text[:400].replace("\n", "\n    "))
    if chunk.values:
        print(f"    values = {chunk.values}")


def main() -> None:
    procedures = load_jsonl(IN_PATH)
    chunks = chunk_all(procedures)
    save_chunks(chunks, OUT_PATH)

    sizes = sorted(len(c.text) for c in chunks)
    print(f"Chunks: {len(chunks):,} from {len(procedures)} procedures")
    print("By kind:", dict(Counter(c.kind for c in chunks)))
    print(f"Size (chars): median {sizes[len(sizes) // 2]}, 95th pct {sizes[int(len(sizes) * .95)]}, max {sizes[-1]}")

    # ---- Checks: nothing lost ----
    rows = [c for c in chunks if c.kind == "torque_row"]
    print(f"\nTorque rows parsed: {len(rows)}  (all-empty / 'see procedure': "
          f"{sum(1 for c in rows if not any(c.values.values()))})")

    # Physics check: 1 lb-ft = 1.356 Nm and 1 Nm = 8.85 lb-in. If a value had landed
    # in the wrong column, its ratio would be far off. Free correctness test!
    wrong = [c.chunk_id for c in rows
             if (c.values.get("Nm") and c.values.get("lb-ft")
                 and abs(float(c.values["Nm"]) / float(c.values["lb-ft"]) - 1.356) > 0.08)
             or (c.values.get("Nm") and c.values.get("lb-in")
                 and abs(float(c.values["lb-in"]) / float(c.values["Nm"]) - 8.85) > 0.6)]
    print(f"Rows failing the unit-conversion check: {len(wrong)}  (expected 0) {wrong}")

    all_text = "\n".join(c.text for c in chunks)
    inline = [ln.text for p in procedures for ln in p.lines if "Tighten to" in ln.text]
    lost = [t for t in inline if t.replace("z ", "• ", 1) not in all_text and t not in all_text]
    print(f"Inline 'Tighten to' lines: {len(inline)}, missing from chunks: {len(lost)}")
    numbers_in = len(re.findall(r"\d+ Nm", "\n".join(ln.text for p in procedures for ln in p.lines)))
    print(f"'<n> Nm' mentions in procedures: {numbers_in}")

    # ---- Look at real examples (the most important part of this script) ----
    print("\nExamples:")
    show(next(c for c in rows if c.component == "Shock absorber lower nuts"))
    show(next(c for c in rows if c.component.startswith("Lower arm forward")))   # merged '350 258'
    show(next(c for c in rows if not any(c.values.values())))                     # footnote row
    show(next(c for c in chunks if c.kind == "table" and "Fill" in c.text))
    show(next(c for c in chunks if c.kind == "steps" and "Tighten to 175 Nm" in c.text))

    print(f"\nSaved -> {OUT_PATH}")


if __name__ == "__main__":
    main()
