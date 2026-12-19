"""Session 2 - Run stage 1 (PDF -> procedures.jsonl) and sanity-check the result.

Run from the project root:
    python scripts/run_loader.py
"""

from collections import Counter

from specx.config import MANUAL_PDF, PROCESSED_DIR, ensure_dirs
from specx.pdf_loader import load_procedures, remove_duplicates, save_jsonl

OUT_PATH = PROCESSED_DIR / "procedures.jsonl"


def main() -> None:
    ensure_dirs()
    all_procedures = load_procedures(MANUAL_PDF)
    procedures, removed = remove_duplicates(all_procedures)
    save_jsonl(procedures, OUT_PATH)

    # ---- Sanity checks: every number here was predicted by explore_pdf.py ----
    print(f"Procedures found:  {len(all_procedures)}   (expected 177)")
    print(f"Pages covered:     {sum(len(p.pages) for p in all_procedures)}   (expected 852)")
    for p in removed:
        print(f"Duplicate removed: {p.proc_id} '{p.title}' pages {p.pages[0]}-{p.pages[-1]}")
    print(f"Procedures kept:   {len(procedures)}")
    print(f"Content lines:     {sum(len(p.lines) for p in procedures):,}")
    print(f"Missing section:   {sum(1 for p in procedures if not p.section)}   (expected 0)")
    print(f"Missing type:      {sum(1 for p in procedures if not p.proc_type)}   (expected 0)")

    # Did any noise survive the cleaning?
    leftovers = sum(1 for p in procedures for ln in p.lines
                    if "repair4less" in ln.text or ln.text.startswith("file:///")
                    or ln.text.startswith("Page ") and " sur " in ln.text)
    print(f"Noise lines left:  {leftovers}   (expected 0)")

    print("\nProcedure types:")
    for kind, n in Counter(p.proc_type for p in procedures).most_common():
        print(f"  {n:4d}  {kind}")

    longest = max(procedures, key=lambda p: len(p.pages))
    print(f"\nLongest procedure: {longest.proc_id} '{longest.title}' - {len(longest.pages)} pages")

    # Show one spec table so you can SEE the rows were rebuilt.
    spec = next(p for p in procedures if p.proc_type == "SPECIFICATIONS")
    print(f"\nExample table - {spec.proc_id} | {spec.section} {spec.section_title}")
    for ln in spec.lines[:8]:
        print(f"  p.{ln.page:<4} {ln.text}")

    # Show one inline torque spec WITH the lines before it (the part it belongs to).
    for p in procedures:
        hits = [i for i, ln in enumerate(p.lines) if "Tighten to" in ln.text]
        if hits and p.proc_type == "REMOVAL AND INSTALLATION":
            i = hits[0]
            print(f"\nExample inline spec - {p.proc_id} '{p.title}'")
            for ln in p.lines[max(0, i - 3): i + 1]:
                print(f"  p.{ln.page:<4} {ln.text[:100]}")
            break

    print(f"\nSaved -> {OUT_PATH}")


if __name__ == "__main__":
    main()
