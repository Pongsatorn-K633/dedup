"""Delete images marked `flag` in a review.csv produced by detect_duplicates.

Two interactive confirmations are required before anything is touched:
  1. "Have you backed up your data? (Y/N)"
  2. "Permanently delete N files? (Y/N)"

Use --dry-run to list the files that *would* be deleted without prompting.
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path


def read_flagged(csv_path: Path) -> list[Path]:
    flagged = []
    with csv_path.open(encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if row["keep"] == "flag":
                flagged.append(Path(row["path"]))
    return flagged


def confirm(prompt: str) -> bool:
    while True:
        ans = input(prompt).strip().lower()
        if ans in ("y", "yes"):
            return True
        if ans in ("n", "no"):
            return False
        print("  please answer Y or N")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--review-csv", type=Path, default=Path("review_total_img/review.csv"),
                    help="path to review.csv (default: review_total_img/review.csv)")
    ap.add_argument("--dry-run", action="store_true",
                    help="list files that would be deleted, then exit")
    args = ap.parse_args()

    if not args.review_csv.is_file():
        sys.exit(f"review csv not found: {args.review_csv}")

    flagged = read_flagged(args.review_csv)
    if not flagged:
        print(f"[info] no flagged rows in {args.review_csv}")
        return

    missing = [p for p in flagged if not p.is_file()]
    deletable = [p for p in flagged if p.is_file()]

    source_dirs = sorted({str(p.parent) for p in deletable})

    print(f"[info] review csv : {args.review_csv}")
    print(f"[info] flagged    : {len(flagged)}")
    print(f"[info] on disk    : {len(deletable)}")
    if missing:
        print(f"[warn] missing    : {len(missing)} (already deleted or moved)")

    if args.dry_run:
        print("\n[dry-run] would delete:")
        for p in deletable:
            print(f"  {p}")
        return

    if not deletable:
        print("[info] nothing to delete")
        return

    print()
    print("Back up these folder(s) before continuing:")
    for d in source_dirs:
        print(f"  - {d}")
    print()
    if not confirm("Have you backed up the folder(s) listed above? (Y/N): "):
        print("[abort] back up first, then re-run.")
        return
    if not confirm(f"Permanently delete {len(deletable)} files? (Y/N): "):
        print("[abort] no files were touched.")
        return

    deleted = 0
    errors = []
    for p in deletable:
        try:
            p.unlink()
            deleted += 1
        except OSError as e:
            errors.append((p, e))

    print(f"\n[done] deleted {deleted} files")
    if errors:
        print(f"[warn] {len(errors)} errors:")
        for p, e in errors:
            print(f"  {p}: {e}")


if __name__ == "__main__":
    main()
