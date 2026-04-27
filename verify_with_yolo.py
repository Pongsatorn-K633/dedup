"""Refine an existing review.csv by re-checking each group with YOLO.

The embedding-based detector (detect_duplicates.py) sometimes merges
unrelated moments because the fixed background dominates the embedding.
This script re-examines every multi-member group: it runs YOLOv8 on the
images, then splits the group into subgroups whose detected-object layouts
actually agree (object counts per class match and bounding boxes overlap).

Singletons in the input CSV stay as singletons. Output is a fresh
review_refined.csv + review_refined.html. The original review.csv is
not modified.
"""

from __future__ import annotations

import argparse
import csv
import html
import sys
from collections import defaultdict
from pathlib import Path

import torch

from yolo_utils import DEFAULT_CLASSES, detect_all, load_yolo, pair_score


def read_groups(csv_path: Path):
    """Returns (groups, sizes, total_rows) where groups[gid] = list[(path, size_bytes)]."""
    groups: dict[str, list[tuple[Path, int]]] = defaultdict(list)
    total = 0
    with csv_path.open(encoding="utf-8") as f:
        for row in csv.DictReader(f):
            groups[row["group_id"]].append((Path(row["path"]), int(row["size_bytes"])))
            total += 1
    return groups, total


def pick_keeper_idx(items):
    return max(range(len(items)), key=lambda i: items[i][1])


def split_with_yolo(items, model, conf_thresh, classes, iou_thresh, threshold, batch_size):
    """Run YOLO on a group, return list of subgroups (each is a list of indices into items)."""
    if len(items) <= 1:
        return [list(range(len(items)))]
    paths = [p for p, _ in items]
    dets = detect_all(model, paths, conf_thresh, classes, batch_size)
    n = len(items)
    parent = list(range(n))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    edges_count = 0
    score_to = {}  # (i,j) -> score, for HTML output later
    for i in range(n):
        for j in range(i + 1, n):
            s = pair_score(dets[i], dets[j], iou_thresh)
            score_to[(i, j)] = s
            if s >= threshold:
                ra, rb = find(i), find(j)
                if ra != rb:
                    parent[rb] = ra
                edges_count += 1

    subgroups: dict[int, list[int]] = defaultdict(list)
    for i in range(n):
        subgroups[find(i)].append(i)
    return list(subgroups.values()), score_to


def write_outputs(out_dir: Path, refined: list, threshold: float):
    """refined = list of (paths_with_sizes, score_map_keyed_by_pair_idx, original_gid)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / "review_refined.csv"
    html_path = out_dir / "review_refined.html"
    base = out_dir.resolve()

    flagged = 0
    rows_html = []
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow([
            "refined_group_id", "original_group_id",
            "keep", "path", "size_bytes", "score_to_keeper",
        ])
        new_gid = 0
        for items, score_to, original_gid in refined:
            keeper_local = pick_keeper_idx(items)
            tiles = []
            for i, (path, size) in enumerate(items):
                keep = i == keeper_local
                if keep:
                    s = 1.0
                else:
                    a, b = sorted((i, keeper_local))
                    s = score_to.get((a, b), 0.0)
                w.writerow([
                    new_gid, original_gid,
                    "keep" if keep else "flag",
                    str(path), size,
                    f"{s:.4f}",
                ])
                if not keep:
                    flagged += 1
                rel = path.resolve()
                try:
                    src = rel.relative_to(base).as_posix()
                except ValueError:
                    src = rel.as_posix()
                label = "KEEP" if keep else f"flag ({s:.3f})"
                css = "keep" if keep else "flag"
                tiles.append(
                    f'<figure class="{css}">'
                    f'<img src="{html.escape(src)}" loading="lazy">'
                    f'<figcaption>{html.escape(label)}<br>'
                    f'{html.escape(rel.name)}</figcaption></figure>'
                )
            if len(items) >= 2:
                rows_html.append(
                    f'<section><h2>Refined group {new_gid} '
                    f'(was original {original_gid}) &mdash; {len(items)} images</h2>'
                    f'<div class="row">{"".join(tiles)}</div></section>'
                )
            new_gid += 1

    body = "\n".join(rows_html) if rows_html else "<p>No duplicate groups remain after YOLO verification.</p>"
    html_path.write_text(
        f"""<!doctype html>
<html><head><meta charset="utf-8"><title>YOLO-refined duplicate review</title>
<style>
body {{ font-family: system-ui, sans-serif; margin: 2rem; background: #111; color: #eee; }}
h1 {{ margin-bottom: 0; }} .meta {{ color: #888; margin-bottom: 2rem; }}
section {{ margin: 2rem 0; padding: 1rem; background: #1a1a1a; border-radius: 8px; }}
.row {{ display: flex; flex-wrap: wrap; gap: 1rem; }}
figure {{ margin: 0; width: 240px; border: 3px solid transparent; border-radius: 6px; padding: 4px; }}
figure.keep {{ border-color: #3fb950; }}
figure.flag {{ border-color: #d29922; }}
img {{ width: 100%; height: auto; display: block; border-radius: 4px; }}
figcaption {{ font-size: 0.85rem; padding-top: 4px; text-align: center; }}
</style></head><body>
<h1>YOLO-refined duplicate review</h1>
<p class="meta">layout-score threshold = {threshold}</p>
{body}
</body></html>""",
        encoding="utf-8",
    )
    return flagged, csv_path, html_path


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--review-csv", type=Path, required=True,
                    help="path to existing review.csv from detect_duplicates.py")
    ap.add_argument("--output", type=Path, default=None,
                    help="output directory (default: same as review-csv)")
    ap.add_argument("--threshold", type=float, default=0.6,
                    help="YOLO layout-score cutoff (0-1)")
    ap.add_argument("--iou-thresh", type=float, default=0.5)
    ap.add_argument("--conf-thresh", type=float, default=0.25)
    ap.add_argument("--weights", default="yolo26m.pt")
    ap.add_argument("--classes", type=int, nargs="+", default=list(DEFAULT_CLASSES))
    ap.add_argument("--batch-size", type=int, default=8)
    args = ap.parse_args()

    if not args.review_csv.is_file():
        sys.exit(f"review csv not found: {args.review_csv}")
    out_dir = args.output if args.output else args.review_csv.parent

    groups, total = read_groups(args.review_csv)
    multi = {gid: items for gid, items in groups.items() if len(items) > 1}
    print(f"[info] read {total} rows, "
          f"{len(multi)} multi-member groups, "
          f"{len(groups) - len(multi)} singletons")

    if not multi:
        print("[info] nothing to verify (no multi-member groups)")
        return

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[info] device: {device}")
    model = load_yolo(args.weights, device)

    refined = []
    split_count = 0
    for gid in sorted(multi.keys(), key=lambda g: int(g) if g.isdigit() else g):
        items = multi[gid]
        sub_indices_list, score_to = split_with_yolo(
            items, model, args.conf_thresh, args.classes,
            args.iou_thresh, args.threshold, args.batch_size,
        )
        if len(sub_indices_list) > 1:
            split_count += 1
        for sub in sub_indices_list:
            refined.append(
                ([items[i] for i in sub],
                 {tuple(sorted((sub.index(a), sub.index(b)))): score_to[(a, b)]
                  for a in sub for b in sub if a < b and (a, b) in score_to},
                 gid)
            )

    # also carry through original singletons unchanged
    for gid, items in groups.items():
        if len(items) == 1:
            refined.append((items, {}, gid))

    flagged, csv_path, html_path = write_outputs(out_dir, refined, args.threshold)
    final_dup_groups = sum(1 for items, _, _ in refined if len(items) > 1)
    print(f"[done] split {split_count} of {len(multi)} groups; "
          f"{final_dup_groups} duplicate groups remain, {flagged} images flagged")
    print(f"[done] csv : {csv_path}")
    print(f"[done] html: {html_path}")


if __name__ == "__main__":
    main()
