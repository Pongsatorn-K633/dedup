"""YOLO-only near-duplicate detector for fixed-camera footage.

Same I/O shape as detect_duplicates.py: scans an input directory, writes
review.csv + review.html, never deletes anything. The grouping logic is
different though:

  - Run YOLOv8 on every image, get the list of detected vehicles/people.
  - Two images are "duplicates" iff their detection lists match: same number
    of objects per class, with bounding boxes overlapping above an IoU
    threshold. Score = (matched / max_count) * mean_matched_iou.
  - Group images whose pairwise score >= --threshold via union-find.

Why this beats embedding-only on a fixed camera: empty-road and busy-road
frames cannot collapse into one group (object counts differ), and
different-moment frames with similar traffic cannot collapse either
(bounding boxes don't overlap if the cars moved).
"""

from __future__ import annotations

import argparse
import csv
import html
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import torch

from yolo_utils import DEFAULT_CLASSES, detect_all, load_yolo, pair_score

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}


@dataclass
class ImageRecord:
    path: Path
    size_bytes: int


def collect_images(root: Path) -> list[ImageRecord]:
    return [
        ImageRecord(path=p, size_bytes=p.stat().st_size)
        for p in sorted(root.rglob("*"))
        if p.is_file() and p.suffix.lower() in IMAGE_EXTS
    ]


def union_find_groups(n: int, edges) -> list[list[int]]:
    parent = list(range(n))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for i, j in edges:
        ra, rb = find(i), find(j)
        if ra != rb:
            parent[rb] = ra

    groups: dict[int, list[int]] = {}
    for i in range(n):
        groups.setdefault(find(i), []).append(i)
    return list(groups.values())


def pick_keeper(indices: list[int], records: list[ImageRecord]) -> int:
    return max(indices, key=lambda i: records[i].size_bytes)


def write_csv(out: Path, records, groups, score) -> int:
    flagged = 0
    with out.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["group_id", "keep", "path", "size_bytes", "score_to_keeper"])
        for gid, idxs in enumerate(sorted(groups, key=lambda g: -len(g))):
            keeper = pick_keeper(idxs, records)
            for i in idxs:
                keep = i == keeper
                s = 1.0 if keep else score[keeper][i]
                w.writerow([
                    gid,
                    "keep" if keep else "flag",
                    str(records[i].path),
                    records[i].size_bytes,
                    f"{s:.4f}",
                ])
                if not keep:
                    flagged += 1
    return flagged


def write_html(out: Path, records, groups, score, threshold) -> None:
    base = out.parent.resolve()
    rows = []
    for gid, idxs in enumerate(sorted(groups, key=lambda g: -len(g))):
        if len(idxs) < 2:
            continue
        keeper = pick_keeper(idxs, records)
        tiles = []
        for i in idxs:
            rel = Path(records[i].path).resolve()
            try:
                src = rel.relative_to(base).as_posix()
            except ValueError:
                src = rel.as_posix()
            label = "KEEP" if i == keeper else f"flag ({score[keeper][i]:.3f})"
            css = "keep" if i == keeper else "flag"
            tiles.append(
                f'<figure class="{css}">'
                f'<img src="{html.escape(src)}" loading="lazy">'
                f'<figcaption>{html.escape(label)}<br>'
                f'{html.escape(rel.name)}</figcaption></figure>'
            )
        rows.append(
            f'<section><h2>Group {gid} &mdash; {len(idxs)} images</h2>'
            f'<div class="row">{"".join(tiles)}</div></section>'
        )
    body = "\n".join(rows) if rows else "<p>No duplicate groups found.</p>"
    out.write_text(
        f"""<!doctype html>
<html><head><meta charset="utf-8"><title>YOLO duplicate review</title>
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
<h1>YOLO duplicate review</h1>
<p class="meta">layout-score threshold = {threshold}</p>
{body}
</body></html>""",
        encoding="utf-8",
    )


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--input", type=Path, required=True)
    ap.add_argument("--output", type=Path, default=Path("review_yolo"))
    ap.add_argument("--threshold", type=float, default=0.6,
                    help="layout-score cutoff (0-1). Higher = stricter")
    ap.add_argument("--iou-thresh", type=float, default=0.5,
                    help="per-detection IoU above which two boxes are 'the same object'")
    ap.add_argument("--conf-thresh", type=float, default=0.25,
                    help="YOLO confidence below which detections are ignored")
    ap.add_argument("--weights", default="yolo26m.pt",
                    help="YOLO weights file (default: yolo26m.pt in project root)")
    ap.add_argument("--classes", type=int, nargs="+", default=list(DEFAULT_CLASSES),
                    help="COCO class IDs to keep (default: car/bus/truck)")
    ap.add_argument("--batch-size", type=int, default=8)
    args = ap.parse_args()

    if not args.input.is_dir():
        sys.exit(f"input not a directory: {args.input}")

    records = collect_images(args.input)
    if not records:
        sys.exit(f"no images found under {args.input}")
    print(f"[info] found {len(records)} images under {args.input}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[info] device: {device}")
    model = load_yolo(args.weights, device)

    t0 = time.time()
    paths = [r.path for r in records]
    dets = detect_all(model, paths, args.conf_thresh, args.classes, args.batch_size)
    n_det = sum(len(d) for d in dets)
    print(f"[info] yolo: {n_det} total detections "
          f"(avg {n_det / len(dets):.1f}/image) in {time.time() - t0:.1f}s")

    n = len(dets)
    print(f"[info] computing {n*(n-1)//2} pairwise scores ...")
    t0 = time.time()
    score = [[1.0] * n for _ in range(n)]
    edges = []
    for i in range(n):
        for j in range(i + 1, n):
            s = pair_score(dets[i], dets[j], args.iou_thresh)
            score[i][j] = s
            score[j][i] = s
            if s >= args.threshold:
                edges.append((i, j))
    print(f"[info] pairwise: {time.time() - t0:.1f}s, {len(edges)} edges above threshold")

    groups = union_find_groups(n, edges)

    args.output.mkdir(parents=True, exist_ok=True)
    csv_path = args.output / "review.csv"
    html_path = args.output / "review.html"
    flagged = write_csv(csv_path, records, groups, score)
    write_html(html_path, records, groups, score, args.threshold)

    dup_groups = [g for g in groups if len(g) > 1]
    print(f"[done] {len(dup_groups)} duplicate groups, {flagged} images flagged")
    print(f"[done] csv : {csv_path}")
    print(f"[done] html: {html_path}")


if __name__ == "__main__":
    main()
