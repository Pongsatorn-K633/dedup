"""ResNet50-embedding near-duplicate image detector.

Computes ResNet50 (ImageNet V2) embeddings on GPU, groups images whose
pairwise cosine similarity exceeds a threshold, and emits a review CSV +
HTML report. Nothing is deleted — duplicates are flagged and a keeper is
recommended (largest file size wins, since it is usually the
least-compressed copy).

For fixed-camera footage where unrelated moments share the same
background, prefer detect_duplicates_yolo.py instead.
"""

from __future__ import annotations

import argparse
import csv
import html
import sys
from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import models

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}


@dataclass
class ImageRecord:
    path: Path
    size_bytes: int


class ImageFolder(Dataset):
    def __init__(self, records: list[ImageRecord], tfm):
        self.records = records
        self.tfm = tfm

    def __len__(self):
        return len(self.records)

    def __getitem__(self, idx):
        rec = self.records[idx]
        img = Image.open(rec.path).convert("RGB")
        return self.tfm(img), idx


def collect_images(root: Path) -> list[ImageRecord]:
    records = []
    for p in sorted(root.rglob("*")):
        if p.is_file() and p.suffix.lower() in IMAGE_EXTS:
            records.append(ImageRecord(path=p, size_bytes=p.stat().st_size))
    return records


def load_resnet50(device: torch.device):
    weights = models.ResNet50_Weights.IMAGENET1K_V2
    net = models.resnet50(weights=weights)
    net.fc = torch.nn.Identity()
    net.eval().to(device)
    return net, weights.transforms()


@torch.inference_mode()
def compute_embeddings(
    net: torch.nn.Module,
    loader: DataLoader,
    device: torch.device,
) -> torch.Tensor:
    chunks = []
    for batch, _ in loader:
        batch = batch.to(device, non_blocking=True)
        feats = net(batch).float()
        feats = F.normalize(feats, dim=1)
        chunks.append(feats.cpu())
    return torch.cat(chunks, dim=0)


def group_by_similarity(
    sim: torch.Tensor, threshold: float
) -> list[list[int]]:
    n = sim.shape[0]
    parent = list(range(n))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    for i in range(n):
        for j in range(i + 1, n):
            if sim[i, j].item() >= threshold:
                union(i, j)

    groups: dict[int, list[int]] = {}
    for i in range(n):
        groups.setdefault(find(i), []).append(i)
    return list(groups.values())


def pick_keeper(indices: list[int], records: list[ImageRecord]) -> int:
    return max(indices, key=lambda i: records[i].size_bytes)


def write_csv(
    out: Path,
    records: list[ImageRecord],
    groups: list[list[int]],
    sim: torch.Tensor,
) -> int:
    flagged = 0
    with out.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["group_id", "keep", "path", "size_bytes", "sim_to_keeper"])
        for gid, idxs in enumerate(sorted(groups, key=lambda g: -len(g))):
            keeper = pick_keeper(idxs, records)
            for i in idxs:
                keep = i == keeper
                s = 1.0 if keep else sim[keeper, i].item()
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


def write_html(
    out: Path,
    records: list[ImageRecord],
    groups: list[list[int]],
    sim: torch.Tensor,
    threshold: float,
) -> None:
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
            label = "KEEP" if i == keeper else f"flag ({sim[keeper, i].item():.3f})"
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
    singletons = sum(1 for g in groups if len(g) == 1)
    body = "\n".join(rows) if rows else "<p>No duplicate groups found.</p>"
    out.write_text(
        f"""<!doctype html>
<html><head><meta charset="utf-8"><title>Duplicate review</title>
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
<h1>Duplicate review</h1>
<p class="meta">threshold = {threshold} &middot; groups with duplicates = {len(rows)} &middot; unique images = {singletons}</p>
{body}
</body></html>""",
        encoding="utf-8",
    )


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--input", type=Path, required=True, help="input directory")
    ap.add_argument("--output", type=Path, default=Path("review_total_img"), help="output directory")
    ap.add_argument("--threshold", type=float, default=0.97, help="cosine sim threshold (0-1)")
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--num-workers", type=int, default=2)
    args = ap.parse_args()

    if not args.input.is_dir():
        sys.exit(f"input not a directory: {args.input}")

    records = collect_images(args.input)
    if not records:
        sys.exit(f"no images found under {args.input}")
    print(f"[info] found {len(records)} images under {args.input}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[info] device: {device}{' (' + torch.cuda.get_device_name(0) + ')' if device.type == 'cuda' else ''}")

    net, tfm = load_resnet50(device)
    ds = ImageFolder(records, tfm)
    loader = DataLoader(ds, batch_size=args.batch_size, num_workers=args.num_workers, shuffle=False)

    emb = compute_embeddings(net, loader, device)
    sim = emb @ emb.T
    groups = group_by_similarity(sim, args.threshold)

    args.output.mkdir(parents=True, exist_ok=True)
    csv_path = args.output / "review.csv"
    html_path = args.output / "review.html"
    flagged = write_csv(csv_path, records, groups, sim)
    write_html(html_path, records, groups, sim, args.threshold)

    dup_groups = [g for g in groups if len(g) > 1]
    print(f"[done] {len(dup_groups)} duplicate groups, {flagged} images flagged")
    print(f"[done] csv : {csv_path}")
    print(f"[done] html: {html_path}")


if __name__ == "__main__":
    main()
