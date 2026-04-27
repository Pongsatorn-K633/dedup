"""Compare ResNet50, CLIP, and DINOv2 on a labeled image set.

Ground truth is read from filenames: everything before the first space is
treated as the group label (so `1 (1).jpg`, `1 (2).jpg`, ... are group "1"
and `2 (3).jpg` is group "2"). Pass --label-regex to override.

For each model the script prints:
  - within-group similarity: min / mean / max
  - cross-group similarity : min / mean / max
  - separation gap         : (min within) - (max cross)
  - suggested threshold    : midpoint that perfectly separates the two

The model with the largest positive gap is the best choice for your data.
A negative gap means within-group and cross-group similarities overlap and
no threshold can cleanly separate them.
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader, Dataset

from backbones import AVAILABLE, load_backbone

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}


class ImageFolder(Dataset):
    def __init__(self, paths, tfm):
        self.paths = paths
        self.tfm = tfm

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, idx):
        img = Image.open(self.paths[idx]).convert("RGB")
        return self.tfm(img), idx


def collect(root: Path):
    return sorted(
        p for p in root.rglob("*")
        if p.is_file() and p.suffix.lower() in IMAGE_EXTS
    )


def label_of(path: Path, pattern: re.Pattern) -> str:
    m = pattern.search(path.name)
    return m.group(1) if m and m.groups() else (m.group(0) if m else path.stem)


@torch.inference_mode()
def embeddings(name: str, paths, device, batch_size: int, num_workers: int):
    _, tfm, embed_fn = load_backbone(name, device)
    loader = DataLoader(
        ImageFolder(paths, tfm),
        batch_size=batch_size, num_workers=num_workers, shuffle=False,
    )
    chunks = []
    for batch, _ in loader:
        batch = batch.to(device, non_blocking=True)
        feats = embed_fn(batch).float()
        chunks.append(F.normalize(feats, dim=1).cpu())
    return torch.cat(chunks, dim=0)


def summarize(sim: torch.Tensor, labels: list[str]) -> dict:
    n = sim.shape[0]
    within, cross = [], []
    for i in range(n):
        for j in range(i + 1, n):
            (within if labels[i] == labels[j] else cross).append(sim[i, j].item())
    return {
        "within": within,
        "cross": cross,
        "within_min": min(within) if within else float("nan"),
        "within_max": max(within) if within else float("nan"),
        "within_mean": sum(within) / len(within) if within else float("nan"),
        "cross_min": min(cross) if cross else float("nan"),
        "cross_max": max(cross) if cross else float("nan"),
        "cross_mean": sum(cross) / len(cross) if cross else float("nan"),
    }


def pretty_row(name: str, s: dict) -> str:
    gap = s["within_min"] - s["cross_max"]
    suggested = (s["within_min"] + s["cross_max"]) / 2
    verdict = "[OK]" if gap > 0 else "[OVERLAP]"
    return (
        f"{name:<9} | within {s['within_min']:.3f}/{s['within_mean']:.3f}/{s['within_max']:.3f}"
        f" | cross {s['cross_min']:.3f}/{s['cross_mean']:.3f}/{s['cross_max']:.3f}"
        f" | gap {gap:+.3f} | thr~{suggested:.3f} {verdict}"
    )


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--input", type=Path, required=True)
    ap.add_argument(
        "--label-regex",
        default=r"^(\S+)",
        help=r"regex on filename; group 1 (or the full match) is the label. "
             r"default %(default)s captures up to the first whitespace.",
    )
    ap.add_argument("--models", nargs="+", choices=AVAILABLE, default=list(AVAILABLE))
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--num-workers", type=int, default=2)
    args = ap.parse_args()

    paths = collect(args.input)
    if not paths:
        raise SystemExit(f"no images under {args.input}")

    pattern = re.compile(args.label_regex)
    labels = [label_of(p, pattern) for p in paths]
    unique = sorted(set(labels))
    counts = {lbl: labels.count(lbl) for lbl in unique}
    print(f"[info] {len(paths)} images, ground-truth labels: {counts}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[info] device: {device}")

    rows, details = [], {}
    for m in args.models:
        print(f"[info] embedding with {m} ...")
        emb = embeddings(m, paths, device, args.batch_size, args.num_workers)
        sim = emb @ emb.T
        details[m] = summarize(sim, labels)
        rows.append((m, details[m]))

    print()
    print("legend: within/cross columns show min/mean/max pairwise cosine similarity")
    print("-" * 115)
    for name, s in rows:
        print(pretty_row(name, s))
    print("-" * 115)

    scored = sorted(rows, key=lambda r: (r[1]["within_min"] - r[1]["cross_max"]), reverse=True)
    best_name, best = scored[0]
    best_gap = best["within_min"] - best["cross_max"]
    thr = (best["within_min"] + best["cross_max"]) / 2
    if best_gap > 0:
        print(f"\n[best] {best_name} cleanly separates: within_min={best['within_min']:.3f} > cross_max={best['cross_max']:.3f}")
        print(f"[best] suggested command:")
        print(f"       python detect_duplicates.py --input {args.input} --model {best_name} --threshold {thr:.2f}")
    else:
        print(f"\n[warn] no model achieved clean separation on this set.")
        print(f"[warn] best was {best_name} with gap {best_gap:+.3f} — consider YOLO-masked embeddings or more training data.")


if __name__ == "__main__":
    main()
