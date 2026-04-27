"""Cross-compare the duplicate groups found by each model's review CSV.

Prints per-model group-size distribution and how much the three models agree
on which images are flagged as duplicates.
"""

import csv
from pathlib import Path
from collections import Counter

runs = {
    "resnet50": "review200_resnet50",
    "clip":     "review200_clip",
    "dinov2":   "review200_dinov2",
}

per_model: dict[str, dict] = {}
for name, folder in runs.items():
    csv_path = Path(folder) / "review.csv"
    groups: dict[str, list[tuple[str, str]]] = {}  # gid -> [(keep/flag, path)]
    flagged: set[str] = set()
    with csv_path.open(encoding="utf-8") as f:
        r = csv.DictReader(f)
        for row in r:
            groups.setdefault(row["group_id"], []).append(
                (row["keep"], Path(row["path"]).name)
            )
            if row["keep"] == "flag":
                flagged.add(Path(row["path"]).name)
    per_model[name] = {"groups": groups, "flagged": flagged}

print("=" * 70)
print("GROUP-SIZE DISTRIBUTION  (how many groups of each size)")
print("=" * 70)
for name, info in per_model.items():
    sizes = Counter(len(g) for g in info["groups"].values())
    # only show multi-member groups (size >= 2)
    multi = {k: v for k, v in sorted(sizes.items()) if k >= 2}
    print(f"{name:<10} : {multi}  (total flagged = {len(info['flagged'])})")

print()
print("=" * 70)
print("FLAG OVERLAP BETWEEN MODELS")
print("=" * 70)
fl = {name: info["flagged"] for name, info in per_model.items()}
all_three = fl["resnet50"] & fl["clip"] & fl["dinov2"]
any_model = fl["resnet50"] | fl["clip"] | fl["dinov2"]
print(f"flagged by all 3 models : {len(all_three):3d}  (strong duplicate candidates)")
print(f"flagged by >=1 model    : {len(any_model):3d}")
print(f"flagged only by resnet50: {len(fl['resnet50'] - fl['clip'] - fl['dinov2']):3d}")
print(f"flagged only by clip    : {len(fl['clip'] - fl['resnet50'] - fl['dinov2']):3d}")
print(f"flagged only by dinov2  : {len(fl['dinov2'] - fl['resnet50'] - fl['clip']):3d}")

print()
print("=" * 70)
print("GROUPS PER MODEL  (multi-member only, sorted by size)")
print("=" * 70)
for name, info in per_model.items():
    multi_groups = sorted(
        ((gid, gs) for gid, gs in info["groups"].items() if len(gs) >= 2),
        key=lambda x: -len(x[1]),
    )
    print(f"\n--- {name} ({len(multi_groups)} groups) ---")
    for gid, gs in multi_groups:
        keeper = next(p for flag, p in gs if flag == "keep")
        flagged_names = [p for flag, p in gs if flag == "flag"]
        print(f"  group {gid} (size {len(gs)}): keep={keeper}")
        for p in flagged_names:
            print(f"    flag: {p}")
