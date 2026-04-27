# image-duplicate-removal

Near-duplicate image detector with two backends. Runs on GPU, writes a
review CSV + HTML report, and **never deletes anything automatically** —
you confirm twice before any file is removed.

## Two detectors

| script | how it groups | best for |
|---|---|---|
| `detect_duplicates_resnet.py` | ResNet50 embedding cosine similarity | general datasets (mixed scenes) |
| `detect_duplicates_yolo.py`   | YOLOv8m detected vehicles + bbox-IoU matching | fixed-camera footage (CCTV / traffic) |

**Pick YOLO** if your images come from one camera angle where the same
backdrop repeats across many unrelated moments — ResNet would over-merge
those because the fixed background drowns out the foreground.

**Pick ResNet** for everything else. It's simpler and faster.

## Requirements

- NVIDIA GPU with CUDA (tested on RTX 4070 Laptop, 8 GB)
- conda env (`yolo-training` here) with `torch`, `torchvision`, `Pillow`, `ultralytics`
- `yolo26m.pt` in the project root (only for the YOLO script)

### Setting up the env

Plain `pip install -r requirements.txt` will pull a CPU-only torch on a
fresh machine. Install torch with **your CUDA version first**, then the
rest:

```bash
conda create -n yolo-training python=3.10
conda activate yolo-training

# pick the CUDA build that matches your driver — see https://pytorch.org/get-started/locally/
# this project was tested with CUDA 11.7:
pip install torch==2.0.1 torchvision==0.15.2 --index-url https://download.pytorch.org/whl/cu117

pip install -r requirements.txt
```

Verify:

```bash
python analyze/check_cuda.py
```

Expected: `cuda available : True` and your GPU name.

## Usage

### ResNet50 detector

```bash
python detect_duplicates_resnet.py --input verify_img --output verify_img-resnet --threshold 0.97
```

### YOLO detector (fixed-camera)

```bash
python detect_duplicates_yolo.py --input verify_img --output verify_img-yolo --threshold 0.6
```

### Review the result

Both scripts write `review.csv` + `review.html` into the output folder.
Open the HTML in a browser — keepers are bordered green, flagged duplicates
amber, with the similarity score under each thumbnail.

```bash
start verify_img-yolo/review.html       # Windows
# or just open the file in your editor's preview
```

### Delete flagged images

`delete_flagged.py` works on either detector's output:

```bash
# always preview first
python delete_flagged.py --review-csv verify_img-yolo/review.csv --dry-run

# then actually delete (asks "have you backed up?" and "delete N files?")
python delete_flagged.py --review-csv verify_img-yolo/review.csv
```

Answering `N` at either prompt aborts without touching anything. The
script also lists which folders to back up before prompting.

## Arguments

### ResNet50 (`detect_duplicates_resnet.py`)

| flag | default | meaning |
|---|---|---|
| `--input` | *(required)* | directory to scan, recursively |
| `--output` | `review_total_img` | where to write `review.csv` and `review.html` |
| `--threshold` | `0.97` | cosine similarity cutoff (0–1). Higher = stricter |
| `--batch-size` | `32` | images per forward pass |
| `--num-workers` | `2` | dataloader workers |

### YOLO (`detect_duplicates_yolo.py`)

| flag | default | meaning |
|---|---|---|
| `--input` | *(required)* | directory to scan, recursively |
| `--output` | `review_yolo` | where to write `review.csv` and `review.html` |
| `--threshold` | `0.6` | layout-score cutoff. Score = matched_fraction × mean_IoU |
| `--iou-thresh` | `0.5` | per-detection IoU above which two boxes are "the same object" |
| `--conf-thresh` | `0.25` | YOLO confidence floor for detections |
| `--weights` | `yolo26m.pt` | YOLO weights (file must exist in project root) |
| `--classes` | `2,5,7` | COCO classes to keep (car / bus / truck) |
| `--batch-size` | `8` | images per forward pass (lower than ResNet because the model is bigger) |

## Tuning the threshold

### ResNet50 — `--threshold` (0–1)

| value | what it catches | manual review burden |
|---|---|---|
| `0.97` (default) | only near-identical frames | **light** — almost every flag is a real duplicate |
| `0.94`–`0.96` | some near-duplicates with mild motion | medium |
| `< 0.94` | anything visually similar; risks over-merging on fixed cameras | heavy |

### YOLO — `--threshold` (0–1)

| value | what it catches | manual review burden |
|---|---|---|
| `0.7`+ | near-identical bbox positions | **light** — nearly every flag is a real duplicate |
| `0.6` (default) | tolerates one missing detection or slight motion | medium |
| `0.5` | quite loose — vehicles can shift noticeably | heavy |

Higher threshold = less manual review (almost every flag is real). Lower
threshold catches more near-duplicates but every group needs verification.

## How YOLO matching works

For each pair of images:

1. Run YOLOv8m, keep only `--classes` (default car/bus/truck).
2. For every detection in image A, find the same-class detection in B with
   the highest IoU; mark it matched if IoU ≥ `--iou-thresh`.
3. `score = (matched_count / max(count_a, count_b)) × mean_IoU_of_matches`
4. Pair is grouped if `score ≥ --threshold`.

Edge cases:

- **Both empty** (no detected vehicles) → score = 0.0, kept as separate
  singletons. We don't trust empty-frame matching to be meaningful.
- **Only one empty** → score = 0.0.
- **Same number of cars in shifted positions** → low IoU → not grouped.
- **One car missing** in B (5 vs 4) → score ≈ 0.8 → still grouped.

Same union-find grouping runs as in the ResNet pipeline, so the output
shape is identical and `delete_flagged.py` works on either CSV.

## Project layout

```
detect_duplicates_resnet.py    # ResNet50 embedding pipeline
detect_duplicates_yolo.py      # YOLO object-layout pipeline
verify_with_yolo.py            # refine an existing review.csv with YOLO
delete_flagged.py              # delete flagged images (asks for backup confirmation)
yolo_utils.py                  # shared YOLO helpers (model loader, pair_score)
backbones.py                   # ResNet50 model loader (also CLIP/DINOv2 for analyze/)
yolo26m.pt                     # YOLOv8m weights (44 MB)
analyze/
  check_cuda.py                # diagnostic: torch + CUDA + GPU info
  compare_models.py            # research: compare ResNet50 / CLIP / DINOv2
  analyze_runs.py              # cross-compare multiple review.csv runs
samples200/                    # 200-image fixed-camera traffic test set
```

## Safety

- The detector scripts never delete or move anything; they only write
  the review folder.
- `delete_flagged.py` asks two confirmations: *"have you backed up?"* and
  *"delete N files?"*. Either `N` aborts.
- For valuable datasets, take a backup of the input folder first. The
  delete script lists which folders are about to be touched.
