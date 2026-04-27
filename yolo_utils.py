"""YOLO-based image-similarity helpers used by the YOLO detect / verify scripts.

Two images are similar if their detected-object lists match: same number of
boxes per class, in roughly the same positions (IoU above a threshold). This
directly targets the failure mode of embedding-only detectors on fixed-camera
footage, where the background dominates and unrelated moments score high.
"""

from __future__ import annotations

from dataclasses import dataclass

from ultralytics import YOLO

# COCO class IDs for 4-wheel vehicles only (motorcycles excluded — they
# weave between cars frame-to-frame, hurting bbox-IoU stability)
# 2=car 5=bus 7=truck
DEFAULT_CLASSES = (2, 5, 7)


@dataclass
class Detection:
    class_id: int
    xyxy: tuple  # (x1, y1, x2, y2) normalized to [0, 1]
    conf: float


def load_yolo(weights: str = "yolo26m.pt", device=None) -> YOLO:
    model = YOLO(weights)
    if device is not None:
        model.to(device)
    return model


def detect_all(
    model: YOLO,
    paths,
    conf_thresh: float = 0.25,
    classes=DEFAULT_CLASSES,
    batch_size: int = 8,
    verbose: bool = False,
) -> list[list[Detection]]:
    """Run YOLO inference on every path; return a list of detection lists.

    Chunks the paths into batches to keep VRAM bounded — important for the
    medium/large YOLO weights on a laptop GPU.
    """
    out = []
    str_paths = [str(p) for p in paths]
    for start in range(0, len(str_paths), batch_size):
        chunk = str_paths[start:start + batch_size]
        results = model.predict(
            source=chunk,
            conf=conf_thresh,
            classes=list(classes) if classes else None,
            verbose=verbose,
            stream=False,
        )
        for r in results:
            dets = []
            if r.boxes is not None and len(r.boxes) > 0:
                xyxy = r.boxes.xyxyn.cpu().numpy()
                cls = r.boxes.cls.cpu().numpy().astype(int)
                confs = r.boxes.conf.cpu().numpy()
                for i in range(len(cls)):
                    dets.append(Detection(
                        class_id=int(cls[i]),
                        xyxy=(float(xyxy[i][0]), float(xyxy[i][1]),
                              float(xyxy[i][2]), float(xyxy[i][3])),
                        conf=float(confs[i]),
                    ))
            out.append(dets)
    return out


def iou(a: tuple, b: tuple) -> float:
    x1 = max(a[0], b[0]); y1 = max(a[1], b[1])
    x2 = min(a[2], b[2]); y2 = min(a[3], b[3])
    iw = max(0.0, x2 - x1); ih = max(0.0, y2 - y1)
    inter = iw * ih
    area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


def pair_score(
    dets_a: list[Detection],
    dets_b: list[Detection],
    iou_thresh: float = 0.5,
) -> float:
    """0-1 layout-similarity. Greedy per-class IoU matching.

    score = (matched_count / max(len_a, len_b)) * mean_iou_of_matches

    - Both empty -> 0.0  (no signal to match on; keep both as singletons)
    - Only one empty -> 0.0  (different moments)
    - All cars matched at IoU 1.0 -> 1.0
    - Half matched at IoU 0.8 -> 0.5 * 0.8 = 0.4
    """
    if not dets_a or not dets_b:
        return 0.0
    n = max(len(dets_a), len(dets_b))
    used_b = [False] * len(dets_b)
    matched = 0
    iou_sum = 0.0
    for a in dets_a:
        best_iou, best_j = 0.0, -1
        for j, b in enumerate(dets_b):
            if used_b[j] or a.class_id != b.class_id:
                continue
            v = iou(a.xyxy, b.xyxy)
            if v > best_iou:
                best_iou, best_j = v, j
        if best_j >= 0 and best_iou >= iou_thresh:
            used_b[best_j] = True
            matched += 1
            iou_sum += best_iou
    if matched == 0:
        return 0.0
    return (matched / n) * (iou_sum / matched)
