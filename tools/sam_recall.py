"""G0-SAM (docs/ai/planning/2026-11-24-query-attention-plan.md, Task 0.3): does SAM, with no prompt, find the
objects the model misses?

SAM 2.1 (ultralytics) segments everything on each image; every mask becomes a box, boxes outside an area range are
dropped, and a GT object counts as found when a SAM box overlaps it with IoU >= 0.5. Measured on the ``miss`` objects
of ``tools/miss_boxes.py`` (the gate: under about 70% means drop Q3) and, as a control, on every object of a fixed
random sample of Val-B images. The SAM boxes are saved so that Q3 (Task 3.1) can reuse them.

ultralytics is imported only in ``segment``: run in its own venv (plan §4, Task 0.3), from the repo root.

    python -m tools.sam_recall --miss results/query_attn/r4_miss_boxes.json --val inputs/val_b/val_full.json \\
        --image-root ../data/archive --sam-model ../AutoCheckout-CL/sam2.1_b.pt --out results/query_attn/sam_b \\
        [--control 200] [--limit 5]
"""

from __future__ import annotations

import argparse
import json
import random
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

from autocheckout.cl_metrics import box_iou
from autocheckout.io import load_json, save_json

MATCH_IOU = 0.5
MIN_FRAC, MAX_FRAC = 0.0005, 0.25
GATE = 0.70


def mask_box(mask: np.ndarray) -> np.ndarray | None:
    """xyxy box around the pixels of a boolean mask (x2, y2 exclusive); None when the mask is empty."""
    ys, xs = np.nonzero(mask)
    if len(xs) == 0:
        return None
    return np.array([xs.min(), ys.min(), xs.max() + 1, ys.max() + 1], dtype=np.float64)


def filter_boxes(boxes: np.ndarray, image_area: float, min_frac: float = MIN_FRAC,
                 max_frac: float = MAX_FRAC) -> np.ndarray:
    """Boxes whose area is between ``min_frac`` and ``max_frac`` of the image."""
    boxes = np.asarray(boxes, dtype=np.float64).reshape(-1, 4)
    area = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
    return boxes[(area >= min_frac * image_area) & (area <= max_frac * image_area)]


def recall(gt_boxes: np.ndarray, sam_boxes: np.ndarray, iou: float = MATCH_IOU) -> np.ndarray:
    """Per GT box: some SAM box overlaps it with IoU >= ``iou``."""
    ious = box_iou(np.asarray(gt_boxes, float).reshape(-1, 4), np.asarray(sam_boxes, float).reshape(-1, 4))
    return ious.max(axis=1) >= iou if ious.shape[1] else np.zeros(len(gt_boxes), dtype=bool)


def sample_ids(ids: list[int], n: int, seed: int) -> list[int]:
    """A fixed random sample of ``n`` ids (all of them when n >= len), sorted."""
    return sorted(random.Random(seed).sample(sorted(ids), min(n, len(ids))))


def segment(model_path: str, device: str | None, files: dict[int, Path], cache: dict[int, np.ndarray]):
    """SAM boxes (unfiltered) of every image not in ``cache``; yields (image_id, boxes, seconds)."""
    from ultralytics import SAM

    model = SAM(model_path)
    for image_id, path in files.items():
        if image_id in cache:
            continue
        if not path.is_file():
            raise FileNotFoundError(f'image {image_id} not found: {path}')
        start = time.perf_counter()
        result = model(str(path), device=device, verbose=False)[0]
        masks = result.masks.data.cpu().numpy().astype(bool) if result.masks is not None else np.zeros((0, 1, 1), bool)
        boxes = np.array([b for b in (mask_box(m) for m in masks) if b is not None], dtype=np.float64).reshape(-1, 4)
        (orig_h, orig_w), (mask_h, mask_w) = result.orig_shape, masks.shape[1:]
        yield image_id, boxes * np.array([orig_w / mask_w, orig_h / mask_h] * 2), time.perf_counter() - start


def wilson(found: int, n: int, z: float = 1.96) -> tuple[float, float] | None:
    """95% Wilson interval of a proportion; None when n == 0."""
    if n == 0:
        return None
    p = found / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * ((p * (1 - p) / n + z * z / (4 * n * n)) ** 0.5) / (1 + z * z / n)
    return round(centre - half, 4), round(centre + half, 4)


def summarize(hits: list[bool]) -> dict[str, Any]:
    found = int(sum(hits))
    return {'objects': len(hits), 'found': found, 'recall': round(found / len(hits), 4) if hits else None,
            'ci95': wilson(found, len(hits))}


def gate_verdict(ci: tuple[float, float] | None, gate: float = GATE) -> str | None:
    """'pass' / 'fail' when the whole 95% interval is on one side of the gate, else 'undecided'."""
    if ci is None:
        return None
    return 'pass' if ci[0] >= gate else 'fail' if ci[1] < gate else 'undecided'


def main(argv: list[str] | None = None) -> dict[str, Any]:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('--miss', type=Path, required=True)
    ap.add_argument('--val', type=Path, required=True)
    ap.add_argument('--image-root', type=Path, required=True)
    ap.add_argument('--sam-model', required=True)
    ap.add_argument('--device')
    ap.add_argument('--control', type=int, default=200)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--miss-images', type=int, help='a fixed random sample (--seed) of N images with a miss')
    ap.add_argument('--limit', type=int, help='only the first N images (smoke run)')
    ap.add_argument('--out', type=Path, required=True)
    args = ap.parse_args(argv)

    val = load_json(args.val)
    images = {i['id']: i for i in val['images']}
    missed = defaultdict(list)
    for o in load_json(args.miss)['objects']:
        if o['kind'] == 'miss':
            missed[o['image_id']].append(o['box_xyxy'])
    if args.miss_images is not None:
        missed = {i: missed[i] for i in sample_ids(list(missed), args.miss_images, args.seed)}
    control = sample_ids(list(images), args.control, args.seed)
    wanted = sorted(set(missed) | set(control))[: args.limit]
    files = {i: args.image_root / images[i]['file_name'] for i in wanted}

    args.out.mkdir(parents=True, exist_ok=True)
    cache_path = args.out / 'sam_boxes.npz'
    cache = dict(np.load(cache_path)) if cache_path.is_file() else {}
    cache = {int(k): v for k, v in cache.items()}
    seconds = []
    for n, (image_id, boxes, sec) in enumerate(segment(args.sam_model, args.device, files, cache), 1):
        cache[image_id] = boxes
        seconds.append(sec)
        print(f'G0-SAM: {n}/{len(files)} image {image_id}: {len(boxes)} masks, {sec:.1f} s', flush=True)
        if n % 10 == 0:
            np.savez_compressed(cache_path, **{str(k): v for k, v in cache.items()})
    np.savez_compressed(cache_path, **{str(k): v for k, v in cache.items()})

    def kept(i: int) -> np.ndarray:
        return filter_boxes(cache[i], images[i]['width'] * images[i]['height'])

    gt = defaultdict(list)
    for a in val['annotations']:
        x, y, w, h = a['bbox']
        gt[a['image_id']].append([x, y, x + w, y + h])
    miss_hits = [bool(h) for i in wanted if i in missed for h in recall(np.array(missed[i]), kept(i))]
    control_hits = [bool(h) for i in wanted if i in control for h in recall(np.array(gt[i]), kept(i))]
    miss_summary = summarize(miss_hits)
    report = {'inputs': {'miss': str(args.miss), 'val': str(args.val), 'sam_model': args.sam_model,
                         'control': args.control, 'miss_images': args.miss_images, 'seed': args.seed,
                         'limit': args.limit,
                         'area_frac': [MIN_FRAC, MAX_FRAC], 'match_iou': MATCH_IOU},
              'images': len(wanted), 'miss': miss_summary, 'control': summarize(control_hits),
              'masks_per_image': round(float(np.mean([len(cache[i]) for i in wanted])), 1) if wanted else None,
              'kept_per_image': round(float(np.mean([len(kept(i)) for i in wanted])), 1) if wanted else None,
              'seconds_per_image': round(float(np.mean(seconds)), 2) if seconds else None,
              'gate': GATE, 'passed': None if args.limit else bool((miss_summary['recall'] or 0) >= GATE),
              'verdict': None if args.limit else gate_verdict(miss_summary['ci95'])}
    save_json(args.out / 'sam_recall.json', report, indent=1)
    return report


if __name__ == '__main__':
    print(json.dumps(main(), indent=1))
