"""G0-SAM (docs/ai/planning/2026-11-24-query-attention-plan.md, Task 0.3): the GT box of every missed object.

Same counting and matching as ``tools/error_breakdown.py`` (and only on the images it counts wrong, so the counts
per kind equal its ``errors_by_kind``); ``error_breakdown.json`` keeps only (kind, label) per image, not the box.
``tools/sam_recall.py`` then asks whether SAM finds these objects.

    python -m tools.miss_boxes --val inputs/val_b/val_full.json --pred runs/<run>/task_5/pred_val.npz \\
        --policy relearn/active/scored/<name>.json --task-config configs/relearn/task_config_relearn.json \\
        --out results/query_attn/r4_miss_boxes.json
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np

from autocheckout.io import load_json, save_json
from autocheckout.predictions import load_predictions
from autocheckout.taskcfg import TaskConfig
from tools.error_breakdown import gt_errors, image_parts, thresholds_of


def miss_objects(val: dict[str, Any], preds, thresholds: np.ndarray, nms_iou: float) -> list[dict[str, Any]]:
    """Every ``miss*`` object of the images counted wrong: image, file, kind, GT label and xyxy box."""
    files = {i['id']: i['file_name'] for i in val['images']}
    out = []
    for image_id, (g_labels, g_boxes), parts, right in image_parts(val, preds, thresholds, nms_iou):
        if right:
            continue
        _, errors = gt_errors(g_labels, g_boxes, *parts['counted'], *parts['low'], *parts['nms'])
        out += [{'image_id': image_id, 'file_name': files[image_id], 'kind': kind, 'label': label,
                 'box_xyxy': [float(v) for v in g_boxes[g]]}
                for g, kind, label, _ in errors if kind.startswith('miss')]
    return out


def main(argv: list[str] | None = None) -> dict[str, Any]:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('--val', type=Path, required=True)
    ap.add_argument('--pred', type=Path, required=True)
    ap.add_argument('--policy', type=Path, required=True)
    ap.add_argument('--task-config', type=Path, required=True)
    ap.add_argument('--out', type=Path, required=True)
    args = ap.parse_args(argv)
    thresholds, nms_iou = thresholds_of(load_json(args.policy), TaskConfig.load(args.task_config))
    objects = miss_objects(load_json(args.val), load_predictions(args.pred), thresholds, nms_iou)
    report = {'inputs': {'val': str(args.val), 'pred': str(args.pred), 'policy': str(args.policy),
                         'nms_iou': nms_iou},
              'by_kind': dict(Counter(o['kind'] for o in objects)),
              'images_with_miss': len({o['image_id'] for o in objects if o['kind'] == 'miss'}),
              'objects': objects}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    save_json(args.out, report, indent=1)
    return report


if __name__ == '__main__':
    r = main()
    print(json.dumps({k: v for k, v in r.items() if k != 'objects'}, indent=1))
