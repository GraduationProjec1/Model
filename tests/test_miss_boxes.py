from collections import Counter

import numpy as np

from autocheckout.predictions import Predictions
from tools.error_breakdown import breakdown
from tools.miss_boxes import miss_objects


def b(x):
    return [x, 0, x + 10, 10]


def val_of(images):
    """``images``: {image_id: [(label, xyxy), ...]} -> COCO dict (bbox as xywh)."""
    anns = [{'id': k, 'image_id': i, 'category_id': c, 'bbox': [x1, y1, x2 - x1, y2 - y1]}
            for k, (i, (c, (x1, y1, x2, y2))) in enumerate((i, o) for i, objs in images.items() for o in objs)]
    return {'images': [{'id': i, 'file_name': f'val2019/{i}.jpg', 'level': 'easy'} for i in images],
            'annotations': anns}


def preds_of(rows):
    """``rows``: [(image_id, query, label, score, xyxy), ...]."""
    image_id, query, label, score, boxes = zip(*rows)
    return Predictions(image_id, query, label, score, boxes)


def test_names_each_missed_object_with_its_box():
    val = val_of({1: [(0, b(0)), (1, b(20)), (2, b(40))]})
    preds = preds_of([(1, 0, 0, 0.9, b(0)), (1, 1, 1, 0.2, b(20))])
    out = miss_objects(val, preds, np.full(3, 0.5), 0.5)
    assert sorted((o['kind'], o['label'], tuple(o['box_xyxy'])) for o in out) == [
        ('miss', 2, tuple(map(float, b(40)))), ('miss_threshold', 1, tuple(map(float, b(20))))]
    assert {o['image_id'] for o in out} == {1}
    assert {o['file_name'] for o in out} == {'val2019/1.jpg'}


def test_skips_images_counted_right():
    val = val_of({1: [(0, b(0))], 2: [(0, b(0))]})
    preds = preds_of([(1, 0, 0, 0.9, b(0))])
    assert [o['image_id'] for o in miss_objects(val, preds, np.full(1, 0.5), 0.5)] == [2]


def test_counts_agree_with_breakdown():
    rng = np.random.default_rng(0)
    images, rows = {}, []
    for i in range(30):
        images[i] = [(int(c), b(int(x))) for c, x in zip(rng.integers(0, 3, 4), rng.integers(0, 60, 4))]
        for q in range(int(rng.integers(0, 6))):
            rows.append((i, q, int(rng.integers(0, 3)), float(rng.random()), b(int(rng.integers(0, 60)))))
    val, preds, thr = val_of(images), preds_of(rows), np.full(3, 0.4)
    kinds = breakdown(val, preds, thr, 0.5, set())['errors_by_kind']
    found = Counter(o['kind'] for o in miss_objects(val, preds, thr, 0.5))
    assert found == Counter({k: v for k, v in kinds.items() if k.startswith('miss')})
