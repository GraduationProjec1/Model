import numpy as np

from tools.sam_recall import filter_boxes, gate_verdict, mask_box, recall, sample_ids, wilson


def test_mask_box_covers_the_mask_pixels():
    mask = np.zeros((10, 12), bool)
    mask[2:5, 3:8] = True
    assert mask_box(mask).tolist() == [3.0, 2.0, 8.0, 5.0]


def test_empty_mask_has_no_box():
    assert mask_box(np.zeros((4, 4), bool)) is None


def test_filter_keeps_boxes_inside_the_area_range():
    boxes = np.array([[0, 0, 1, 1], [0, 0, 10, 10], [0, 0, 100, 100]], float)
    kept = filter_boxes(boxes, image_area=100 * 100, min_frac=0.001, max_frac=0.5)
    assert kept.tolist() == [[0, 0, 10, 10]]


def test_recall_counts_gt_boxes_covered_at_iou_half():
    gt = np.array([[0, 0, 10, 10], [20, 20, 30, 30]], float)
    sam = np.array([[0, 0, 10, 9], [50, 50, 60, 60]], float)
    hit = recall(gt, sam, iou=0.5)
    assert hit.tolist() == [True, False]


def test_recall_without_sam_boxes_is_all_false():
    assert recall(np.array([[0, 0, 1, 1]], float), np.zeros((0, 4)), iou=0.5).tolist() == [False]


def test_sample_ids_is_fixed_by_seed_and_sorted():
    ids = list(range(100))
    first = sample_ids(ids, 10, seed=0)
    assert first == sample_ids(ids, 10, seed=0)
    assert first == sorted(first) and len(set(first)) == 10
    assert sample_ids(ids, 500, seed=0) == ids


def test_wilson_interval_brackets_the_proportion():
    lo, hi = wilson(63, 90)
    assert lo < 0.7 < hi and 0.59 < lo < 0.61 and 0.78 < hi < 0.80
    assert wilson(0, 0) is None
    assert wilson(10, 10)[1] == 1.0


def test_gate_verdict_needs_the_whole_interval_on_one_side():
    assert gate_verdict((0.75, 0.9)) == 'pass'
    assert gate_verdict((0.5, 0.69)) == 'fail'
    assert gate_verdict((0.6, 0.8)) == 'undecided'
    assert gate_verdict(None) is None
