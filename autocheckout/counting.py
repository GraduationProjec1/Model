"""Product-counting metrics (V3, plan section 6.5), matching the RPC leaderboard tool
(``rpctool``, https://github.com/RPC-Dataset/RPC-Leaderboard, ``evaluate_v1/evaluate.py``).

``rpctool`` is not installed here (it depends on ``boxx``, which we were told not to
install); the score formulas below are a direct transcription of
``rpctool/evaluate_v1/evaluate.py``'s ``score1``/``score2``/``score4``/``score5``, cross
checked in ``tests/test_counting.py`` against a second transcription kept in the test file.

Per image and class, the predicted count is the number of ``top1_per_query()`` rows with
score >= threshold (one label per physical query/object, per docs/data_preprocessing/formats.md section 5);
the GT count comes from the annotation. Only learned classes (label < seen_classes) are
counted on both sides -- unlearned GT objects are ignored entirely, and mid-run cAcc is
therefore always computed on the SKUs learned so far, never on the full 200.

Deviation from rpctool: rpctool always evaluates all K=200 RPC classes, each guaranteed to
have GT somewhere in the (fixed, full) split it runs on, so ``score4``/``score5``'s
per-class average over K never divides by zero. Here K is the number of *learned* classes,
which can be small (e.g. stage 1 of a 5-task config) and is not guaranteed to have every
class present with a positive count in every image subset we evaluate (e.g. a single
level). Classes with zero total GT in the evaluated subset are therefore excluded from the
``mCCD``/``mCIoU`` class averages (averaged over the classes that do have GT, ``K_eff``)
instead of producing a division by zero; ``cAcc`` and ``ACD`` are unaffected by this since
they do not divide per class. This choice, and both ``K`` and ``K_eff``, are recorded in
every score dict so a reader can see when it applies.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
from pycocotools.coco import COCO

from autocheckout.cl_metrics import box_iou, load_coco
from autocheckout.predictions import Predictions

THRESHOLD_GRID: tuple[float, ...] = tuple(round(0.05 + 0.01 * i, 2) for i in range(91))

TIE_BREAK_NOTE = "ties broken by the smallest threshold that reaches the maximum cAcc"

ZERO_GT_NOTE = (
    "classes with zero GT in the evaluated image subset are excluded from the mCCD/mCIoU "
    "class averages (divided by K_eff, not K); cAcc and ACD are unaffected"
)


def dedup_detections(preds: Predictions, iou_threshold: float) -> Predictions:
    """One detection per physical object: class-agnostic greedy NMS per image on the top-1-per-query rows,
    highest score first (counting option, 30/09). DETR models are meant to need no NMS, but a model trained
    on duplicate pseudo-labels reports some objects twice (F14). Keep all scores so a custom
    calibration grid can include values below 0.05. Score ties prefer the smaller query, then label."""
    if not np.isfinite(iou_threshold) or not 0 < iou_threshold <= 1:
        raise ValueError("NMS IoU must be in (0, 1]")
    top1 = preds.top1_per_query()
    if len(top1) == 0:
        return top1
    keep = np.zeros(len(top1), dtype=bool)
    order = np.lexsort((top1.label, top1.query, -top1.score, top1.image_id))
    image_ids = top1.image_id[order]
    starts = np.flatnonzero(np.r_[True, image_ids[1:] != image_ids[:-1]])
    for start, end in zip(starts, np.r_[starts[1:], len(order)], strict=True):
        rows = order[start:end]
        ious = box_iou(top1.boxes[rows], top1.boxes[rows])
        suppressed = np.zeros(len(rows), dtype=bool)
        for i in range(len(rows)):
            if not suppressed[i]:
                keep[rows[i]] = True
                suppressed |= ious[i] >= iou_threshold
    return top1.subset(keep)


def drop_unlearned(coco_gt: COCO, preds: Predictions, seen: int,
                   iou_threshold: float) -> tuple[COCO, Predictions]:
    """cAcc-M2 view (synthetic v2, D16): the images with at least one learned object (label < ``seen``), and
    the top-1-per-query rows of those images minus every row with IoU >= ``iou_threshold`` against an
    object of a class not learned yet. Products the shop does not sell yet are not on the counter, so a
    model that never saw them is not charged for what it reports on them."""
    if not np.isfinite(iou_threshold) or not 0 < iou_threshold <= 1:
        raise ValueError("unlearned IoU must be in (0, 1]")
    anns = coco_gt.dataset.get("annotations", [])
    kept = {ann["image_id"] for ann in anns if ann["category_id"] < seen}
    view = load_coco({**coco_gt.dataset, "images": [img for img in coco_gt.dataset["images"] if img["id"] in kept],
                      "annotations": [ann for ann in anns if ann["image_id"] in kept]})
    top1 = preds.top1_per_query()
    keep = np.isin(top1.image_id, list(kept))
    for image_id in kept:
        unlearned = [ann["bbox"] for ann in view.imgToAnns[image_id] if ann["category_id"] >= seen]
        rows = np.flatnonzero(top1.image_id == image_id)
        if unlearned and len(rows):
            gt = np.array(unlearned, dtype=np.float64)
            gt[:, 2:] += gt[:, :2]
            keep[rows[box_iou(top1.boxes[rows], gt).max(axis=1) >= iou_threshold]] = False
    return view, top1.subset(keep)


def gt_counts(coco_gt: COCO, image_ids: Sequence[int], labels: Sequence[int]) -> np.ndarray:
    """``counts[i, c]`` = number of GT objects of ``labels[c]`` in ``image_ids[i]``."""
    label_index = {label: c for c, label in enumerate(labels)}
    img_index = {image_id: i for i, image_id in enumerate(image_ids)}
    counts = np.zeros((len(image_ids), len(labels)), dtype=np.int64)
    for ann in coco_gt.dataset.get("annotations", []):
        c = label_index.get(ann["category_id"])
        i = img_index.get(ann["image_id"])
        if c is not None and i is not None:
            counts[i, c] += 1
    return counts


def pred_counts(
    preds: Predictions, image_ids: Sequence[int], labels: Sequence[int], threshold: float
) -> np.ndarray:
    """``counts[i, c]`` = number of top1-per-query detections of ``labels[c]`` in
    ``image_ids[i]`` with score >= ``threshold``."""
    return count_matrix(preds.top1_per_query(), image_ids, labels, threshold)


def count_matrix(
    top1: Predictions, image_ids: Sequence[int], labels: Sequence[int], threshold: float | np.ndarray
) -> np.ndarray:
    """Like ``pred_counts`` for rows that are already one per query (``top1_per_query()``), so
    threshold sweeps compute the top-1 rows once. ``threshold`` is one score threshold, or an array indexed by
    label (one threshold per task group, ``label_thresholds``)."""
    counts = np.zeros((len(image_ids), len(labels)), dtype=np.int64)
    if len(top1) == 0 or len(image_ids) == 0 or len(labels) == 0:
        return counts
    image_ids_arr = np.asarray(image_ids, dtype=np.int64)
    labels_arr = np.asarray(labels, dtype=np.int64)
    image_order = np.argsort(image_ids_arr)
    label_order = np.argsort(labels_arr)
    if np.ndim(threshold):
        # labels past the array (a later task's, not in ``labels``) are dropped below anyway: never counted
        vector = np.asarray(threshold)
        inside = top1.label < len(vector)
        keep = inside & (top1.score >= vector[np.where(inside, top1.label, 0)])
    else:
        keep = top1.score >= threshold
    rows_img, rows_label = top1.image_id[keep], top1.label[keep].astype(np.int64)
    i = np.clip(np.searchsorted(image_ids_arr, rows_img, sorter=image_order), 0, len(image_ids_arr) - 1)
    c = np.clip(np.searchsorted(labels_arr, rows_label, sorter=label_order), 0, len(labels_arr) - 1)
    found = (image_ids_arr[image_order[i]] == rows_img) & (labels_arr[label_order[c]] == rows_label)
    np.add.at(counts, (image_order[i[found]], label_order[c[found]]), 1)
    return counts


def counting_scores(pred: np.ndarray, gt: np.ndarray) -> dict[str, float]:
    """cAcc, ACD, mCCD, mCIoU, transcribed from rpctool (see module docstring). ``pred`` and
    ``gt`` are (n_images, n_classes) count matrices, aligned by row and column."""
    n_images, k = gt.shape
    if n_images == 0:
        return {"cAcc": float("nan"), "ACD": float("nan"), "mCCD": float("nan"), "mCIoU": float("nan"),
                "K": k, "K_eff": 0}

    cacc = float(np.mean(np.all(pred == gt, axis=1)))
    acd = float(np.sum(np.abs(pred - gt)) / n_images)

    class_gt = gt.sum(axis=0)
    has_gt = class_gt > 0
    k_eff = int(has_gt.sum())
    if k_eff:
        class_cd = np.abs(pred - gt).sum(axis=0)
        mccd = float(np.sum(class_cd[has_gt] / class_gt[has_gt]) / k_eff)
        class_min = np.minimum(pred, gt).sum(axis=0)
        class_max = np.maximum(pred, gt).sum(axis=0)
        mciou = float(np.sum(class_min[has_gt] / class_max[has_gt]) / k_eff)
    else:
        mccd = float("nan")
        mciou = float("nan")

    return {"cAcc": cacc, "ACD": acd, "mCCD": mccd, "mCIoU": mciou, "K": k, "K_eff": k_eff}


def class_group_scores(pred: np.ndarray, gt: np.ndarray) -> dict[str, float]:
    """mCCD and mCCS over the classes (columns) given, as IncreACO (WACV 2021, eq. 11-12) reports them
    separately for old and new classes. mCCS = per class sum(pred) / sum(gt), averaged: 1 means as many
    objects counted as there are; below 1, the model counts too few. Classes with zero GT are excluded,
    as in ``counting_scores``."""
    class_gt = gt.sum(axis=0)
    has_gt = class_gt > 0
    k_eff = int(has_gt.sum())
    if not k_eff:
        return {"mCCD": float("nan"), "mCCS": float("nan"), "K": gt.shape[1], "K_eff": 0}
    mccd = float(np.mean(np.abs(pred - gt).sum(axis=0)[has_gt] / class_gt[has_gt]))
    mccs = float(np.mean(pred.sum(axis=0)[has_gt] / class_gt[has_gt]))
    return {"mCCD": mccd, "mCCS": mccs, "K": gt.shape[1], "K_eff": k_eff}


def select_threshold(
    coco_gt: COCO, preds: Predictions, labels: Sequence[int], thresholds: Sequence[float] = THRESHOLD_GRID
) -> tuple[float, dict[str, float]]:
    """Grid search maximising cAcc (plan section 6.5, V3). Deterministic tie-break: the
    smallest threshold that reaches the maximum cAcc (thresholds are scanned ascending and
    only a strictly larger cAcc replaces the current best)."""
    thresholds = validated_grid(thresholds, "threshold grid")
    image_ids = sorted(coco_gt.getImgIds())
    if not image_ids:
        raise ValueError("calibration needs a nonempty validation image set")
    gt = gt_counts(coco_gt, image_ids, labels)
    top1 = preds.top1_per_query()
    best_threshold, best_scores = None, None
    for threshold in thresholds:
        scores = counting_scores(count_matrix(top1, image_ids, labels, threshold), gt)
        if best_scores is None or scores["cAcc"] > best_scores["cAcc"]:
            best_threshold, best_scores = float(threshold), scores
    return best_threshold, best_scores


def label_thresholds(groups: Sequence[Sequence[int]], thresholds: Sequence[float]) -> np.ndarray:
    """Per-label threshold array from one threshold per group of labels (the classes of each task)."""
    result = np.full(max(max(g) for g in groups) + 1, np.inf)
    for group, threshold in zip(groups, thresholds, strict=True):
        result[list(group)] = threshold
    return result


def select_group_thresholds(
    coco_gt: COCO, preds: Predictions, groups: Sequence[Sequence[int]], thresholds: Sequence[float] = THRESHOLD_GRID,
    max_passes: int = 10, tie_break: str = "smallest",
) -> tuple[list[float], dict[str, float]]:
    """FULL-SYN F0.5 (synthetic v2 D8): one score threshold per task group, maximising cAcc on validation.

    Classes learned early are forgotten little by little and get lower scores than new ones, so one threshold
    undercounts one group or overcounts the other. Coordinate ascent from the best single threshold: each group in
    turn takes the grid value with the highest cAcc, the others fixed; with ``tie_break="smallest"`` (default) only
    a strictly higher cAcc replaces the current value (ties keep the smaller threshold). With ``tie_break="midpoint"``
    ties prefer lower ACD and then the midpoint of the tied plateau, avoiding noisy low-threshold collapses on small
    calibration sets. With one group and ``tie_break="smallest"`` this is ``select_threshold``."""
    if tie_break not in ("smallest", "midpoint"):
        raise ValueError(f"tie_break must be 'smallest' or 'midpoint', got {tie_break!r}")
    thresholds = validated_grid(thresholds, "threshold grid")
    labels = sorted(label for group in groups for label in group)
    image_ids = sorted(coco_gt.getImgIds())
    return _select_group_thresholds_on_ids(coco_gt, preds, groups, labels, image_ids, thresholds, max_passes, tie_break)


def _select_group_thresholds_on_ids(
    coco_gt: COCO,
    preds: Predictions,
    groups: Sequence[Sequence[int]],
    labels: Sequence[int],
    image_ids: Sequence[int],
    thresholds: Sequence[float],
    max_passes: int = 10,
    tie_break: str = "smallest",
) -> tuple[list[float], dict[str, float]]:
    if not image_ids:
        raise ValueError("calibration needs a nonempty validation image set")
    gt = gt_counts(coco_gt, image_ids, labels)
    top1 = preds.top1_per_query()

    def score(vector):
        return counting_scores(count_matrix(top1, image_ids, labels, label_thresholds(groups, vector)), gt)

    def pick_best(candidates: list[tuple[float, dict[str, float]]]) -> tuple[float, dict[str, float]]:
        max_cacc = max(s["cAcc"] for _, s in candidates)
        tied = [(t, s) for t, s in candidates if s["cAcc"] >= max_cacc - 1e-12]
        if tie_break == "smallest":
            return tied[0]
        min_acd = min(s["ACD"] for _, s in tied)
        best_tied = [(t, s) for t, s in tied if s["ACD"] <= min_acd + 1e-12]
        return best_tied[len(best_tied) // 2]

    single_cands = [(float(t), counting_scores(count_matrix(top1, image_ids, labels, float(t)), gt)) for t in thresholds]
    single, best_scores = pick_best(single_cands)
    best = [single] * len(groups)
    for _ in range(max_passes):
        changed = False
        for g in range(len(groups)):
            if tie_break == "smallest":
                for threshold in thresholds:
                    candidate = [*best[:g], threshold, *best[g + 1:]]
                    scores = score(candidate)
                    if scores["cAcc"] > best_scores["cAcc"]:
                        best, best_scores, changed = candidate, scores, True
            else:
                cands = [(float(t), score([*best[:g], float(t), *best[g + 1:]])) for t in thresholds]
                chosen_t, chosen_scores = pick_best(cands)
                if chosen_t != best[g] and (
                    chosen_scores["cAcc"] > best_scores["cAcc"] + 1e-12
                    or (abs(chosen_scores["cAcc"] - best_scores["cAcc"]) <= 1e-12
                        and chosen_scores["ACD"] < best_scores["ACD"] - 1e-12)
                ):
                    best = [*best[:g], chosen_t, *best[g + 1:]]
                    best_scores = chosen_scores
                    changed = True
        if not changed:
            break
    return best, best_scores


def select_group_thresholds_robust(
    coco_gt: COCO,
    preds: Predictions,
    groups: Sequence[Sequence[int]],
    thresholds: Sequence[float] = THRESHOLD_GRID,
    folds: int = 5,
    min_threshold: float = 0.18,
    seed: int = 0,
    max_passes: int = 10,
) -> tuple[list[float], dict[str, float]]:
    """Stabilised per-task threshold selection on small calib sets: filters ``t >= min_threshold``, uses
    midpoint/ACD tie-breaking, and averages across K-fold subsets (per-group median snapped to grid)."""
    if folds < 1:
        raise ValueError(f"folds must be >= 1, got {folds}")
    grid = validated_grid(thresholds, "threshold grid")
    filtered = [t for t in grid if t >= min_threshold - 1e-12] or grid
    labels = sorted(label for group in groups for label in group)
    image_ids = sorted(coco_gt.getImgIds())
    if not image_ids:
        raise ValueError("calibration needs a nonempty validation image set")
    if folds == 1 or len(image_ids) < folds:
        return _select_group_thresholds_on_ids(
            coco_gt, preds, groups, labels, image_ids, filtered, max_passes, tie_break="midpoint"
        )
    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(image_ids))
    chunks = np.array_split(perm, folds)
    fold_vectors: list[list[float]] = []
    for k in range(folds):
        val_idx = set(chunks[k].tolist())
        train_ids = [image_ids[i] for i in range(len(image_ids)) if i not in val_idx]
        vec, _ = _select_group_thresholds_on_ids(
            coco_gt, preds, groups, labels, train_ids, filtered, max_passes, tie_break="midpoint"
        )
        fold_vectors.append(vec)
    arr = np.asarray(fold_vectors, dtype=np.float64)
    medians = np.median(arr, axis=0)
    snapped = [float(min(filtered, key=lambda t: abs(t - m))) for m in medians]
    gt = gt_counts(coco_gt, image_ids, labels)
    scores = counting_scores(count_matrix(preds.top1_per_query(), image_ids, labels, label_thresholds(groups, snapped)), gt)
    return snapped, scores


def validated_grid(values: Sequence[float], name: str) -> list[float]:
    """Finite probability/IoU candidates in ascending order, with duplicates removed."""
    grid = sorted(set(float(value) for value in values))
    if not grid or not all(np.isfinite(value) and 0 <= value <= 1 for value in grid):
        raise ValueError(f"{name} must be nonempty with finite values in [0, 1]")
    return grid


def scores_by_level(
    coco_gt: COCO, preds: Predictions, labels: Sequence[int], threshold: float
) -> dict[str, dict[str, float]]:
    """Counting scores at a fixed threshold, overall and broken down by ``images[].level``."""
    all_images = coco_gt.getImgIds()
    top1 = preds.top1_per_query()
    result = {"overall": counting_scores(count_matrix(top1, all_images, labels, threshold),
                                          gt_counts(coco_gt, all_images, labels))}
    for level in ("easy", "medium", "hard"):
        level_images = [i for i in all_images if coco_gt.imgs[i].get("level") == level]
        result[level] = counting_scores(count_matrix(top1, level_images, labels, threshold),
                                         gt_counts(coco_gt, level_images, labels))
    return result


def oracle_by_level(coco_gt: COCO, preds: Predictions, labels: Sequence[int]) -> dict[str, dict[str, Any]]:
    """rpctool-style oracle: threshold searched on the evaluated subset itself ("looking at
    the answer"), reported per level plus overall -- for leaderboard comparison only."""
    all_images = coco_gt.getImgIds()
    subsets = {"overall": all_images}
    for level in ("easy", "medium", "hard"):
        subsets[level] = [i for i in all_images if coco_gt.imgs[i].get("level") == level]

    top1 = preds.top1_per_query()
    result: dict[str, dict[str, Any]] = {}
    for name, image_ids in subsets.items():
        gt = gt_counts(coco_gt, image_ids, labels)
        best_threshold, best_scores = None, None
        for threshold in THRESHOLD_GRID:
            scores = counting_scores(count_matrix(top1, image_ids, labels, threshold), gt)
            if best_scores is None or scores["cAcc"] > best_scores["cAcc"]:
                best_threshold, best_scores = float(threshold), scores
        result[name] = {"threshold": best_threshold, **best_scores}
    return result
