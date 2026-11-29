"""Unit and end-to-end CPU tests for Decoupled Continual Object Detection (Tier 3)
and the unified 3-tier variant recipe (r4_lora_all_g3)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image

from autocheckout.continual_roi import (
    ContinualCropModel,
    CosineClassifier,
    collect_background_crops,
    compute_cl_metrics,
    compute_prototypes_from_embeddings,
    select_exemplars_herding,
)
from autocheckout.roi_refine import CropRecord, build_crop_records
from autocheckout.taskcfg import TaskConfig
from tests.coco_helpers import make_ann, make_gt, make_image
from tools.continual_roi_train import run_continual_training
from tools.eval_decoupled import compute_agnostic_recall, predict_decoupled
from tools.make_agnostic_dataset import build_agnostic_dataset


def _make_tiny_4class_dataset(tmp_path: Path):
    """Create 12 tiny RGB images (3 per class, 4 classes with distinct colors):
    train = ids 1..8 (2 per class), calib = ids 9..10, val_b = ids 11..12."""
    img_dir = tmp_path / "val2019"
    img_dir.mkdir(exist_ok=True)
    colors = {
        0: (220, 20, 20),
        1: (20, 220, 20),
        2: (20, 20, 220),
        3: (220, 220, 20),
    }
    images, anns = [], []
    ann_id = 1
    # ids 1..8: classes [0,0,1,1,2,2,3,3]; ids 9..12: classes [0,2,1,3]
    cls_seq = [0, 0, 1, 1, 2, 2, 3, 3, 0, 2, 1, 3]
    for idx, cls in enumerate(cls_seq, start=1):
        fname = f"im_{idx}.jpg"
        Image.new("RGB", (64, 64), color=colors[cls]).save(img_dir / fname)
        images.append({**make_image(idx), "file_name": fname, "width": 64, "height": 64})
        anns.append(make_ann(ann_id, idx, cls, [8, 8, 48, 48]))
        ann_id += 1
    coco = make_gt(images=images, annotations=anns, num_labels=4)
    return coco, list(range(1, 9)), [9, 10], [11, 12]


def test_make_agnostic_dataset_maps_all_labels_to_zero_and_blocks_leakage(tmp_path):
    coco, train_ids, calib_ids, valb_ids = _make_tiny_4class_dataset(tmp_path)

    with pytest.raises(ValueError, match="data leakage"):
        build_agnostic_dataset(
            val_full=coco, val_img_root=tmp_path,
            train_real_ids=train_ids + [calib_ids[0]], calib_ids=calib_ids, valb_ids=valb_ids,
            out_dir=tmp_path / "bad_out",
        )

    out = tmp_path / "agnostic_out"
    summary = build_agnostic_dataset(
        val_full=coco, val_img_root=tmp_path,
        train_real_ids=train_ids, calib_ids=calib_ids, valb_ids=valb_ids,
        out_dir=out,
    )
    assert summary["train"]["images"] == 8 and summary["train"]["boxes"] == 8
    assert summary["val_calib"]["images"] == 2 and summary["val_b_overlap"] == 0
    assert (out / "dataset.yaml").is_file()
    lbl_files = list((out / "labels/train").glob("*.txt"))
    assert len(lbl_files) == 8
    for lf in lbl_files:
        for line in lf.read_text().strip().splitlines():
            assert line.startswith("0 ")


def test_cosine_classifier_add_classes_preserves_old_logits_bitwise():
    torch.manual_seed(0)
    head = CosineClassifier(in_features=16, num_classes=3, scale=20.0, margin=0.2)
    head.eval()
    x = torch.randn(4, 16)
    old_weight = head.weight.detach().clone()
    old_logits = head(x).detach().clone()

    head.add_classes(torch.randn(2, 16))
    assert head.num_classes == 5
    assert torch.equal(head.weight[:3], old_weight)
    new_logits = head(x)
    assert torch.allclose(new_logits[:, :3], old_logits, atol=1e-5)

    # ArcFace margin reduces the target logit during training only
    head.train()
    targets = torch.tensor([0, 1, 2, 4])
    logits_no_margin = head(x, targets=None)
    logits_with_margin = head(x, targets=targets)
    for row, tgt in enumerate(targets.tolist()):
        assert logits_with_margin[row, tgt] < logits_no_margin[row, tgt]


def test_herding_and_background_collection_and_cl_metrics(tmp_path):
    coco, train_ids, _, _ = _make_tiny_4class_dataset(tmp_path)
    records = build_crop_records(coco, tmp_path, train_ids, num_classes=4)
    rng = np.random.default_rng(0)
    embs = rng.normal(size=(len(records), 8)).astype(np.float32)
    embs /= np.linalg.norm(embs, axis=1, keepdims=True)

    exemplars = select_exemplars_herding(records, embs, per_class=1)
    assert len(exemplars) == 4
    assert sorted(r.label for r in exemplars) == [0, 1, 2, 3]

    # Background crop collection: one overlapping GT box (ignored) + one disjoint box (kept)
    pred_boxes = {
        1: np.array([[8.0, 8.0, 56.0, 56.0], [0.0, 0.0, 6.0, 6.0]], dtype=np.float32),
    }
    bg = collect_background_crops(pred_boxes, coco, tmp_path, bg_label=4, iou_thresh=0.30)
    assert len(bg) == 1 and bg[0].label == 4 and bg[0].image_id == 1

    # CL metrics check
    metrics = compute_cl_metrics([[0.90, None], [0.85, 0.80]])
    assert metrics["ACC"] == pytest.approx(0.825)
    assert metrics["Forgetting"] == pytest.approx(0.05)
    assert metrics["BWT"] == pytest.approx(-0.05)


@pytest.mark.parametrize("mode", ["prototype", "replay_kd"])
def test_continual_training_2_tasks_and_decoupled_eval_end_to_end(tmp_path, mode):
    coco, train_ids, calib_ids, valb_ids = _make_tiny_4class_dataset(tmp_path)
    all_train = build_crop_records(coco, tmp_path, train_ids, num_classes=4)
    all_eval = build_crop_records(coco, tmp_path, calib_ids + valb_ids, num_classes=4)

    task_classes = [[0, 1], [2, 3]]
    task_train = [[r for r in all_train if r.label in set(c)] for c in task_classes]
    task_eval = [[r for r in all_eval if r.label in set(c)] for c in task_classes]

    model, summary = run_continual_training(
        task_train, task_eval, task_classes,
        mode=mode, arch="tiny_test", pretrained=False,
        include_background=True, img_size=32,
        epochs_task1=2, epochs_inc=2, batch_size=4,
        exemplars_per_class=2, num_workers=0, device="cpu", seed=0,
    )
    assert summary["final_fg_classes"] == 4
    assert model.include_background and model.bg_class_index == 4
    assert len(summary["acc_matrix"]) == 2
    assert "ACC" in summary["cl_metrics"] and "Forgetting" in summary["cl_metrics"]

    # Stage-1 recall + decoupled prediction
    eval_ids = calib_ids + valb_ids
    p_img = np.array(eval_ids, dtype=np.int64)
    p_box = np.tile(np.array([[8.0, 8.0, 56.0, 56.0]], dtype=np.float32), (len(eval_ids), 1))
    p_scr = np.full(len(eval_ids), 0.9, dtype=np.float32)

    recall = compute_agnostic_recall({i: p_box[k : k + 1] for k, i in enumerate(eval_ids)}, coco, valb_ids, seen_classes=4)
    assert recall["recall_at_iou"] == pytest.approx(1.0)

    preds = predict_decoupled(
        p_img, p_box, p_scr, coco, tmp_path, model,
        min_obj_score=0.1, img_size=32, batch_size=2, device="cpu",
    )
    assert preds.meta["producer"] == "decoupled_cl"
    assert np.all(preds.label < 4)


def test_tier2_lora_all_g3_variant_recipe():
    from autocheckout import update_model as um

    recipe = um.VARIANTS[um._kind("al_margin_k_B500_r4_lora_all_g3")]
    assert recipe["decoder_lora_rank"] == 8
    assert recipe["decoder_lora_alpha"] == 16.0
    assert recipe["logit_kd"] == 1.0
    assert recipe["group_neg_weight"] == 3.0
    assert recipe["train_rows"] == "all"
    assert recipe["new_params_extra"] == "lora_A,lora_B"
