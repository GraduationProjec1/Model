"""Q1 (docs/ai/planning/2026-11-24-query-attention-plan.md §5): two-stage + box refine of HF Deformable DETR.

The flags reach the model config; the encoder proposal loss counts; the classifier and box heads, which HF also
registers under `model.decoder`, are frozen as in the plain model (not by `--freeze decoder`); and the second pass
reuses the top-k proposals of the first.
"""

import pytest
import torch

import engine
import pdp_helpers
import runtime
from pdp_helpers import make_batch, make_trainer, pdp_args, use_tiny_detr

pytestmark = pytest.mark.slow

Q1 = ("--two_stage", "--with_box_refine")
# two-stage picks 300 encoder positions: 160 px gives 20² + 10² + 5² + 3² = 534 (96 px only 193)
IMAGE_SIZE = 160


def sub(tmp_path, name):
    path = tmp_path / name
    path.mkdir(exist_ok=True)
    return path


def trainer(tmp_path, monkeypatch, name, *extra, task_id=1):
    use_tiny_detr(monkeypatch)
    monkeypatch.setattr(pdp_helpers, "IMAGE_SIZE", IMAGE_SIZE)
    return make_trainer(pdp_args(sub(tmp_path, name), *extra), task_id=task_id)


def test_flags_reach_the_model(tmp_path, monkeypatch):
    model = trainer(tmp_path, monkeypatch, "q1", *Q1).model
    assert model.config.two_stage and model.config.with_box_refine
    assert hasattr(model.model, "enc_output") and len(model.class_embed) == model.config.decoder_layers + 1
    with torch.no_grad():
        out = model.eval()(**{k: v for k, v in make_batch([[0]]).items() if k != "labels"}, train=False)
    assert out.logits.shape[1] == model.config.two_stage_num_proposals


def test_without_flags_the_model_is_unchanged(tmp_path, monkeypatch):
    model = trainer(tmp_path, monkeypatch, "off").model
    assert not model.config.two_stage and not model.config.with_box_refine
    assert not hasattr(model.model, "enc_output")


def test_two_stage_needs_box_refine(tmp_path, monkeypatch):
    with pytest.raises(ValueError, match="with_box_refine"):
        trainer(tmp_path, monkeypatch, "bad", "--two_stage")


def test_two_stage_rejects_query_proposals(tmp_path, monkeypatch):
    with pytest.raises(ValueError, match="query_proposals"):
        trainer(tmp_path, monkeypatch, "bad", *Q1, "--local_query", "0", "--query_proposals", "20")


def test_checkpoint_architecture_cannot_be_changed_by_the_flags(tmp_path, monkeypatch):
    old = trainer(tmp_path, monkeypatch, "old", *Q1)
    path = tmp_path / "task_final.pth"
    old.save_task_final(str(path))
    saved = runtime.checkpoint_runtime(str(path))
    runtime.validate_runtime(pdp_args(sub(tmp_path, "same"), *Q1), saved)
    with pytest.raises(ValueError, match="two_stage"):
        runtime.validate_runtime(pdp_args(sub(tmp_path, "plain")), saved)


def test_encoder_proposal_loss_is_logged_and_trains_the_proposal_layers(tmp_path, monkeypatch):
    t = trainer(tmp_path, monkeypatch, "q1", *Q1, "--ddl_lambda", "0")
    t.train()
    loss, loss_dict = t.common_step(make_batch([[0, 1], [2]]), 0)
    assert {"loss_ce_enc", "loss_bbox_enc", "loss_giou_enc"} <= set(loss_dict)
    assert set(loss_dict) <= set(engine.LOSS_SHORT_NAMES)
    loss.backward()
    assert t.model.model.enc_output.weight.grad.abs().sum() > 0


@pytest.mark.parametrize("shared", [0, 1])
def test_heads_freeze_as_in_the_plain_model(tmp_path, monkeypatch, shared):
    t = trainer(tmp_path, monkeypatch, f"q1_{shared}", *Q1, "--freeze_shared_after_task1", str(shared), task_id=2)
    grads = dict(t.model.named_parameters(remove_duplicate=False))
    heads = [n for n in grads if n.startswith("class_embed.")]
    boxes = [n for n in grads if n.startswith("bbox_embed.")]
    layers = [n for n in grads if ".decoder.layers." in n]
    assert heads and all(grads[n].requires_grad for n in heads)
    assert boxes and all(grads[n].requires_grad != bool(shared) for n in boxes)
    assert layers and not any(grads[n].requires_grad for n in layers)


def test_objectness_column_of_the_encoder_head_stays_fixed_after_task_1(tmp_path, monkeypatch):
    t = trainer(tmp_path, monkeypatch, "q1", *Q1, "--ddl_lambda", "0", task_id=2)
    t.model.model.prompts.init_task_prompts()
    t.train()
    loss, _ = t.common_step(make_batch([[3, 4], [4]]), 0)
    loss.backward()
    t.on_after_backward()
    head = t.model.class_embed[-1]
    assert t.PREV_INTRODUCED_CLS > 0
    assert head.weight.grad[0].abs().sum() == 0 and head.bias.grad[0] == 0


def test_training_second_pass_gets_the_top_k_of_the_first(tmp_path, monkeypatch):
    """In train mode the encoder runs twice (dropout): the second pass must not pick its own top-k."""
    t = trainer(tmp_path, monkeypatch, "q1", *Q1, "--ddl_lambda", "0", task_id=2)
    t.model.model.prompts.init_task_prompts()
    t.train()
    calls, forward = [], t.model.forward

    def recording(*args, **kwargs):
        out = forward(*args, **kwargs)
        calls.append((kwargs.get("proposals"), out.proposal_boxes))
        return out

    monkeypatch.setattr(t.model, "forward", recording)
    t.common_step(make_batch([[0, 3], [4]]), 0)
    (given_1, made_1), (given_2, made_2) = calls
    assert given_1 is None and made_1 is not None
    assert torch.equal(given_2, made_1) and torch.equal(made_2, made_1)
