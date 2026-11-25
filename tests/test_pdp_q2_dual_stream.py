"""Q2 (docs/ai/planning/2026-11-24-query-attention-plan.md §6): two streams in the decoder cross-attention.

With --dual_stream 1 the sampling offsets (where to look) come from the position embedding of the query only, and
the attention weights (which sampled point matters) from its content only; off, both come from their sum as in
Deformable DETR. Same two Linear layers, so the parameters and the checkpoint keys do not change.
"""

import pytest
import torch

import runtime
from models.configuration_deformable_detr import DeformableDetrConfig
from models.modeling_deformable_detr import DeformableDetrMultiscaleDeformableAttention
from pdp_helpers import make_trainer, pdp_args, use_tiny_detr

D, HEADS, POINTS, QUERIES = 32, 4, 2, 5
SHAPES = torch.tensor([[4, 4], [2, 2]])


def attention(dual_stream):
    torch.manual_seed(0)
    config = DeformableDetrConfig(d_model=D, num_feature_levels=2, disable_custom_kernels=True)
    module = DeformableDetrMultiscaleDeformableAttention(config, num_heads=HEADS, n_points=POINTS,
                                                         dual_stream=dual_stream)
    for p in module.parameters():
        torch.nn.init.normal_(p, std=0.1)
    return module.eval()


def inputs(seed=1):
    g = torch.Generator().manual_seed(seed)
    memory = torch.randn(2, int(SHAPES.prod(1).sum()), D, generator=g)
    return dict(hidden_states=torch.randn(2, QUERIES, D, generator=g),
                position_embeddings=torch.randn(2, QUERIES, D, generator=g),
                encoder_hidden_states=memory, reference_points=torch.rand(2, QUERIES, 2, 2, generator=g),
                spatial_shapes=SHAPES, level_start_index=torch.tensor([0, 16]))


def linear_inputs(module, **kwargs):
    seen = {}
    hooks = [getattr(module, n).register_forward_hook(lambda m, a, o, n=n: seen.__setitem__(n, a[0]))
             for n in ("sampling_offsets", "attention_weights")]
    with torch.no_grad():
        out = module(**kwargs)[0]
    for h in hooks:
        h.remove()
    return out, seen


def test_off_both_streams_see_content_plus_position():
    x = inputs()
    _, seen = linear_inputs(attention(False), **x)
    total = x["hidden_states"] + x["position_embeddings"]
    assert torch.equal(seen["sampling_offsets"], total) and torch.equal(seen["attention_weights"], total)


def test_on_offsets_see_position_and_weights_see_content():
    x = inputs()
    _, seen = linear_inputs(attention(True), **x)
    assert torch.equal(seen["sampling_offsets"], x["position_embeddings"])
    assert torch.equal(seen["attention_weights"], x["hidden_states"])


def test_on_the_output_depends_on_each_stream():
    module, x = attention(True), inputs()
    base = linear_inputs(module, **x)[0]
    moved = linear_inputs(module, **{**x, "position_embeddings": x["position_embeddings"] + 1})[0]
    other = linear_inputs(module, **{**x, "hidden_states": x["hidden_states"] + 1})[0]
    assert not torch.allclose(base, moved) and not torch.allclose(base, other)


def test_on_keeps_the_prompt_corrections_of_b():
    module, x = attention(True), inputs()
    zero = (torch.zeros(2, QUERIES, HEADS * 2 * POINTS * 2), torch.zeros(2, QUERIES, HEADS * 2 * POINTS))
    assert torch.equal(linear_inputs(module, **x)[0], linear_inputs(module, **x, xattn_delta=zero)[0])
    shifted = (zero[0] + 0.5, zero[1])
    assert not torch.allclose(linear_inputs(module, **x)[0], linear_inputs(module, **x, xattn_delta=shifted)[0])


def test_on_needs_position_embeddings():
    x = inputs()
    with pytest.raises(ValueError, match="dual_stream"):
        attention(True)(**{**x, "position_embeddings": None})


def test_same_parameters_on_and_off():
    assert [n for n, _ in attention(True).named_parameters()] == [n for n, _ in attention(False).named_parameters()]


@pytest.mark.slow
def test_flag_reaches_only_the_decoder_cross_attention(tmp_path, monkeypatch):
    use_tiny_detr(monkeypatch)
    model = make_trainer(pdp_args(tmp_path, "--dual_stream", "1"), task_id=1).model
    assert model.config.dual_stream == 1
    assert all(layer.encoder_attn.dual_stream for layer in model.model.decoder.layers)
    assert not any(layer.self_attn.dual_stream for layer in model.model.encoder.layers)


@pytest.mark.slow
def test_dual_stream_must_match_the_checkpoint(tmp_path, monkeypatch):
    use_tiny_detr(monkeypatch)
    for name in ("plain", "q2", "a", "b", "c", "d"):
        (tmp_path / name).mkdir()
    plain = make_trainer(pdp_args(tmp_path / "plain"), task_id=1)
    plain.save_task_final(str(tmp_path / "plain.pth"))
    q2 = make_trainer(pdp_args(tmp_path / "q2", "--dual_stream", "1"), task_id=1)
    q2.save_task_final(str(tmp_path / "q2.pth"))
    plain_rt, q2_rt = (runtime.checkpoint_runtime(str(tmp_path / f"{n}.pth")) for n in ("plain", "q2"))
    runtime.validate_runtime(pdp_args(tmp_path / "a"), plain_rt)
    runtime.validate_runtime(pdp_args(tmp_path / "b", "--dual_stream", "1"), q2_rt)
    with pytest.raises(ValueError, match="dual_stream"):
        runtime.validate_runtime(pdp_args(tmp_path / "c", "--dual_stream", "1"), plain_rt)
    with pytest.raises(ValueError, match="dual_stream"):
        runtime.validate_runtime(pdp_args(tmp_path / "d"), q2_rt)
