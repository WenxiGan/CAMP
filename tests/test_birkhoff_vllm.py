"""Unit tests for the vLLM Birkhoff adapter (no GPU required)."""

from __future__ import annotations

import pytest
import torch

pytest.importorskip("vllm")

from masq.models.vllm_birkhoff.config import BirkhoffConfig  # noqa: E402
from masq.models.vllm_birkhoff.linear import BirkhoffLinearMethod  # noqa: E402
from masq.models.vllm_birkhoff.loader import (  # noqa: E402
    convert_tensor_dict,
    map_tensor_name,
)
from masq.models.vllm_birkhoff.model import install_qwen2_loader  # noqa: E402


def test_compressed_tensor_names_map_to_vllm_layout() -> None:
    """Logical projection buffers land under their merged vLLM parent."""
    cases = {
        "model.layers.0.self_attn.q_proj.index_matrix": (
            "model.layers.0.self_attn.qkv_proj.q.index_matrix"
        ),
        "model.layers.0.self_attn.k_proj.center": (
            "model.layers.0.self_attn.qkv_proj.k.center"
        ),
        "model.layers.0.self_attn.v_proj.U": (
            "model.layers.0.self_attn.qkv_proj.v.U"
        ),
        "model.layers.0.mlp.gate_proj.index_matrix": (
            "model.layers.0.mlp.gate_up_proj.gate.index_matrix"
        ),
        "model.layers.0.mlp.up_proj.node_ld": (
            "model.layers.0.mlp.gate_up_proj.up.node_ld"
        ),
        "model.layers.0.mlp.down_proj.index_matrix": (
            "model.layers.0.mlp.down_proj.hyper.index_matrix"
        ),
        "model.layers.0.self_attn.o_proj.rect_l": (
            "model.layers.0.self_attn.o_proj.hyper.rect_l"
        ),
        "lm_head.index_matrix": "lm_head.hyper.index_matrix",
        "model.embed_tokens.weight": "model.embed_tokens.weight",
    }
    for source, expected in cases.items():
        assert map_tensor_name(source) == expected


def test_convert_tensor_dict_fuses_qkv_bias_in_logical_order() -> None:
    """Bias fusion is Q/K/V even when the input dictionary is reordered."""
    prefix = "model.layers.0.self_attn"
    tensors = {
        f"{prefix}.v_proj.bias": torch.tensor([30.0, 31.0]),
        f"{prefix}.q_proj.bias": torch.tensor([0.0, 1.0]),
        f"{prefix}.k_proj.bias": torch.tensor([10.0, 11.0]),
        f"{prefix}.q_proj.index_matrix": torch.tensor([[4, 5]], dtype=torch.uint16),
        f"{prefix}.q_proj.weight.load_type": torch.tensor(2),
        "model.embed_tokens.weight": torch.ones(2, 3),
    }
    converted = convert_tensor_dict(tensors)
    assert torch.equal(
        converted[f"{prefix}.qkv_proj.bias"],
        torch.tensor([0.0, 1.0, 10.0, 11.0, 30.0, 31.0]),
    )
    assert torch.equal(
        converted[f"{prefix}.qkv_proj.q.index_matrix"],
        tensors[f"{prefix}.q_proj.index_matrix"],
    )
    assert not any(name.endswith(".load_type") for name in converted)


def test_dense_projection_fallback_is_rejected() -> None:
    """A dense fallback cannot silently defeat the compressed-memory contract."""
    with pytest.raises(ValueError, match="dense projection fallback"):
        convert_tensor_dict({"model.layers.0.mlp.down_proj.weight": torch.ones(2, 2)})
    with pytest.raises(ValueError, match="dense LM head"):
        convert_tensor_dict({"lm_head.weight": torch.ones(2, 2)})


def test_dense_lm_head_is_supported_when_declared() -> None:
    """Small Qwen checkpoints may retain a dense LM head in the artifact."""
    weight = torch.ones(2, 2)
    converted = convert_tensor_dict(
        {"lm_head.weight": weight}, lm_head_compressed=False
    )
    assert torch.equal(converted["lm_head.weight"], weight)
    config = BirkhoffConfig.from_config(
        {"quant_method": "birkhoff", "lm_head_compressed": False}
    )
    assert config.lm_head_compressed is False


def test_config_parses_only_supported_format() -> None:
    """The plugin rejects unknown formats instead of guessing their layout."""
    config = BirkhoffConfig.from_config(
        {"quant_method": "birkhoff", "format_version": 1}
    )
    assert config.get_name() == "birkhoff"
    assert config.get_min_capability() == 80
    assert torch.bfloat16 in config.get_supported_act_dtypes()
    with pytest.raises(ValueError, match="format version"):
        BirkhoffConfig.from_config({"quant_method": "birkhoff", "format_version": 2})


def test_tp_greater_than_one_fails_before_allocating() -> None:
    """The initial implementation fails explicitly for unsupported TP."""

    class FakeLayer:
        tp_size = 2
        prefix = "model.layers.0.mlp.down_proj"

    method = BirkhoffLinearMethod(BirkhoffConfig())
    with pytest.raises(NotImplementedError, match="TP=1"):
        method.create_weights(FakeLayer(), 8, [4], 8, 4, torch.bfloat16)


def test_qwen2_loader_install_is_idempotent() -> None:
    """Repeated plugin discovery cannot wrap the stock loader more than once."""
    from vllm.model_executor.models.qwen2 import Qwen2Model

    original = getattr(
        Qwen2Model, "_birkhoff_original_load_weights", Qwen2Model.load_weights
    )
    install_qwen2_loader()
    patched = Qwen2Model.load_weights
    install_qwen2_loader()
    assert Qwen2Model.load_weights is patched
    assert Qwen2Model._birkhoff_original_load_weights is original


def test_apply_concatenates_children_then_adds_bias(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Merged outputs preserve logical shard order and ordinary vLLM bias."""
    monkeypatch.setenv("MASQ_BIRKHOFF_DISABLE_FUSION", "1")

    class Add(torch.nn.Module):
        def __init__(self, value: float) -> None:
            super().__init__()
            self.value = value

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return x + self.value

    layer = torch.nn.Module()
    layer.birkhoff_projection_names = ("q", "k", "v")
    layer.q = Add(0.0)
    layer.k = Add(10.0)
    layer.v = Add(20.0)
    method = BirkhoffLinearMethod(BirkhoffConfig())
    x = torch.tensor([[1.0, 2.0]])
    bias = torch.full((6,), 100.0)
    actual = method.apply(layer, x, bias)
    expected = torch.tensor([[101.0, 102.0, 111.0, 112.0, 121.0, 122.0]])
    assert torch.equal(actual, expected)
