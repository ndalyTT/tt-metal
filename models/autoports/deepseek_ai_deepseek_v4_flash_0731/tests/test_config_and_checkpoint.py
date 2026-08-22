"""Host-only contract tests for the V4-Flash functional decoder."""

from __future__ import annotations

import ast
import inspect
import os
from dataclasses import replace
from pathlib import Path

import pytest
import torch

from models.autoports.deepseek_ai_deepseek_v4_flash_0731.checkpoint import (
    LayerCheckpoint,
    dequantize_block_fp4,
    dequantize_block_fp8,
    unpack_fp4_e2m1,
)
from models.autoports.deepseek_ai_deepseek_v4_flash_0731.config import (
    AttentionKind,
    DeepSeekV4FlashConfig,
    RouterKind,
    advertised_prefill_input_bytes,
    make_page_table,
    physical_row_lut,
    required_checkpoint_shapes,
)
from models.autoports.deepseek_ai_deepseek_v4_flash_0731.reference import make_reference_config, reference_state_dict
from models.autoports.deepseek_ai_deepseek_v4_flash_0731.tt.functional_decoder import FunctionalDecoder
from models.autoports.deepseek_ai_deepseek_v4_flash_0731.tt.sparse_moe import DeepSeekSparseMoE
from models.demos.deepseek_v3_d_p.reference.deepseek_v4.modeling_deepseek_v4 import DeepseekV4DecoderLayer


def _checkpoint_root() -> Path:
    configured = os.environ.get("DEEPSEEK_V4_FLASH_CHECKPOINT")
    if not configured:
        pytest.skip("set DEEPSEEK_V4_FLASH_CHECKPOINT to run real-checkpoint tests")
    root = Path(configured)
    if not (root / "model.safetensors.index.json").is_file():
        pytest.skip(f"real checkpoint is not complete at {root}")
    return root


def test_official_config_and_all_meaningful_layer_kinds() -> None:
    root = _checkpoint_root()
    config = DeepSeekV4FlashConfig.from_json(root / "config.json")

    assert config.layer_kind(0).attention is AttentionKind.SLIDING
    assert config.layer_kind(0).router is RouterKind.HASH
    assert config.layer_kind(2).attention is AttentionKind.CSA
    assert config.layer_kind(2).router is RouterKind.HASH
    assert config.layer_kind(3).attention is AttentionKind.HCA
    assert config.layer_kind(3).router is RouterKind.LEARNED
    assert config.layer_kind(4).attention is AttentionKind.CSA
    assert config.layer_kind(4).router is RouterKind.LEARNED
    assert config.layer_kind(42).attention is AttentionKind.CSA

    # The advertised prefill hidden-stream input alone fills 32 GiB in BF16,
    # before a single weight, cache row, or scratch buffer is allocated.
    assert advertised_prefill_input_bytes(config) == 32 * 1024**3
    assert DeepSeekV4FlashConfig.from_hf_config(make_reference_config(config)) == config


@pytest.mark.parametrize(
    ("field", "bad_value"),
    [
        ("rope_theta", 20_000.0),
        ("compress_rope_theta", 80_000.0),
        ("original_max_position_embeddings", 32_768),
        ("routed_scaling_factor", 1.0),
        ("swiglu_limit", 8.0),
        ("scoring_func", "sigmoid"),
    ],
)
def test_semantic_config_mismatches_are_rejected(field: str, bad_value: object, expect_error) -> None:
    with expect_error(ValueError, field):
        replace(DeepSeekV4FlashConfig(), **{field: bad_value}).validate()


def test_permuted_page_table_and_row_addresses(expect_error) -> None:
    table = make_page_table(4, permutation=(2, 0, 3, 1))
    assert table == (2, 0, 3, 1)
    rows = physical_row_lut(table, page_size=4)
    assert rows == (8, 9, 10, 11, 0, 1, 2, 3, 12, 13, 14, 15, 4, 5, 6, 7)
    with expect_error(ValueError, "exactly once"):
        make_page_table(4, permutation=(0, 0, 2, 3))


def test_fp8_block_dequantization() -> None:
    weight = torch.tensor([[1.0, -2.0], [3.0, 4.0]])
    scale = torch.tensor([[2.0]])
    actual = dequantize_block_fp8(weight, scale)
    torch.testing.assert_close(actual, weight * 2)


def test_fp4_nibble_order_and_block_dequantization() -> None:
    # Low nibble is the first logical value; 0x21 maps to [0.5, 1.0].
    packed = torch.tensor([[0x21]], dtype=torch.uint8)
    torch.testing.assert_close(unpack_fp4_e2m1(packed), torch.tensor([[0.5, 1.0]]))
    actual = dequantize_block_fp4(packed, torch.tensor([[4.0]]))
    torch.testing.assert_close(actual, torch.tensor([[2.0, 4.0]]))


@pytest.mark.parametrize("layer_idx", [0, 2, 3, 4])
def test_real_checkpoint_manifest_for_every_meaningful_kind(layer_idx: int) -> None:
    config = DeepSeekV4FlashConfig.from_json(_checkpoint_root() / "config.json")
    checkpoint = LayerCheckpoint(_checkpoint_root(), layer_idx, config)
    checkpoint.validate_manifest()
    assert set(required_checkpoint_shapes(config, layer_idx)) <= set(checkpoint.index.weight_map)


@pytest.mark.parametrize(
    ("layer_idx", "suffix", "shape"),
    [
        (0, "attn.wq_a.weight", (1024, 4096)),
        (2, "attn.indexer.compressor.norm.weight", (128,)),
        (3, "attn.compressor.norm.weight", (512,)),
        (4, "ffn.gate.bias", (256,)),
    ],
)
def test_selected_real_tensor_dequantization(layer_idx: int, suffix: str, shape: tuple[int, ...]) -> None:
    config = DeepSeekV4FlashConfig.from_json(_checkpoint_root() / "config.json")
    checkpoint = LayerCheckpoint(_checkpoint_root(), layer_idx, config)
    tensor = checkpoint.tensor(f"layers.{layer_idx}.{suffix}")
    assert tuple(tensor.shape) == shape
    assert tensor.dtype == torch.bfloat16
    assert torch.isfinite(tensor).all()


def test_one_real_fp4_expert_dequantization() -> None:
    config = DeepSeekV4FlashConfig.from_json(_checkpoint_root() / "config.json")
    tensor = LayerCheckpoint(_checkpoint_root(), 0, config).expert(17, "w1")
    assert tuple(tensor.shape) == (config.moe_intermediate_size, config.hidden_size)
    assert tensor.dtype == torch.bfloat16
    assert torch.isfinite(tensor).all()


@pytest.mark.parametrize("layer_idx", [0, 2, 3, 4])
def test_reference_mapping_is_strict_for_every_meaningful_kind(layer_idx: int) -> None:
    config = DeepSeekV4FlashConfig()
    source = {
        key: torch.empty(
            shape,
            device="meta",
            dtype=torch.int32 if key.endswith("tid2eid") else torch.bfloat16,
        )
        for key, shape in required_checkpoint_shapes(config, layer_idx).items()
    }
    source.update(
        {
            "expert_w1": torch.empty(
                (config.num_experts, config.moe_intermediate_size, config.hidden_size),
                device="meta",
                dtype=torch.bfloat16,
            ),
            "expert_w2": torch.empty(
                (config.num_experts, config.hidden_size, config.moe_intermediate_size),
                device="meta",
                dtype=torch.bfloat16,
            ),
            "expert_w3": torch.empty(
                (config.num_experts, config.moe_intermediate_size, config.hidden_size),
                device="meta",
                dtype=torch.bfloat16,
            ),
        }
    )
    mapped = reference_state_dict(source, config, layer_idx)
    hf_config = make_reference_config(config)
    with torch.device("meta"):
        reference = DeepseekV4DecoderLayer(hf_config, layer_idx)
    incompatible = reference.load_state_dict(mapped, strict=True, assign=True)
    assert not incompatible.missing_keys
    assert not incompatible.unexpected_keys


def test_runtime_call_graph_has_no_host_fallback() -> None:
    def methods_for(cls: type) -> dict[str, ast.FunctionDef | ast.AsyncFunctionDef]:
        tree = ast.parse(inspect.getsource(cls))
        return {
            node.name: node for node in tree.body[0].body if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
        }

    decoder_methods = methods_for(FunctionalDecoder)
    moe_methods = methods_for(DeepSeekSparseMoE)
    reachable: set[tuple[str, str]] = {
        ("decoder", "prefill_forward"),
        ("decoder", "decode_forward"),
    }
    pending = list(reachable)
    while pending:
        owner, name = pending.pop()
        methods = decoder_methods if owner == "decoder" else moe_methods
        method = methods[name]
        for call in (node for node in ast.walk(method) if isinstance(node, ast.Call)):
            target: tuple[str, str] | None = None
            if isinstance(call.func, ast.Attribute) and isinstance(call.func.value, ast.Name):
                if call.func.value.id == "self" and call.func.attr in methods:
                    target = (owner, call.func.attr)
                elif owner == "decoder" and call.func.value.id == "self" and call.func.attr == "moe":
                    target = ("moe", "forward")
            elif (
                owner == "decoder"
                and isinstance(call.func, ast.Attribute)
                and call.func.attr == "forward"
                and isinstance(call.func.value, ast.Attribute)
                and isinstance(call.func.value.value, ast.Name)
                and call.func.value.value.id == "self"
                and call.func.value.attr == "moe"
            ):
                target = ("moe", "forward")
            if target is not None and target not in reachable:
                reachable.add(target)
                pending.append(target)

    forbidden = []
    for owner, name in sorted(reachable):
        methods = decoder_methods if owner == "decoder" else moe_methods
        for node in ast.walk(methods[name]):
            if not isinstance(node, ast.Call):
                continue
            rendered = ast.unparse(node.func)
            if rendered.startswith("torch.") or rendered in {
                "ttnn.from_torch",
                "ttnn.to_torch",
                "ttnn.as_tensor",
            }:
                forbidden.append(f"{owner}.{name}: {rendered}")
    assert forbidden == []
