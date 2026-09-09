#!/usr/bin/env python3
"""Qualify the official model with TT BFP2 routed gate/up weights on CPU.

This is a CPU qualification pre-screen for the proposed QuietBox2 residency
policy.  It imports the official model source unchanged, reuses the frozen CPU
kernel translations, and changes only routed-expert W1/W3 calls by inserting
the exact TT BFP2_B host pack/unpack quantization semantics.  Routed W2 and all
shared/dense/control weights retain the existing policy.

The script is reference-only.  It is never imported by the TT runtime and does
not write a converted checkpoint.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
import sys
import time
import types
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from models.autoports.deepseek_ai_deepseek_v4_flash_0731.tests import run_hf_reference_cpu as cpu

RUNNER_PATH = Path(__file__).resolve()
DEFAULT_CHECKPOINT = Path("/home/ttuser/deepseekv4flash/model_assets/DeepSeek-V4-Flash-0731")
DEFAULT_REFERENCE = RUNNER_PATH.parents[1] / "doc/full_model/aime24_hf_reference_100_cpu.json"
DEFAULT_OUTPUT = RUNNER_PATH.parents[1] / "doc/datatype_sweep/aime24_gate_up_bfp2_cpu.json"
BFP_BLOCK = 16
LAYER0_BOUNDARY_NAMES = {
    "attention_post",
    "attention_comb",
    "attention_input",
    "attention_collapsed",
    "query_rank",
    "kv_rank",
    "query_heads",
    "kv_heads",
    "local_kv_bank",
    "attention_heads",
    "attention_heads_inverse_rope",
    "output_lora",
    "attention_output",
    "attention_streams",
    "ffn_post",
    "ffn_comb",
    "ffn_collapsed",
    "ffn_input",
    "ffn_output",
    "layer_output",
}


def _native_terminal_prompt(checkpoint: Path, task_file: Path) -> tuple[dict[str, Any], str, list[int], Any]:
    """Render the same first-turn prompt used by probe_sampling_policy.py."""

    encoder = cpu._load_source_module(
        "deepseek_v4_encoding_cpu_terminal_reference",
        checkpoint / "encoding/encoding_dsv4.py",
    )
    instruction = task_file.read_text()
    user_content = (
        "Use the terminal tools to solve this task:\n\n"
        + instruction
        + "\n\nCurrent terminal screen:\nroot@container:/app#"
    )
    tool = {
        "type": "function",
        "function": {
            "name": "bash_command",
            "description": "Send exact keystrokes to the Linux terminal.",
            "parameters": {
                "type": "object",
                "properties": {"keystrokes": {"type": "string"}},
                "required": ["keystrokes"],
            },
        },
    }
    messages = [
        {
            "role": "system",
            "content": (
                "Solve the task in the Linux terminal. Use bash_command for one "
                "concrete action at a time. Do not repeat a successful command."
            ),
            "tools": [tool],
        },
        {"role": "user", "content": user_content},
    ]
    rendered = encoder.encode_messages(messages, thinking_mode="chat")
    tokenizer = cpu.AutoTokenizer.from_pretrained(checkpoint, local_files_only=True)
    tokens = tokenizer.encode(rendered)
    record = {"doc": {"problem": instruction, "answer": None}}
    return record, rendered, tokens, tokenizer


def tt_bfp2b_round_trip(value: torch.Tensor) -> torch.Tensor:
    """Source-literal TT BFP2_B conversion for row-major BF16 values.

    The built host packer aligns FP32 representations of the BF16 source values
    to one exponent per 16 values, then rounds the aligned 24-bit magnitude
    directly to one bit with round-to-nearest-even.  ``--self-test`` checks this
    source-literal implementation against ``pack_bfp2``/``unpack_bfp2``.
    """

    original_shape = value.shape
    flat = value.to(torch.bfloat16).contiguous().flatten()
    if flat.numel() % BFP_BLOCK:
        raise ValueError(f"BFP2 input has {flat.numel()} values, not a multiple of {BFP_BLOCK}")
    fp32 = flat.float()
    bits = fp32.view(torch.int32)
    signs = bits >> 31
    exponents = (bits >> 23) & 0xFF
    mantissas = (bits & 0x007FFFFF) | (1 << 23)

    exponent_blocks = exponents.reshape(-1, BFP_BLOCK)
    mantissa_blocks = mantissas.reshape(-1, BFP_BLOCK)
    shared_exponents = exponent_blocks.amax(dim=1, keepdim=True)
    deltas = shared_exponents - exponent_blocks
    aligned = mantissa_blocks >> deltas
    retained = aligned >> 23
    discarded = aligned & ((1 << 23) - 1)
    halfway = 1 << 22
    round_up = (discarded > halfway) | ((discarded == halfway) & ((retained & 1) == 1))
    bfp2_magnitudes = torch.clamp(retained + round_up.to(retained.dtype), max=1)
    restored = bfp2_magnitudes.float() * torch.exp2((shared_exponents - 127).float())
    restored = torch.where(signs.reshape(-1, BFP_BLOCK).bool(), -restored, restored)
    restored = torch.where(exponent_blocks == 0, 0.0, restored)
    return restored.reshape(original_shape).to(torch.bfloat16)


def tt_bfp4b_round_trip(value: torch.Tensor) -> torch.Tensor:
    """Source-literal TT BFP4_B conversion for row-major BF16 values."""

    original_shape = value.shape
    flat = value.to(torch.bfloat16).contiguous().flatten()
    if flat.numel() % BFP_BLOCK:
        raise ValueError(f"BFP4 input has {flat.numel()} values, not a multiple of {BFP_BLOCK}")
    fp32 = flat.float()
    bits = fp32.view(torch.int32)
    signs = bits >> 31
    exponents = (bits >> 23) & 0xFF
    mantissas = (bits & 0x007FFFFF) | (1 << 23)

    exponent_blocks = exponents.reshape(-1, BFP_BLOCK)
    mantissa_blocks = mantissas.reshape(-1, BFP_BLOCK)
    shared_exponents = exponent_blocks.amax(dim=1, keepdim=True)
    deltas = shared_exponents - exponent_blocks
    aligned = mantissa_blocks >> deltas
    retained = aligned >> 21
    discarded = aligned & ((1 << 21) - 1)
    halfway = 1 << 20
    round_up = (discarded > halfway) | ((discarded == halfway) & ((retained & 1) == 1))
    bfp4_magnitudes = torch.clamp(retained + round_up.to(retained.dtype), max=7)
    restored = bfp4_magnitudes.float() * torch.exp2((shared_exponents - 129).float())
    restored = torch.where(signs.reshape(-1, BFP_BLOCK).bool(), -restored, restored)
    restored = torch.where(exponent_blocks == 0, 0.0, restored)
    return restored.reshape(original_shape).to(torch.bfloat16)


def _bfp2_fp4_gemm(
    activation: torch.Tensor,
    activation_scale: torch.Tensor,
    packed_weight: torch.Tensor,
    weight_scale: torch.Tensor,
) -> torch.Tensor:
    """Official FP8 activation path with TT-BFP2-round-tripped W1/W3."""

    shape = activation.shape[:-1]
    activation_matrix = cpu._dequantize_activation(activation, activation_scale)
    out_features = packed_weight.shape[0]
    logical_width = packed_weight.shape[1] * 2
    result = torch.empty((activation_matrix.shape[0], out_features), dtype=torch.get_default_dtype())
    rows_per_chunk = int(os.getenv("DEEPSEEK_CPU_REFERENCE_FP4_ROWS", "256"))
    for begin in range(0, out_features, rows_per_chunk):
        end = min(begin + rows_per_chunk, out_features)
        weight = cpu._unpack_fp4_rows(packed_weight[begin:end])
        scales = weight_scale[begin:end].float().repeat_interleave(32, dim=1)[:, :logical_width]
        weight.mul_(scales)
        # TT stores matmul weights as [K,N] TILE tensors, so each shared
        # exponent covers 16 adjacent output columns.  The official module
        # stores [N,K]; transpose before the BFP round trip to preserve the
        # device's exact block axis.
        weight = tt_bfp2b_round_trip(weight.transpose(0, 1).contiguous()).transpose(0, 1)
        result[:, begin:end] = torch.mm(activation_matrix, weight.float().t()).to(result.dtype)
    return result.reshape(*shape, out_features)


def _bfp4_fp4_gemm(
    activation: torch.Tensor,
    activation_scale: torch.Tensor,
    packed_weight: torch.Tensor,
    weight_scale: torch.Tensor,
) -> torch.Tensor:
    """Official FP8 activation path with TT-BFP4-round-tripped weights."""

    shape = activation.shape[:-1]
    activation_matrix = cpu._dequantize_activation(activation, activation_scale)
    out_features = packed_weight.shape[0]
    logical_width = packed_weight.shape[1] * 2
    result = torch.empty((activation_matrix.shape[0], out_features), dtype=torch.get_default_dtype())
    rows_per_chunk = int(os.getenv("DEEPSEEK_CPU_REFERENCE_FP4_ROWS", "256"))
    for begin in range(0, out_features, rows_per_chunk):
        end = min(begin + rows_per_chunk, out_features)
        weight = cpu._unpack_fp4_rows(packed_weight[begin:end])
        scales = weight_scale[begin:end].float().repeat_interleave(32, dim=1)[:, :logical_width]
        weight.mul_(scales)
        weight = tt_bfp4b_round_trip(weight.transpose(0, 1).contiguous()).transpose(0, 1)
        result[:, begin:end] = torch.mm(activation_matrix, weight.float().t()).to(result.dtype)
    return result.reshape(*shape, out_features)


def _tt_bfp4_forward(module: torch.nn.Module, value: torch.Tensor) -> torch.Tensor:
    quantized, scale = cpu.act_quant(
        value,
        128,
        module._dsv4_scale_fmt,
        module._dsv4_scale_dtype,
    )
    return _bfp4_fp4_gemm(quantized, scale, module.weight, module.weight.scale)


def _tt_bfp4_dense_forward(module: torch.nn.Module, value: torch.Tensor) -> torch.Tensor:
    """Run one source-BF16 attention linear with its TT [K,N] BFP4 weight."""

    return F.linear(value, module._dsv4_tt_bfp4_weight, module.bias)


def _tt_bfp4_fp8_weight(weight: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    """Dequantize source FP8 blocks and pack the logical [K,N] TT BFP4 row."""

    out_features, width = weight.shape
    scale_rows = scale.float().repeat_interleave(128, dim=0)[:out_features]
    rows_per_chunk = int(os.getenv("DEEPSEEK_CPU_REFERENCE_GEMM_ROWS", "1024"))
    if rows_per_chunk % BFP_BLOCK:
        raise ValueError("DEEPSEEK_CPU_REFERENCE_GEMM_ROWS must be a multiple of 16")
    chunks = []
    for begin in range(0, out_features, rows_per_chunk):
        end = min(begin + rows_per_chunk, out_features)
        scales = scale_rows[begin:end].repeat_interleave(128, dim=1)[:, :width]
        dequantized = (weight[begin:end].float() * scales).to(torch.bfloat16)
        chunks.append(
            tt_bfp4b_round_trip(dequantized.transpose(0, 1).contiguous())
            .transpose(0, 1)
            .contiguous()
        )
    return torch.cat(chunks, dim=0)


def install_tt_bfp4_policy(model: torch.nn.Module, official: types.ModuleType) -> list[str]:
    """Replace source expert and dense-attention weights with TT BFP4 semantics."""

    patched = []
    for name, module in model.named_modules():
        weight = getattr(module, "weight", None)
        if not isinstance(module, official.Linear) or weight is None:
            continue
        if weight.dtype == torch.float4_e2m1fn_x2:
            module._dsv4_scale_fmt = official.scale_fmt
            module._dsv4_scale_dtype = official.scale_dtype
            module.forward = types.MethodType(_tt_bfp4_forward, module)
        elif ".attn." in f".{name}." and weight.dtype in {torch.bfloat16, torch.float8_e4m3fn}:
            if weight.dtype == torch.float8_e4m3fn:
                module._dsv4_tt_bfp4_weight = _tt_bfp4_fp8_weight(weight.detach(), weight.scale)
            else:
                stored = weight.detach().transpose(0, 1).contiguous()
                module._dsv4_tt_bfp4_weight = (
                    tt_bfp4b_round_trip(stored).transpose(0, 1).contiguous()
                )
                if name.endswith("attn.wo_a"):
                    # Upstream bypasses wo_a.forward and reads its BF16 weight
                    # directly in a grouped einsum.  Replace that parameter's
                    # values so this path also sees the deployed TT BFP4 row.
                    with torch.no_grad():
                        module.weight.copy_(module._dsv4_tt_bfp4_weight)
            module.forward = types.MethodType(_tt_bfp4_dense_forward, module)
        else:
            continue
        patched.append(name)
    return patched


def tt_hc_split_sinkhorn(
    mixes: torch.Tensor,
    hc_scale: torch.Tensor,
    hc_base: torch.Tensor,
    hc_mult: int = 4,
    _sinkhorn_iters: int = 20,
    eps: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Emulate the selected TT 11-iteration BF16 mHC boundary policy."""

    pre_logits, post_logits, comb_logits = torch.split(mixes, (hc_mult, hc_mult, hc_mult * hc_mult), -1)
    pre_base, post_base, comb_base = torch.split(hc_base, (hc_mult, hc_mult, hc_mult * hc_mult), -1)
    pre = (torch.sigmoid(pre_logits * hc_scale[0] + pre_base) + eps).to(torch.bfloat16)
    post = (2.0 * torch.sigmoid(post_logits * hc_scale[1] + post_base)).to(torch.bfloat16)
    comb = (comb_logits * hc_scale[2] + comb_base).reshape(*mixes.shape[:-1], hc_mult, hc_mult)
    comb = (comb.softmax(dim=-1) + eps).to(torch.bfloat16)
    comb = comb / (comb.sum(dim=-2, keepdim=True) + eps)
    for _ in range(10):
        comb = comb / (comb.sum(dim=-1, keepdim=True) + eps)
        comb = comb / (comb.sum(dim=-2, keepdim=True) + eps)
    return pre, post, comb


def _bfp2_gate_up_forward(module: torch.nn.Module, value: torch.Tensor) -> torch.Tensor:
    quantized, scale = cpu.act_quant(
        value,
        128,
        module._dsv4_scale_fmt,
        module._dsv4_scale_dtype,
    )
    return _bfp2_fp4_gemm(quantized, scale, module.weight, module.weight.scale)


def install_gate_up_policy(
    model: torch.nn.Module,
    official: types.ModuleType,
    *,
    bfp4_layers: frozenset[int] = frozenset(),
    bfp4_projections: frozenset[tuple[int, str]] = frozenset(),
) -> list[str]:
    """Patch routed W1/W3 except layers or projections retained at BFP4."""

    patched = []
    for name, module in model.named_modules():
        pieces = name.split(".")
        is_routed_projection = (
            len(pieces) == 6
            and pieces[0] == "layers"
            and pieces[2:4] == ["ffn", "experts"]
            and pieces[5] in {"w1", "w3"}
        )
        if not is_routed_projection:
            continue
        layer = int(pieces[1])
        projection = pieces[5]
        if layer in bfp4_layers or (layer, projection) in bfp4_projections:
            continue
        module._dsv4_scale_fmt = official.scale_fmt
        module._dsv4_scale_dtype = official.scale_dtype
        module.forward = types.MethodType(_bfp2_gate_up_forward, module)
        patched.append(name)
    return patched


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n")
    temporary.replace(path)


def run_self_test() -> None:
    import ttnn

    generator = torch.Generator().manual_seed(6421)
    # LayerCheckpoint materializes reconstructed expert weights as BF16 before
    # ttnn.from_torch packs them.  Use that exact input surface; arbitrary FP32
    # additionally tests the packer's FP32-to-BF16 truncation policy.
    samples = torch.randn((32, 64), generator=generator, dtype=torch.float32).to(torch.bfloat16).float()
    expected = tt_bfp2b_round_trip(samples).float()
    packed = ttnn._ttnn.bfp_utils.pack_bfp2(
        np.ascontiguousarray(samples.numpy().reshape(-1)),
        row_major_input=True,
        is_exp_a=False,
    )
    actual = ttnn._ttnn.bfp_utils.unpack_bfp2(
        packed,
        row_major_output=True,
        is_exp_a=False,
    )
    actual = torch.from_numpy(np.asarray(actual).copy()).reshape_as(samples)
    torch.testing.assert_close(expected, actual, rtol=0, atol=0)
    expected_bfp4 = tt_bfp4b_round_trip(samples).float()
    packed_bfp4 = ttnn._ttnn.bfp_utils.pack_bfp4(
        np.ascontiguousarray(samples.numpy().reshape(-1)),
        row_major_input=True,
        is_exp_a=False,
    )
    actual_bfp4 = ttnn._ttnn.bfp_utils.unpack_bfp4(
        packed_bfp4,
        row_major_output=True,
        is_exp_a=False,
    )
    actual_bfp4 = torch.from_numpy(np.asarray(actual_bfp4).copy()).reshape_as(samples)
    torch.testing.assert_close(expected_bfp4, actual_bfp4, rtol=0, atol=0)
    print("TT BFP2_B/BFP4_B source-literal self-tests: pass")


def _install_layer0_boundary_capture(
    model: torch.nn.Module,
    official: types.ModuleType,
    target: dict[str, torch.Tensor],
):
    """Capture one layer-0 invocation and return a mandatory cleanup callback."""

    layer = model.layers[0]
    original_sparse_attn = official.sparse_attn
    original_apply_rotary_emb = official.apply_rotary_emb
    original_layer_hc_pre = layer.hc_pre
    original_layer_hc_post = layer.hc_post
    attention_before_inverse: torch.Tensor | None = None
    hc_pre_calls = 0
    hc_post_calls = 0
    handles = []

    def capture_boundary(name: str):
        def hook(_module: torch.nn.Module, _inputs: tuple[torch.Tensor, ...], output: torch.Tensor) -> None:
            target[name] = output[:, -1].detach().float().cpu().clone()

        return hook

    def capture_output_lora(_module: torch.nn.Module, inputs: tuple[torch.Tensor, ...]) -> None:
        value = inputs[0]
        target["output_lora"] = value[:, -1, : value.shape[-1] // 4].detach().float().cpu().clone()

    def capture_sparse_attn(
        q: torch.Tensor,
        kv: torch.Tensor,
        attn_sink: torch.Tensor,
        topk_idxs: torch.Tensor,
        softmax_scale: float,
    ) -> torch.Tensor:
        nonlocal attention_before_inverse
        out = original_sparse_attn(q, kv, attn_sink, topk_idxs, softmax_scale)
        attention_before_inverse = out.detach().clone()
        local_heads = q.shape[2] // 4
        target["query_heads"] = q[0, -1, :local_heads].detach().float().cpu().clone()
        # Decode passes the physical 128-row ring plus chronological gather
        # indices.  Compare the effective ordered bank, not physical row 127.
        local_indices = topk_idxs[0, -1, : layer.attn.window_size].to(torch.long)
        local_bank = kv[0, local_indices]
        target["local_kv_bank"] = local_bank.detach().float().cpu().clone()
        target["kv_heads"] = local_bank[-1:].detach().float().cpu().clone()
        target["attention_heads"] = out[0, -1, :local_heads].detach().float().cpu().clone()
        return out

    def capture_apply_rotary_emb(
        value: torch.Tensor,
        freqs_cis: torch.Tensor,
        inverse: bool = False,
    ):
        result = original_apply_rotary_emb(value, freqs_cis, inverse)
        if inverse:
            if attention_before_inverse is None:
                raise RuntimeError("inverse RoPE ran before sparse-attention capture")
            full = attention_before_inverse.clone()
            full[..., -value.shape[-1] :] = value
            local_heads = full.shape[2] // 4
            target["attention_heads_inverse_rope"] = full[0, -1, :local_heads].detach().float().cpu().clone()
        return result

    def capture_hc_pre(
        _layer: torch.nn.Module,
        value: torch.Tensor,
        hc_fn: torch.Tensor,
        hc_scale: torch.Tensor,
        hc_base: torch.Tensor,
    ):
        nonlocal hc_pre_calls
        result = original_layer_hc_pre(value, hc_fn, hc_scale, hc_base)
        prefix = "attention" if hc_pre_calls == 0 else "ffn"
        target[f"{prefix}_collapsed"] = result[0][:, -1].detach().float().cpu().clone()
        target[f"{prefix}_post"] = result[1][:, -1].detach().float().cpu().clone()
        target[f"{prefix}_comb"] = result[2][0, -1].detach().float().cpu().clone()
        hc_pre_calls += 1
        return result

    def capture_hc_post(
        _layer: torch.nn.Module,
        value: torch.Tensor,
        residual: torch.Tensor,
        post: torch.Tensor,
        comb: torch.Tensor,
    ):
        nonlocal hc_post_calls
        result = original_layer_hc_post(value, residual, post, comb)
        name = "attention_streams" if hc_post_calls == 0 else "layer_output"
        target[name] = result[0, -1].detach().float().cpu().clone()
        hc_post_calls += 1
        return result

    official.sparse_attn = capture_sparse_attn
    official.apply_rotary_emb = capture_apply_rotary_emb
    layer.hc_pre = types.MethodType(capture_hc_pre, layer)
    layer.hc_post = types.MethodType(capture_hc_post, layer)
    handles.extend(
        [
            layer.attn_norm.register_forward_hook(capture_boundary("attention_input")),
            layer.attn.q_norm.register_forward_hook(capture_boundary("query_rank")),
            layer.attn.kv_norm.register_forward_hook(capture_boundary("kv_rank")),
            layer.attn.wo_b.register_forward_pre_hook(capture_output_lora),
            layer.attn.register_forward_hook(capture_boundary("attention_output")),
            layer.ffn_norm.register_forward_hook(capture_boundary("ffn_input")),
            layer.ffn.register_forward_hook(capture_boundary("ffn_output")),
        ]
    )

    def cleanup() -> None:
        for handle in handles:
            handle.remove()
        official.sparse_attn = original_sparse_attn
        official.apply_rotary_emb = original_apply_rotary_emb
        layer.hc_pre = original_layer_hc_pre
        layer.hc_post = original_layer_hc_post

    return cleanup


def run(args: argparse.Namespace) -> dict[str, Any]:
    checkpoint = args.checkpoint.resolve()
    if args.terminal_task_file:
        record, rendered, prompt_tokens, tokenizer = _native_terminal_prompt(
            checkpoint,
            args.terminal_task_file.resolve(),
        )
    else:
        record, rendered, prompt_tokens, tokenizer = cpu._official_prompt(checkpoint, args.prompt_record)
    if args.prompt_limit:
        prompt_tokens = prompt_tokens[: args.prompt_limit]
    reference = None
    reference_tokens: list[int] = []
    if args.teacher_reference:
        reference = json.loads(args.teacher_reference.read_text())
        if "generation" in reference:
            raw_reference_tokens = reference["generation"]["completion_token_ids"]
        else:
            raw_reference_tokens = reference["evaluation"]["target_token_ids"]
        reference_tokens = [int(token) for token in raw_reference_tokens]
        if reference["prompt"]["token_ids"] != prompt_tokens:
            raise ValueError("teacher reference prompt tokens do not match this run")
        if args.tokens > len(reference_tokens):
            raise ValueError(f"reference has only {len(reference_tokens)} completion tokens")
    if len(prompt_tokens) + args.tokens > args.max_seq_len:
        raise ValueError("prompt plus completion exceeds --max-seq-len")

    cpu._install_cpu_kernel_modules()
    official = cpu._load_source_module("deepseek_v4_official_gate_up_bfp2", checkpoint / "inference/model.py")
    if args.emulate_tt_hc:
        official.hc_split_sinkhorn = tt_hc_split_sinkhorn
    config = json.loads((checkpoint / "inference/config.json").read_text())
    config.update(
        n_layers=args.layers,
        n_hash_layers=min(config["n_hash_layers"], args.layers),
        n_mtp_layers=0,
        dspark_block_size=0,
        dspark_target_layer_ids=(),
        max_batch_size=1,
        max_seq_len=args.max_seq_len,
        temperature=0.0,
    )
    model_args = official.ModelArgs(**config)
    torch.set_default_dtype(torch.bfloat16)
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    torch.manual_seed(33377335)
    model = official.Transformer(model_args)
    model.requires_grad_(False)
    load_report = cpu.load_official_checkpoint(model, checkpoint)
    tt_bfp4_modules = install_tt_bfp4_policy(model, official) if args.emulate_tt_bfp4 else []
    bfp4_layers = frozenset(args.bfp4_layers)
    bfp4_projections = frozenset(
        (int(value.split(":", 1)[0]), value.split(":", 1)[1]) for value in args.bfp4_projections
    )
    if any(layer in bfp4_layers for layer, _ in bfp4_projections):
        raise ValueError("--bfp4-projections must not repeat a projection retained by --bfp4-layers")
    patched = install_gate_up_policy(
        model,
        official,
        bfp4_layers=bfp4_layers,
        bfp4_projections=bfp4_projections,
    )
    retained_projections = len(bfp4_layers) * 2 + len(bfp4_projections)
    expected_patched = (args.layers * 2 - retained_projections) * config["n_routed_experts"]
    if len(patched) != expected_patched:
        raise AssertionError(f"patched {len(patched)} routed W1/W3 modules, expected {expected_patched}")
    gc.collect()
    model.eval()

    captured_embedding: torch.Tensor | None = None
    captured_layers: dict[int, torch.Tensor] = {}
    captured_boundaries: dict[str, torch.Tensor] = {}
    capture_handles = []
    original_sparse_attn = None
    original_apply_rotary_emb = None
    original_layer_hc_pre = None
    original_layer_hc_post = None
    if args.capture_layer_states:

        def capture_embedding(
            _module: torch.nn.Module, _inputs: tuple[torch.Tensor, ...], output: torch.Tensor
        ) -> None:
            nonlocal captured_embedding
            captured_embedding = output[:, -1].unsqueeze(1).repeat(1, model.hc_mult, 1).detach().float().cpu().clone()

        def capture_layer(layer_idx: int):
            def hook(_module: torch.nn.Module, _inputs: tuple[torch.Tensor, ...], output: torch.Tensor) -> None:
                captured_layers[layer_idx] = output[:, -1].detach().float().cpu().clone()

            return hook

        capture_handles.append(model.embed.register_forward_hook(capture_embedding))
        capture_handles.extend(
            layer.register_forward_hook(capture_layer(layer_idx)) for layer_idx, layer in enumerate(model.layers)
        )
    if args.capture_layer_boundaries:
        if args.layers != 1:
            raise ValueError("intermediate boundary capture requires --layers 1")

        def capture_boundary(name: str):
            def hook(_module: torch.nn.Module, _inputs: tuple[torch.Tensor, ...], output: torch.Tensor) -> None:
                captured_boundaries[name] = output[:, -1].detach().float().cpu().clone()

            return hook

        def capture_output_lora(
            _module: torch.nn.Module, inputs: tuple[torch.Tensor, ...]
        ) -> None:
            value = inputs[0]
            captured_boundaries["output_lora"] = (
                value[:, -1, : value.shape[-1] // 4].detach().float().cpu().clone()
            )

        layer = model.layers[0]

        original_sparse_attn = official.sparse_attn
        original_apply_rotary_emb = official.apply_rotary_emb
        original_layer_hc_pre = layer.hc_pre
        original_layer_hc_post = layer.hc_post
        attention_before_inverse: torch.Tensor | None = None
        hc_pre_calls = 0
        hc_post_calls = 0

        def capture_sparse_attn(
            q: torch.Tensor,
            kv: torch.Tensor,
            attn_sink: torch.Tensor,
            topk_idxs: torch.Tensor,
            softmax_scale: float,
        ) -> torch.Tensor:
            nonlocal attention_before_inverse
            out = original_sparse_attn(q, kv, attn_sink, topk_idxs, softmax_scale)
            attention_before_inverse = out.detach().clone()
            # The CPU source runs with world_size=1.  Compare the first quarter
            # of its heads with rank 0 of the production TP4 implementation.
            local_heads = q.shape[2] // 4
            captured_boundaries["query_heads"] = q[0, -1, :local_heads].detach().float().cpu().clone()
            captured_boundaries["kv_heads"] = kv[:, -1].detach().float().cpu().clone()
            captured_boundaries["attention_heads"] = (
                out[0, -1, :local_heads].detach().float().cpu().clone()
            )
            return out

        def capture_apply_rotary_emb(
            value: torch.Tensor,
            freqs_cis: torch.Tensor,
            inverse: bool = False,
        ):
            result = original_apply_rotary_emb(value, freqs_cis, inverse)
            if inverse:
                if attention_before_inverse is None:
                    raise RuntimeError("inverse RoPE ran before sparse-attention capture")
                full = attention_before_inverse.clone()
                full[..., -value.shape[-1] :] = value
                local_heads = full.shape[2] // 4
                captured_boundaries["attention_heads_inverse_rope"] = (
                    full[0, -1, :local_heads].detach().float().cpu().clone()
                )
            return result

        official.sparse_attn = capture_sparse_attn
        official.apply_rotary_emb = capture_apply_rotary_emb

        def capture_hc_pre(
            _layer: torch.nn.Module,
            value: torch.Tensor,
            hc_fn: torch.Tensor,
            hc_scale: torch.Tensor,
            hc_base: torch.Tensor,
        ):
            nonlocal hc_pre_calls
            result = original_layer_hc_pre(value, hc_fn, hc_scale, hc_base)
            prefix = "attention" if hc_pre_calls == 0 else "ffn"
            captured_boundaries[f"{prefix}_collapsed"] = result[0][:, -1].detach().float().cpu().clone()
            captured_boundaries[f"{prefix}_post"] = result[1][:, -1].detach().float().cpu().clone()
            captured_boundaries[f"{prefix}_comb"] = result[2][0, -1].detach().float().cpu().clone()
            hc_pre_calls += 1
            return result

        def capture_hc_post(
            _layer: torch.nn.Module,
            value: torch.Tensor,
            residual: torch.Tensor,
            post: torch.Tensor,
            comb: torch.Tensor,
        ):
            nonlocal hc_post_calls
            result = original_layer_hc_post(value, residual, post, comb)
            name = "attention_streams" if hc_post_calls == 0 else "layer_output"
            captured_boundaries[name] = result[0, -1].detach().float().cpu().clone()
            hc_post_calls += 1
            return result

        layer.hc_pre = types.MethodType(capture_hc_pre, layer)
        layer.hc_post = types.MethodType(capture_hc_post, layer)
        capture_handles.extend(
            [
                layer.attn_norm.register_forward_hook(capture_boundary("attention_input")),
                layer.attn.q_norm.register_forward_hook(capture_boundary("query_rank")),
                layer.attn.wo_b.register_forward_pre_hook(capture_output_lora),
                layer.attn.register_forward_hook(capture_boundary("attention_output")),
                layer.ffn_norm.register_forward_hook(capture_boundary("ffn_input")),
                layer.ffn.register_forward_hook(capture_boundary("ffn_output")),
            ]
        )

    metadata: dict[str, Any] = {
        "schema_version": 1,
        "status": "running",
        "model_id": "deepseek-ai/DeepSeek-V4-Flash-0731",
        "model_revision": cpu._checkpoint_revision(checkpoint),
        "checkpoint": str(checkpoint),
        "precision_policy": {
            "routed_expert_gate_up": "TT BFP2_B source-literal CPU emulation",
            "routed_gate_up_bfp4_layers": sorted(bfp4_layers),
            "routed_gate_up_bfp4_projections": [
                f"{layer}:{projection}" for layer, projection in sorted(bfp4_projections)
            ],
            "routed_expert_down": "official MXFP4 source (TT target BFP4_B)",
            "shared_experts": "official source (TT target BFP4_B)",
            "dense_and_control": "official source / selected TT baseline",
            "tt_bfp4_emulated_module_count": len(tt_bfp4_modules),
            "hc_sinkhorn": "TT BF16/11-iteration emulation" if args.emulate_tt_hc else "official FP32/20-iteration",
            "patched_module_count": len(patched),
            "patched_module_names_sha256": hashlib.sha256("\n".join(patched).encode()).hexdigest(),
        },
        "runtime": {
            "kind": "official-model-cpu-kernel-translation-with-tt-bfp2-gate-up",
            "torch": torch.__version__,
            "threads": args.threads,
            "layers": args.layers,
            "command": " ".join(sys.argv),
            "runner": str(RUNNER_PATH),
            "runner_sha256": hashlib.sha256(RUNNER_PATH.read_bytes()).hexdigest(),
            "base_cpu_runner_sha256": hashlib.sha256(cpu.RUNNER_PATH.read_bytes()).hexdigest(),
            "load": asdict(load_report),
        },
        "prompt": {
            "kind": "native-terminal-tools" if args.terminal_task_file else "aime24",
            "record": None if args.terminal_task_file else args.prompt_record,
            "task_file": str(args.terminal_task_file.resolve()) if args.terminal_task_file else None,
            "source_field": "task_file" if args.terminal_task_file else "doc.problem",
            "expected_answer": str(record.get("doc", {}).get("answer")),
            "rendered_text": rendered,
            "token_ids": prompt_tokens,
            "tokens": len(prompt_tokens),
        },
        "teacher_reference": str(args.teacher_reference.resolve()) if args.teacher_reference else None,
        "evaluation": {
            "requested_tokens": args.tokens,
            "target_token_ids": [],
            "candidate_top1_token_ids": [],
            "candidate_top100_token_ids": [],
            "target_ranks": [],
            "step_seconds": [],
        },
    }
    _write_json(args.output, metadata)

    input_ids = torch.tensor(prompt_tokens, dtype=torch.long).unsqueeze(0)
    captured_prefill_kv: torch.Tensor | None = None
    original_prefill_sparse_attn = None
    if args.capture_prefill_kv_block is not None:
        if args.layers != 1:
            raise ValueError("prefill KV block capture requires --layers 1")
        block_start = args.capture_prefill_kv_block_start
        if block_start < 0 or block_start % 128 or block_start + 128 > len(prompt_tokens):
            raise ValueError("prefill KV block start must select a complete aligned 128-token prompt block")
        original_prefill_sparse_attn = official.sparse_attn

        def capture_prefill_sparse_attn(q, kv, attn_sink, topk_idxs, softmax_scale):
            nonlocal captured_prefill_kv
            captured_prefill_kv = kv[0, block_start : block_start + 128].detach().float().cpu().clone()
            return original_prefill_sparse_attn(q, kv, attn_sink, topk_idxs, softmax_scale)

        official.sparse_attn = capture_prefill_sparse_attn
    started = time.perf_counter()
    output_ids, logits, _ = model(input_ids, 0)
    if original_prefill_sparse_attn is not None:
        official.sparse_attn = original_prefill_sparse_attn
        if captured_prefill_kv is None:
            raise RuntimeError("prefill KV block capture did not observe sparse attention")
        args.capture_prefill_kv_block.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "schema_version": 1,
                "runtime": "official-model-cpu-prefill-kv",
                "checkpoint": str(checkpoint),
                "prompt_token_ids": prompt_tokens,
                "layer": 0,
                "block_start": args.capture_prefill_kv_block_start,
                "kv_rows": {"official_cache_dtype": captured_prefill_kv},
            },
            args.capture_prefill_kv_block,
        )
        metadata["runtime"]["prefill_kv_block_capture"] = str(args.capture_prefill_kv_block.resolve())
    for handle in capture_handles:
        handle.remove()
    if original_sparse_attn is not None:
        official.sparse_attn = original_sparse_attn
    if original_apply_rotary_emb is not None:
        official.apply_rotary_emb = original_apply_rotary_emb
    if original_layer_hc_pre is not None:
        model.layers[0].hc_pre = original_layer_hc_pre
    if original_layer_hc_post is not None:
        model.layers[0].hc_post = original_layer_hc_post
    if args.capture_layer_states:
        if captured_embedding is None or len(captured_layers) != args.layers:
            raise RuntimeError(
                f"captured embedding={captured_embedding is not None} and "
                f"{len(captured_layers)}/{args.layers} layer states"
            )
        args.capture_layer_states.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "schema_version": 1,
                "runtime": "official-model-cpu-with-tt-bfp2-gate-up",
                "checkpoint": str(checkpoint),
                "prompt_token_ids": prompt_tokens,
                "bfp4_layers": sorted(bfp4_layers),
                "bfp4_projections": [f"{layer}:{projection}" for layer, projection in sorted(bfp4_projections)],
                "embedding_last_token": captured_embedding,
                "layer_last_token": captured_layers,
            },
            args.capture_layer_states,
        )
        metadata["runtime"]["layer_state_capture"] = str(args.capture_layer_states.resolve())
        _write_json(args.output, metadata)
    if args.capture_layer_boundaries:
        # The inverse-RoPE head capture is currently TT-only; the raw attention
        # head boundary is sufficient to isolate projection from sparse-attn
        # divergence without replacing the official Attention.forward method.
        expected_boundaries = {
            "attention_post",
            "attention_comb",
            "attention_input",
            "attention_collapsed",
            "query_rank",
            "query_heads",
            "kv_heads",
            "attention_heads",
            "attention_heads_inverse_rope",
            "output_lora",
            "attention_output",
            "attention_streams",
            "ffn_post",
            "ffn_comb",
            "ffn_collapsed",
            "ffn_input",
            "ffn_output",
            "layer_output",
        }
        if set(captured_boundaries) != expected_boundaries:
            raise RuntimeError(
                f"captured boundaries {sorted(captured_boundaries)} do not match {sorted(expected_boundaries)}"
            )
        args.capture_layer_boundaries.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "schema_version": 1,
                "runtime": "official-model-cpu-with-tt-policy-emulation",
                "checkpoint": str(checkpoint),
                "prompt_token_ids": prompt_tokens,
                "layer": 0,
                "boundary_last_token": captured_boundaries,
            },
            args.capture_layer_boundaries,
        )
        metadata["runtime"]["layer_boundary_capture"] = str(args.capture_layer_boundaries.resolve())
        _write_json(args.output, metadata)
    captured_decode_embedding: torch.Tensor | None = None
    captured_decode_layers: dict[int, torch.Tensor] = {}
    captured_decode_boundaries: dict[str, torch.Tensor] = {}
    for step in range(args.tokens):
        if step:
            input_token = metadata["evaluation"]["target_token_ids"][-1]
            started = time.perf_counter()
            decode_capture_handles = []
            if args.capture_decode_layer_states is not None and step == args.capture_decode_step:

                def capture_decode_embedding(
                    _module: torch.nn.Module, _inputs: tuple[torch.Tensor, ...], output: torch.Tensor
                ) -> None:
                    nonlocal captured_decode_embedding
                    captured_decode_embedding = (
                        output[:, -1].unsqueeze(1).repeat(1, model.hc_mult, 1).detach().float().cpu().clone()
                    )

                def capture_decode_layer(layer_idx: int):
                    def hook(
                        _module: torch.nn.Module, _inputs: tuple[torch.Tensor, ...], output: torch.Tensor
                    ) -> None:
                        captured_decode_layers[layer_idx] = output[:, -1].detach().float().cpu().clone()

                    return hook

                decode_capture_handles.append(model.embed.register_forward_hook(capture_decode_embedding))
                decode_capture_handles.extend(
                    layer.register_forward_hook(capture_decode_layer(layer_idx))
                    for layer_idx, layer in enumerate(model.layers)
                )
            boundary_cleanup = None
            if args.capture_decode_layer_boundaries is not None and step == args.capture_decode_step:
                if args.layers != 1:
                    raise ValueError("decode boundary capture requires --layers 1")
                boundary_cleanup = _install_layer0_boundary_capture(model, official, captured_decode_boundaries)
            try:
                output_ids, logits, _ = model(
                    torch.tensor([[input_token]], dtype=torch.long),
                    len(prompt_tokens) + step - 1,
                )
            finally:
                if boundary_cleanup is not None:
                    boundary_cleanup()
            for handle in decode_capture_handles:
                handle.remove()
            if args.capture_decode_layer_states is not None and step == args.capture_decode_step:
                if captured_decode_embedding is None or len(captured_decode_layers) != args.layers:
                    raise RuntimeError(
                        f"captured decode embedding={captured_decode_embedding is not None} and "
                        f"{len(captured_decode_layers)}/{args.layers} layer states"
                    )
                args.capture_decode_layer_states.parent.mkdir(parents=True, exist_ok=True)
                torch.save(
                    {
                        "schema_version": 1,
                        "runtime": "official-model-cpu-with-tt-policy-emulation-eager-decode",
                        "checkpoint": str(checkpoint),
                        "prompt_token_ids": prompt_tokens,
                        "decode_step": step,
                        "decode_position": len(prompt_tokens) + step - 1,
                        "decode_input_token": input_token,
                        "bfp4_layers": sorted(bfp4_layers),
                        "bfp4_projections": [
                            f"{layer}:{projection}" for layer, projection in sorted(bfp4_projections)
                        ],
                        "embedding_last_token": captured_decode_embedding,
                        "layer_last_token": captured_decode_layers,
                    },
                    args.capture_decode_layer_states,
                )
                metadata["runtime"]["decode_layer_state_capture"] = str(
                    args.capture_decode_layer_states.resolve()
                )
            if args.capture_decode_layer_boundaries is not None and step == args.capture_decode_step:
                if set(captured_decode_boundaries) != LAYER0_BOUNDARY_NAMES:
                    raise RuntimeError(
                        f"captured decode boundaries {sorted(captured_decode_boundaries)} do not match "
                        f"{sorted(LAYER0_BOUNDARY_NAMES)}"
                    )
                args.capture_decode_layer_boundaries.parent.mkdir(parents=True, exist_ok=True)
                torch.save(
                    {
                        "schema_version": 1,
                        "runtime": "official-model-cpu-with-tt-policy-emulation-eager-decode-boundaries",
                        "checkpoint": str(checkpoint),
                        "prompt_token_ids": prompt_tokens,
                        "decode_step": step,
                        "decode_position": len(prompt_tokens) + step - 1,
                        "decode_input_token": input_token,
                        "bfp4_layers": sorted(bfp4_layers),
                        "bfp4_projections": [
                            f"{layer}:{projection}" for layer, projection in sorted(bfp4_projections)
                        ],
                        "layer": 0,
                        "boundary_last_token": captured_decode_boundaries,
                    },
                    args.capture_decode_layer_boundaries,
                )
                metadata["runtime"]["decode_layer_boundary_capture"] = str(
                    args.capture_decode_layer_boundaries.resolve()
                )
        elapsed = time.perf_counter() - started
        top100 = [int(token) for token in logits.float().topk(100, dim=-1).indices[0].tolist()]
        target = reference_tokens[step] if reference_tokens else int(output_ids.item())
        rank = top100.index(target) + 1 if target in top100 else None
        metadata["evaluation"]["target_token_ids"].append(target)
        metadata["evaluation"]["candidate_top1_token_ids"].append(top100[0])
        metadata["evaluation"]["candidate_top100_token_ids"].append(top100)
        metadata["evaluation"]["target_ranks"].append(rank)
        metadata["evaluation"]["step_seconds"].append(elapsed)
        metadata["evaluation"]["candidate_completion_text"] = tokenizer.decode(
            metadata["evaluation"]["candidate_top1_token_ids"]
        )
        completed = step + 1
        ranks = metadata["evaluation"]["target_ranks"]
        metadata["evaluation"].update(
            completed_tokens=completed,
            top1=sum(rank == 1 for rank in ranks) / completed,
            top5=sum(rank is not None and rank <= 5 for rank in ranks) / completed,
            top100=sum(rank is not None for rank in ranks) / completed,
        )
        _write_json(args.output, metadata)
        print(
            f"step={step:03d} target={target} top1={top100[0]} rank={rank} elapsed={elapsed:.3f}s",
            flush=True,
        )

    metadata["status"] = "complete" if args.layers == 43 and args.tokens == 100 else "reduced-validation"
    _write_json(args.output, metadata)
    return metadata


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--teacher-reference", type=Path)
    parser.add_argument(
        "--terminal-task-file",
        type=Path,
        help="free-run the first native-tool turn for this Terminal-Bench instruction",
    )
    parser.add_argument("--free-run", action="store_true", help="disable the default 43-layer teacher reference")
    parser.add_argument(
        "--capture-layer-states",
        type=Path,
        help="save embedding and per-layer last-token hidden states from the initial prefill",
    )
    parser.add_argument(
        "--capture-layer-boundaries",
        type=Path,
        help="save last-token attention/FFN inputs and outputs for a one-layer diagnostic",
    )
    parser.add_argument(
        "--capture-decode-layer-states",
        type=Path,
        help="save embedding and per-layer states for one post-prefill decode step",
    )
    parser.add_argument(
        "--capture-decode-layer-boundaries",
        type=Path,
        help="save layer-0 mHC/attention/FFN boundaries for one post-prefill decode step",
    )
    parser.add_argument(
        "--capture-prefill-kv-block",
        type=Path,
        help="save one aligned 128-row layer-0 KV block from the initial prompt",
    )
    parser.add_argument("--capture-prefill-kv-block-start", type=int, default=256)
    parser.add_argument(
        "--capture-decode-step",
        type=int,
        default=3,
        help="zero-based generated-token step to capture (must be at least 1)",
    )
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--prompt-record", type=int, default=0)
    parser.add_argument("--layers", type=int, default=1)
    parser.add_argument("--prompt-limit", type=int, default=8)
    parser.add_argument("--tokens", type=int, default=1)
    parser.add_argument("--max-seq-len", type=int, default=256)
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument(
        "--emulate-tt-bfp4",
        action="store_true",
        help="round-trip every official packed-FP4 linear through exact TT BFP4_B host semantics",
    )
    parser.add_argument(
        "--emulate-tt-hc",
        action="store_true",
        help="use the selected TT BF16/11-iteration mHC pre/post boundary policy",
    )
    parser.add_argument(
        "--bfp4-layers",
        type=int,
        nargs="*",
        default=(),
        help="zero-based routed gate/up layers to retain at the source/BFP4 baseline",
    )
    parser.add_argument(
        "--bfp4-projections",
        nargs="*",
        default=(),
        metavar="LAYER:w1|w3",
        help="individual routed gate/up projections to retain at the source/BFP4 baseline",
    )
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    if not 1 <= args.layers <= 43:
        parser.error("--layers must be in [1, 43]")
    if args.tokens < 1:
        parser.error("--tokens must be positive")
    if (
        args.capture_decode_layer_states is not None or args.capture_decode_layer_boundaries is not None
    ) and not 1 <= args.capture_decode_step < args.tokens:
        parser.error("--capture-decode-step must be in [1, --tokens) when decode capture is requested")
    if args.capture_decode_layer_boundaries is not None and args.layers != 1:
        parser.error("--capture-decode-layer-boundaries requires --layers 1")
    if args.prompt_limit < 0:
        parser.error("--prompt-limit must be nonnegative (0 means full prompt)")
    if len(set(args.bfp4_layers)) != len(args.bfp4_layers):
        parser.error("--bfp4-layers must not contain duplicates")
    if any(layer < 0 or layer >= args.layers for layer in args.bfp4_layers):
        parser.error("--bfp4-layers must be within the selected --layers range")
    parsed_projections = []
    for value in args.bfp4_projections:
        pieces = value.split(":", 1)
        if len(pieces) != 2 or not pieces[0].isdigit() or pieces[1] not in {"w1", "w3"}:
            parser.error("--bfp4-projections values must have the form LAYER:w1 or LAYER:w3")
        parsed_projections.append((int(pieces[0]), pieces[1]))
    if len(set(parsed_projections)) != len(parsed_projections):
        parser.error("--bfp4-projections must not contain duplicates")
    if any(layer < 0 or layer >= args.layers for layer, _ in parsed_projections):
        parser.error("--bfp4-projections layers must be within the selected --layers range")
    if args.teacher_reference is not None and args.free_run:
        parser.error("--teacher-reference is mutually exclusive with --free-run")
    if args.teacher_reference is None and args.terminal_task_file is None and not args.free_run and args.layers == 43:
        args.teacher_reference = DEFAULT_REFERENCE
    return args


def main() -> None:
    args = parse_args()
    if args.self_test:
        run_self_test()
        return
    run(args)


if __name__ == "__main__":
    main()
