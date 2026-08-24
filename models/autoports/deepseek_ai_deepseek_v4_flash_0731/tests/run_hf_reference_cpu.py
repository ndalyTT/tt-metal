#!/usr/bin/env python3
"""Generate the exact-checkpoint AIME24 control without an NVIDIA runtime.

The upstream DeepSeek-V4 reference model is usable only with CUDA/TileLang.
This runner imports that model unchanged and supplies CPU implementations of
the five custom kernels.  Source FP8/FP4 tensors stay memory-mapped in their
official packed representation; only parameters that upstream conversion
materializes as FP32/BF16 are copied.  Consequently the 43-layer control fits
on a 256-GiB host without changing model weights or routing semantics.

This is an HF/checkpoint reference utility only.  It is not a TT fallback and
is never imported by the TT model or generator.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import importlib.util
import json
import math
import os
import struct
import sys
import time
import types
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from safetensors import safe_open
from transformers import AutoTokenizer

REPO_ROOT = Path(__file__).resolve().parents[4]
AUTO_PORT_ROOT = Path(__file__).resolve().parents[1]
RUNNER_PATH = Path(__file__).resolve()
DEFAULT_CHECKPOINT = Path("/home/ttuser/deepseekv4flash/model_assets/DeepSeek-V4-Flash-0731")
DEFAULT_PROMPTS = REPO_ROOT / "models/demos/deepseek_v3/demo/aime_under_8k_prompts.json"
DEFAULT_OUTPUT = AUTO_PORT_ROOT / "doc/full_model/aime24_hf_reference_100_cpu.json"
FP4_LEVELS = torch.tensor((0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0), dtype=torch.float32)
FP4_TABLE = torch.tensor(
    (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0),
    dtype=torch.float32,
)


def _as_matrix(x: torch.Tensor) -> tuple[torch.Tensor, int, int]:
    width = x.shape[-1]
    return x.reshape(-1, width), x.numel() // width, width


def _round_power_of_two_scale(amax: torch.Tensor, maximum: float) -> torch.Tensor:
    return torch.pow(2.0, torch.ceil(torch.log2(amax / maximum)))


def act_quant(
    x: torch.Tensor,
    block_size: int = 128,
    scale_fmt: str | None = None,
    scale_dtype: torch.dtype = torch.float32,
    inplace: bool = False,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """CPU equivalent of the upstream blockwise FP8 QAT kernel."""

    z = x.contiguous()
    flat, rows, width = _as_matrix(z)
    if width % block_size:
        raise ValueError(f"last dimension {width} is not divisible by block size {block_size}")
    blocks = flat.float().reshape(rows, width // block_size, block_size)
    amax = blocks.abs().amax(dim=-1).clamp_min_(1e-4)
    scale = _round_power_of_two_scale(amax, 448.0) if scale_fmt is not None else amax / 448.0
    quant = (blocks / scale.unsqueeze(-1)).clamp_(-448.0, 448.0).to(torch.float8_e4m3fn)
    stored_scale = scale.to(scale_dtype)
    if inplace:
        simulated = (quant.float() * scale.unsqueeze(-1)).reshape_as(z).to(z.dtype)
        x.copy_(simulated)
        return x
    return quant.reshape_as(z), stored_scale.reshape(*z.shape[:-1], width // block_size).contiguous()


def fp4_act_quant(x: torch.Tensor, block_size: int = 32, inplace: bool = False):
    """CPU equivalent of the upstream E2M1 power-of-two QAT kernel."""

    z = x.contiguous()
    flat, rows, width = _as_matrix(z)
    if width % block_size:
        raise ValueError(f"last dimension {width} is not divisible by block size {block_size}")
    blocks = flat.float().reshape(rows, width // block_size, block_size)
    minimum = 6.0 * (2.0**-126)
    amax = blocks.abs().amax(dim=-1).clamp_min_(minimum)
    scale = _round_power_of_two_scale(amax, 6.0)
    normalized = (blocks / scale.unsqueeze(-1)).clamp_(-6.0, 6.0)
    boundaries = normalized.new_tensor((0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0))
    level_index = torch.bucketize(normalized.abs(), boundaries)
    # bucketize chooses the lower bin on every exact midpoint. E2M1 uses RNE:
    # ties at .75, 1.75, and 3.5 select the upper even code; the other ties
    # select the lower even code.
    magnitude = normalized.abs()
    for upper_tie in (1, 3, 5):
        level_index += magnitude == boundaries[upper_tie]
    values = FP4_LEVELS.to(normalized.device)[level_index]
    negative = torch.signbit(normalized)
    values = torch.where(negative, -values, values)
    if inplace:
        x.copy_((values * scale.unsqueeze(-1)).reshape_as(z).to(z.dtype))
        return x

    codes = torch.where(negative, level_index + 8, level_index).to(torch.uint8).reshape(rows, width)
    packed = codes[:, 0::2] | (codes[:, 1::2] << 4)
    packed = packed.view(torch.float4_e2m1fn_x2).reshape(*z.shape[:-1], width // 2)
    stored_scale = scale.to(torch.float8_e8m0fnu).reshape(*z.shape[:-1], width // block_size)
    return packed, stored_scale.contiguous()


def _dequantize_activation(a: torch.Tensor, a_s: torch.Tensor, block_size: int = 128) -> torch.Tensor:
    flat, rows, width = _as_matrix(a)
    scales = a_s.float().reshape(rows, width // block_size).repeat_interleave(block_size, dim=-1)
    return flat.float() * scales


def fp8_gemm(
    a: torch.Tensor,
    a_s: torch.Tensor,
    b: torch.Tensor,
    b_s: torch.Tensor,
    scale_dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """FP32-accumulating CPU equivalent of the upstream FP8 GEMM."""

    del scale_dtype
    shape = a.shape[:-1]
    a_matrix = _dequantize_activation(a, a_s)
    out_features, width = b.shape
    scale_rows = b_s.float().repeat_interleave(128, dim=0)[:out_features]
    result = torch.empty((a_matrix.shape[0], out_features), dtype=torch.get_default_dtype())
    rows_per_chunk = int(os.getenv("DEEPSEEK_CPU_REFERENCE_GEMM_ROWS", "1024"))
    for begin in range(0, out_features, rows_per_chunk):
        end = min(begin + rows_per_chunk, out_features)
        scales = scale_rows[begin:end].repeat_interleave(128, dim=1)[:, :width]
        weight = b[begin:end].float() * scales
        result[:, begin:end] = torch.mm(a_matrix, weight.t()).to(result.dtype)
    return result.reshape(*shape, out_features)


def _unpack_fp4_rows(packed: torch.Tensor) -> torch.Tensor:
    raw = packed.view(torch.uint8)
    low = raw & 0x0F
    high = raw >> 4
    table = FP4_TABLE.to(raw.device)
    return torch.stack((table[low.long()], table[high.long()]), dim=-1).flatten(-2)


def fp4_gemm(
    a: torch.Tensor,
    a_s: torch.Tensor,
    b: torch.Tensor,
    b_s: torch.Tensor,
    scale_dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """FP32-accumulating CPU equivalent of the upstream FP8 x FP4 GEMM."""

    del scale_dtype
    shape = a.shape[:-1]
    a_matrix = _dequantize_activation(a, a_s)
    out_features = b.shape[0]
    logical_width = b.shape[1] * 2
    result = torch.empty((a_matrix.shape[0], out_features), dtype=torch.get_default_dtype())
    rows_per_chunk = int(os.getenv("DEEPSEEK_CPU_REFERENCE_FP4_ROWS", "256"))
    for begin in range(0, out_features, rows_per_chunk):
        end = min(begin + rows_per_chunk, out_features)
        weight = _unpack_fp4_rows(b[begin:end])
        scales = b_s[begin:end].float().repeat_interleave(32, dim=1)[:, :logical_width]
        weight.mul_(scales)
        result[:, begin:end] = torch.mm(a_matrix, weight.t()).to(result.dtype)
    return result.reshape(*shape, out_features)


def sparse_attn(
    q: torch.Tensor,
    kv: torch.Tensor,
    attn_sink: torch.Tensor,
    topk_idxs: torch.Tensor,
    softmax_scale: float,
) -> torch.Tensor:
    """Indexed attention with the upstream online-64 softmax recurrence."""

    batch = q.shape[0]
    padding = (-topk_idxs.shape[-1]) % 64
    if padding:
        topk_idxs = F.pad(topk_idxs, (0, padding), value=-1)
    valid = topk_idxs != -1
    safe_indices = topk_idxs.masked_fill(~valid, 0).long()
    batch_indices = torch.arange(batch).reshape(batch, 1, 1).expand_as(safe_indices)
    gathered = kv[batch_indices, safe_indices]
    gathered.masked_fill_(~valid.unsqueeze(-1), 0)
    scores = torch.einsum("bshd,bskd->bshk", q.float(), gathered.float()) * softmax_scale
    scores.masked_fill_(~valid.unsqueeze(2), float("-inf"))

    # Preserve the TileLang kernel's block boundary: probabilities are cast to
    # BF16 before each value GEMM, whereas the running maximum, denominator,
    # numerator, and inter-block rescaling remain FP32.  A one-shot global
    # softmax changes those BF16 values and is not numerically equivalent.
    scores_max = torch.full(scores.shape[:-1], float("-inf"), dtype=torch.float32)
    denominator = torch.zeros_like(scores_max)
    numerator = torch.zeros((*scores_max.shape, q.shape[-1]), dtype=torch.float32)
    for begin in range(0, scores.shape[-1], 64):
        end = begin + 64
        block_scores = scores[..., begin:end]
        previous_max = scores_max
        scores_max = torch.maximum(previous_max, block_scores.amax(dim=-1))
        scores_scale = torch.exp(previous_max - scores_max)
        exp_scores = torch.exp(block_scores - scores_max.unsqueeze(-1))
        denominator = denominator * scores_scale + exp_scores.sum(dim=-1)
        block_output = torch.einsum(
            "bshk,bskd->bshd",
            exp_scores.to(q.dtype).float(),
            gathered[..., begin:end, :].float(),
        )
        numerator = numerator * scores_scale.unsqueeze(-1) + block_output

    sink = attn_sink.float().reshape(1, 1, -1)
    denominator += torch.exp(sink - scores_max)
    return (numerator / denominator.unsqueeze(-1)).to(q.dtype)


def hc_split_sinkhorn(
    mixes: torch.Tensor,
    hc_scale: torch.Tensor,
    hc_base: torch.Tensor,
    hc_mult: int = 4,
    sinkhorn_iters: int = 20,
    eps: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Literal Torch translation of the upstream HC split/Sinkhorn kernel."""

    pre_logits, post_logits, comb_logits = torch.split(mixes, (hc_mult, hc_mult, hc_mult * hc_mult), -1)
    pre_base, post_base, comb_base = torch.split(hc_base, (hc_mult, hc_mult, hc_mult * hc_mult), -1)
    pre = torch.sigmoid(pre_logits * hc_scale[0] + pre_base) + eps
    post = 2.0 * torch.sigmoid(post_logits * hc_scale[1] + post_base)
    comb = (comb_logits * hc_scale[2] + comb_base).reshape(*mixes.shape[:-1], hc_mult, hc_mult)
    comb = comb.softmax(dim=-1) + eps
    comb = comb / (comb.sum(dim=-2, keepdim=True) + eps)
    for _ in range(sinkhorn_iters - 1):
        comb = comb / (comb.sum(dim=-1, keepdim=True) + eps)
        comb = comb / (comb.sum(dim=-2, keepdim=True) + eps)
    return pre, post, comb


def hadamard_transform(x: torch.Tensor, scale: float = 1.0) -> torch.Tensor:
    """CPU Walsh-Hadamard transform used by the sparse indexer QAT path."""

    width = x.shape[-1]
    if width <= 0 or width & (width - 1):
        raise ValueError(f"Hadamard width must be a power of two, got {width}")
    dtype = x.dtype
    result = x.float()
    stride = 1
    while stride < width:
        view = result.reshape(*result.shape[:-1], -1, stride * 2)
        left = view[..., :stride]
        right = view[..., stride:]
        result = torch.cat((left + right, left - right), dim=-1).reshape_as(result)
        stride *= 2
    return (result * scale).to(dtype)


def _install_cpu_kernel_modules() -> None:
    kernel = types.ModuleType("kernel")
    kernel.act_quant = act_quant
    kernel.fp4_act_quant = fp4_act_quant
    kernel.fp8_gemm = fp8_gemm
    kernel.fp4_gemm = fp4_gemm
    kernel.sparse_attn = sparse_attn
    kernel.hc_split_sinkhorn = hc_split_sinkhorn
    sys.modules["kernel"] = kernel

    hadamard = types.ModuleType("fast_hadamard_transform")
    hadamard.hadamard_transform = hadamard_transform
    sys.modules["fast_hadamard_transform"] = hadamard


def _load_source_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def _dequantize_wo_a(weight: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    out_features, in_features = weight.shape
    expected = (math.ceil(out_features / 128), math.ceil(in_features / 128))
    if tuple(scale.shape) != expected:
        raise ValueError(f"wo_a scale shape {tuple(scale.shape)} != {expected}")
    output = torch.empty_like(weight, dtype=torch.bfloat16)
    for begin in range(0, out_features, 1024):
        end = min(begin + 1024, out_features)
        scales = scale.float().repeat_interleave(128, 0)[begin:end].repeat_interleave(128, 1)[:, :in_features]
        output[begin:end] = (weight[begin:end].float() * scales).bfloat16()
    return output


def _replace_parameter(model: torch.nn.Module, name: str, value: torch.Tensor) -> None:
    parent_name, _, leaf = name.rpartition(".")
    parent = model.get_submodule(parent_name) if parent_name else model
    parent._parameters[leaf] = torch.nn.Parameter(value, requires_grad=False)


@dataclass
class LoadReport:
    expected_parameters: int
    loaded_parameters: int
    memory_mapped_parameters: int
    converted_parameters: int
    loaded_bytes: int
    elapsed_seconds: float


def load_official_checkpoint(model: torch.nn.Module, checkpoint: Path) -> LoadReport:
    """Assign raw tensors shard-wise, reproducing the official converter rules."""

    started = time.perf_counter()
    with (checkpoint / "model.safetensors.index.json").open() as handle:
        weight_map: dict[str, str] = json.load(handle)["weight_map"]
    expected = {name: (tuple(parameter.shape), parameter.dtype) for name, parameter in model.named_parameters()}
    by_shard: dict[str, list[str]] = {}
    missing = []
    for name in expected:
        shard = weight_map.get(name)
        if shard is None:
            missing.append(name)
        else:
            by_shard.setdefault(shard, []).append(name)
    if missing:
        raise KeyError(f"official checkpoint is missing {len(missing)} model parameters: {missing[:8]}")

    loaded = 0
    mapped = 0
    converted = 0
    loaded_bytes = 0
    for shard_index, (shard, names) in enumerate(sorted(by_shard.items()), start=1):
        with safe_open(checkpoint / shard, framework="pt", device="cpu") as handle:
            for name in names:
                raw = handle.get_tensor(name)
                target_shape, target_dtype = expected[name]
                if name.endswith(".attn.wo_a.weight"):
                    raw = _dequantize_wo_a(raw, handle.get_tensor(name.replace("weight", "scale")))
                    converted += 1
                elif target_dtype == torch.float4_e2m1fn_x2 and raw.dtype == torch.int8:
                    raw = raw.view(torch.float4_e2m1fn_x2)
                    mapped += 1
                elif raw.dtype != target_dtype:
                    raw = raw.to(target_dtype)
                    converted += 1
                else:
                    mapped += 1
                if tuple(raw.shape) != target_shape:
                    raise ValueError(f"{name}: loaded shape {tuple(raw.shape)} != model shape {target_shape}")
                _replace_parameter(model, name, raw)
                loaded += 1
                loaded_bytes += raw.numel() * raw.element_size()
        print(
            f"loaded shard {shard_index}/{len(by_shard)} {shard}: "
            f"{len(names)} parameters; host available={_available_gib():.1f} GiB",
            flush=True,
        )

    # Upstream Linear stores a convenience pointer on quantized weight tensors.
    for module in model.modules():
        weight = getattr(module, "weight", None)
        scale = getattr(module, "scale", None)
        if isinstance(weight, torch.Tensor) and isinstance(scale, torch.Tensor):
            weight.scale = scale
    return LoadReport(
        expected_parameters=len(expected),
        loaded_parameters=loaded,
        memory_mapped_parameters=mapped,
        converted_parameters=converted,
        loaded_bytes=loaded_bytes,
        elapsed_seconds=time.perf_counter() - started,
    )


def _available_gib() -> float:
    try:
        for line in Path("/proc/meminfo").read_text().splitlines():
            if line.startswith("MemAvailable:"):
                return int(line.split()[1]) / (1024**2)
    except OSError:
        pass
    return float("nan")


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def _sha256_tokens(tokens: list[int]) -> str:
    # Match the existing autoport evidence convention: little-endian int64
    # token storage rather than a formatting-dependent JSON serialization.
    payload = struct.pack(f"<{len(tokens)}q", *tokens)
    return hashlib.sha256(payload).hexdigest()


def _official_prompt(checkpoint: Path, prompt_record: int) -> tuple[dict[str, Any], str, list[int], Any]:
    encoder = _load_source_module("deepseek_v4_encoding_cpu_reference", checkpoint / "encoding/encoding_dsv4.py")
    records = json.loads(DEFAULT_PROMPTS.read_text())
    record = records[prompt_record]
    # Use the problem statement itself, matching run_full_model_probe.py and
    # avoiding the evaluation harness's extra "Answer:" suffix in chat input.
    rendered = encoder.encode_messages(
        [{"role": "user", "content": record["doc"]["problem"]}],
        thinking_mode="thinking",
        reasoning_effort="low",
    )
    tokenizer = AutoTokenizer.from_pretrained(checkpoint, local_files_only=True)
    tokens = tokenizer.encode(rendered)
    return record, rendered, tokens, tokenizer


def _checkpoint_revision(checkpoint: Path) -> str | None:
    metadata_root = checkpoint / ".cache/huggingface/download"
    revisions: set[str] = set()
    for metadata in metadata_root.rglob("*.metadata"):
        lines = metadata.read_text().splitlines()
        if lines:
            revisions.add(lines[0].strip())
    if not revisions:
        return None
    if len(revisions) != 1:
        raise ValueError(f"checkpoint metadata contains conflicting revisions: {sorted(revisions)}")
    return revisions.pop()


def _source_hashes(checkpoint: Path) -> dict[str, str]:
    paths = (
        "inference/model.py",
        "inference/kernel.py",
        "inference/config.json",
        "encoding/encoding_dsv4.py",
        "tokenizer.json",
        "model.safetensors.index.json",
    )
    return {relative: hashlib.sha256((checkpoint / relative).read_bytes()).hexdigest() for relative in paths}


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n")
    temporary.replace(path)


def run_self_test() -> None:
    torch.manual_seed(7)
    torch.set_default_dtype(torch.bfloat16)
    x = torch.randn(3, 256, dtype=torch.bfloat16)
    q, q_scale = act_quant(x, 128, "ue8m0", torch.float8_e8m0fnu)
    assert q.dtype == torch.float8_e4m3fn and q_scale.dtype == torch.float8_e8m0fnu
    simulated = x.clone()
    act_quant(simulated, 128, "ue8m0", torch.float8_e8m0fnu, True)
    expected_simulated = (q.float() * q_scale.float().reshape(3, 2).repeat_interleave(128, dim=-1)).bfloat16()
    torch.testing.assert_close(simulated, expected_simulated, rtol=0, atol=0)

    fp8_weight = torch.randn(64, 256).clamp(-4, 4).to(torch.float8_e4m3fn)
    fp8_scale = torch.tensor([[0.5, 2.0]], dtype=torch.float8_e8m0fnu)
    actual_fp8 = fp8_gemm(q, q_scale, fp8_weight, fp8_scale).float()
    dequant_fp8_weight = fp8_weight.float() * fp8_scale.float().repeat_interleave(128, 1)
    expected_fp8 = torch.mm(_dequantize_activation(q, q_scale), dequant_fp8_weight.t()).bfloat16().float()
    torch.testing.assert_close(actual_fp8, expected_fp8, rtol=0, atol=0)

    raw = torch.randint(0, 256, (32, 128), dtype=torch.uint8).view(torch.float4_e2m1fn_x2)
    signed_zero = _unpack_fp4_rows(torch.tensor([[0x08]], dtype=torch.uint8).view(torch.float4_e2m1fn_x2))
    assert torch.signbit(signed_zero[0, 0]) and not torch.signbit(signed_zero[0, 1])
    weight_scale = torch.ones(32, 8, dtype=torch.float8_e8m0fnu)
    actual = fp4_gemm(q, q_scale, raw, weight_scale).float()
    expected_weight = _unpack_fp4_rows(raw)
    expected = torch.mm(_dequantize_activation(q, q_scale), expected_weight.t()).bfloat16().float()
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)

    midpoint_input = torch.zeros(32, dtype=torch.bfloat16)
    midpoint_input[:7] = torch.tensor((0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0), dtype=torch.bfloat16)
    midpoint_input[7:14] = -midpoint_input[:7]
    midpoint_input[14] = 6.0  # Forces a scale of exactly one.
    midpoint_input[15] = -0.0
    fp4_act_quant(midpoint_input, 32, True)
    expected_midpoints = torch.tensor((0.0, 1.0, 1.0, 2.0, 2.0, 4.0, 4.0), dtype=torch.bfloat16)
    torch.testing.assert_close(midpoint_input[:7], expected_midpoints, rtol=0, atol=0)
    torch.testing.assert_close(midpoint_input[7:14], -expected_midpoints, rtol=0, atol=0)
    assert torch.signbit(midpoint_input[15])

    mixes = torch.randn(2, 5, 24, dtype=torch.float32)
    pre, post, comb = hc_split_sinkhorn(mixes, torch.ones(3, dtype=torch.float32), torch.zeros(24, dtype=torch.float32))
    assert pre.shape == (2, 5, 4) and post.shape == (2, 5, 4) and comb.shape == (2, 5, 4, 4)
    torch.testing.assert_close(comb.sum(-1), torch.ones_like(comb.sum(-1)), rtol=2e-5, atol=2e-5)
    torch.testing.assert_close(comb.sum(-2), torch.ones_like(comb.sum(-2)), rtol=2e-5, atol=2e-5)

    # Exercise every online-softmax boundary used by the TileLang kernel.  The
    # high sink makes a one-shot global BF16 probability cast observably wrong
    # even for one block; 65/128/640 additionally verify recurrence rescaling.
    global_softmax_mismatches = 0
    for topk in (1, 63, 64, 65, 128, 640):
        q_attn = torch.randn(1, 2, 4, 16, dtype=torch.bfloat16)
        kv = torch.randn(1, topk + 8, 16, dtype=torch.bfloat16)
        indices = torch.arange(topk, dtype=torch.int32).reshape(1, 1, topk).expand(1, 2, topk).clone()
        if topk > 1:
            indices[0, 0, -max(1, topk // 7) :] = -1
        sinks = torch.tensor((-4.0, 0.0, 4.0, 20.0), dtype=torch.float32)
        output = sparse_attn(q_attn, kv, sinks, indices, 0.25)

        padded_indices = F.pad(indices, (0, (-topk) % 64), value=-1)
        valid = padded_indices != -1
        gathered = kv[torch.zeros_like(padded_indices, dtype=torch.long), padded_indices.clamp_min(0).long()]
        scores = torch.einsum("bshd,bskd->bshk", q_attn.float(), gathered.float()) * 0.25
        scores.masked_fill_(~valid.unsqueeze(2), float("-inf"))
        maximum = torch.full(scores.shape[:-1], float("-inf"), dtype=torch.float32)
        denominator = torch.zeros_like(maximum)
        expected_output = torch.zeros((*maximum.shape, q_attn.shape[-1]), dtype=torch.float32)
        for begin in range(0, scores.shape[-1], 64):
            block_scores = scores[..., begin : begin + 64]
            previous_max = maximum
            maximum = torch.maximum(previous_max, block_scores.amax(-1))
            rescale = torch.exp(previous_max - maximum)
            probabilities = torch.exp(block_scores - maximum.unsqueeze(-1))
            denominator = denominator * rescale + probabilities.sum(-1)
            block_output = torch.einsum(
                "bshk,bskd->bshd",
                probabilities.bfloat16().float(),
                gathered[..., begin : begin + 64, :].float(),
            )
            expected_output = expected_output * rescale.unsqueeze(-1) + block_output
        denominator += torch.exp(sinks.reshape(1, 1, -1) - maximum)
        expected_output = (expected_output / denominator.unsqueeze(-1)).bfloat16()
        torch.testing.assert_close(output, expected_output, rtol=0, atol=0)

        global_maximum = torch.maximum(scores.amax(-1), sinks.reshape(1, 1, -1))
        global_probabilities = torch.exp(scores - global_maximum.unsqueeze(-1))
        global_denominator = global_probabilities.sum(-1) + torch.exp(sinks.reshape(1, 1, -1) - global_maximum)
        global_output = torch.einsum("bshk,bskd->bshd", global_probabilities.bfloat16().float(), gathered.float())
        global_output = (global_output / global_denominator.unsqueeze(-1)).bfloat16()
        global_softmax_mismatches += torch.count_nonzero(
            output.view(torch.int16) != global_output.view(torch.int16)
        ).item()
    assert global_softmax_mismatches > 0
    hadamard_input = torch.randn(2, 128, dtype=torch.bfloat16)
    transformed = hadamard_transform(hadamard_input, 128**-0.5)
    assert transformed.shape == (2, 128) and torch.isfinite(transformed).all()
    restored = hadamard_transform(transformed, 128**-0.5)
    torch.testing.assert_close(restored, hadamard_input, rtol=0.02, atol=0.02)
    print("CPU kernel self-test: pass")


def run(args: argparse.Namespace) -> dict[str, Any]:
    checkpoint = args.checkpoint.resolve()
    record, rendered, prompt_tokens, tokenizer = _official_prompt(checkpoint, args.prompt_record)
    if args.prompt_limit:
        prompt_tokens = prompt_tokens[: args.prompt_limit]
    if len(prompt_tokens) + args.max_new_tokens > args.max_seq_len:
        raise ValueError("prompt plus completion exceeds --max-seq-len")

    _install_cpu_kernel_modules()
    official = _load_source_module("deepseek_v4_official_cpu_reference", checkpoint / "inference/model.py")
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
    print(f"instantiate official packed model: layers={args.layers}, available={_available_gib():.1f} GiB", flush=True)
    model = official.Transformer(model_args)
    model.requires_grad_(False)
    load_report = load_official_checkpoint(model, checkpoint)
    gc.collect()
    model.eval()
    print(f"checkpoint loaded in {load_report.elapsed_seconds:.1f}s; available={_available_gib():.1f} GiB", flush=True)

    metadata: dict[str, Any] = {
        "schema_version": 1,
        "status": "running",
        "model_id": "deepseek-ai/DeepSeek-V4-Flash-0731",
        "model_revision": _checkpoint_revision(checkpoint),
        "checkpoint": str(checkpoint),
        "runtime": {
            "kind": "official-model-cpu-kernel-translation",
            "torch": torch.__version__,
            "threads": args.threads,
            "layers": args.layers,
            "command": " ".join(sys.argv),
            "runner": str(RUNNER_PATH),
            "runner_sha256": hashlib.sha256(RUNNER_PATH.read_bytes()).hexdigest(),
            "source_model": str(checkpoint / "inference/model.py"),
            "source_kernel": str(checkpoint / "inference/kernel.py"),
            "source_sha256": _source_hashes(checkpoint),
            "packed_weights_memory_mapped": True,
            "load": asdict(load_report),
        },
        "prompt": {
            "source": str(DEFAULT_PROMPTS.relative_to(REPO_ROOT)),
            "record": args.prompt_record,
            "source_field": "doc.problem",
            "tokenizer_class": type(tokenizer).__name__,
            "jinja_chat_template_available": bool(tokenizer.chat_template),
            "rendering": "official encoding/encoding_dsv4.py::encode_messages",
            "competition": record.get("doc", {}).get("competition", "AIME 2024"),
            "expected_answer": str(record.get("doc", {}).get("answer")),
            "thinking_mode": "thinking",
            "reasoning_effort": "low",
            "characters": len(rendered),
            "tokens": len(prompt_tokens),
            "text_sha256": _sha256_text(rendered),
            "token_ids_sha256": _sha256_tokens(prompt_tokens),
            "rendered_text": rendered,
            "token_ids": prompt_tokens,
        },
        "generation": {
            "requested_tokens": args.max_new_tokens,
            "greedy": True,
            "completion_token_ids": [],
            "hf_top100_token_ids": [],
            "step_seconds": [],
            "completion_text": "",
        },
    }
    _write_json(args.output, metadata)

    input_ids = torch.tensor(prompt_tokens, dtype=torch.long).unsqueeze(0)
    started = time.perf_counter()
    output_ids, logits, _ = model(input_ids, 0)
    prefill_seconds = time.perf_counter() - started
    for step in range(args.max_new_tokens):
        if step:
            started = time.perf_counter()
            output_ids, logits, _ = model(output_ids.reshape(1, 1), len(prompt_tokens) + step - 1)
            elapsed = time.perf_counter() - started
        else:
            elapsed = prefill_seconds
        token = int(output_ids.item())
        top100 = logits.float().topk(100, dim=-1).indices[0].tolist()
        if token != top100[0]:
            raise AssertionError(f"greedy token {token} != top-1 token {top100[0]} at step {step}")
        metadata["generation"]["completion_token_ids"].append(token)
        metadata["generation"]["hf_top100_token_ids"].append(top100)
        metadata["generation"]["step_seconds"].append(elapsed)
        metadata["generation"]["completion_text"] = tokenizer.decode(
            metadata["generation"]["completion_token_ids"], skip_special_tokens=False
        )
        metadata["generation"]["completed_tokens"] = step + 1
        metadata["generation"]["prefill_seconds"] = prefill_seconds
        metadata["generation"]["decode_seconds"] = sum(metadata["generation"]["step_seconds"][1:])
        metadata["generation"]["decode_tokens_per_second"] = (
            step / metadata["generation"]["decode_seconds"] if step else None
        )
        _write_json(args.output, metadata)
        print(
            f"step={step:03d} token={token} elapsed={elapsed:.3f}s "
            f"available={_available_gib():.1f} GiB text={metadata['generation']['completion_text'][-80:]!r}",
            flush=True,
        )

    metadata["status"] = "complete" if args.layers == 43 and args.max_new_tokens == 100 else "reduced-validation"
    metadata["generation"]["exact_token_count"] = len(metadata["generation"]["completion_token_ids"])
    _write_json(args.output, metadata)
    return metadata


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--prompt-record", type=int, default=0)
    parser.add_argument("--layers", type=int, default=1)
    parser.add_argument("--prompt-limit", type=int, default=8)
    parser.add_argument("--max-new-tokens", type=int, default=1)
    parser.add_argument("--max-seq-len", type=int, default=256)
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    if not 1 <= args.layers <= 43:
        parser.error("--layers must be in [1, 43]")
    if args.max_new_tokens < 1:
        parser.error("--max-new-tokens must be positive")
    if args.prompt_limit < 0:
        parser.error("--prompt-limit must be nonnegative (0 means full prompt)")
    return args


def main() -> None:
    args = parse_args()
    if args.self_test:
        run_self_test()
        return
    run(args)


if __name__ == "__main__":
    main()
