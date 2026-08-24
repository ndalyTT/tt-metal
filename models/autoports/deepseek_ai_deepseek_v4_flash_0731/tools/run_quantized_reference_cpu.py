#!/usr/bin/env python3
"""Teacher-force the official model with TT BFP2 routed gate/up weights.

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

from models.autoports.deepseek_ai_deepseek_v4_flash_0731.tests import run_hf_reference_cpu as cpu

RUNNER_PATH = Path(__file__).resolve()
DEFAULT_CHECKPOINT = Path("/home/ttuser/deepseekv4flash/model_assets/DeepSeek-V4-Flash-0731")
DEFAULT_REFERENCE = RUNNER_PATH.parents[1] / "doc/full_model/aime24_hf_reference_100_cpu.json"
DEFAULT_OUTPUT = RUNNER_PATH.parents[1] / "doc/datatype_sweep/aime24_gate_up_bfp2_cpu.json"
BFP_BLOCK = 16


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
        weight = tt_bfp2b_round_trip(weight)
        result[:, begin:end] = torch.mm(activation_matrix, weight.float().t()).to(result.dtype)
    return result.reshape(*shape, out_features)


def _bfp2_gate_up_forward(module: torch.nn.Module, value: torch.Tensor) -> torch.Tensor:
    quantized, scale = cpu.act_quant(
        value,
        128,
        module._dsv4_scale_fmt,
        module._dsv4_scale_dtype,
    )
    return _bfp2_fp4_gemm(quantized, scale, module.weight, module.weight.scale)


def install_gate_up_policy(model: torch.nn.Module, official: types.ModuleType) -> list[str]:
    """Patch only routed expert W1/W3 modules and return their exact names."""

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
    print("TT BFP2_B source-literal self-test: pass")


def run(args: argparse.Namespace) -> dict[str, Any]:
    checkpoint = args.checkpoint.resolve()
    record, rendered, prompt_tokens, tokenizer = cpu._official_prompt(checkpoint, args.prompt_record)
    if args.prompt_limit:
        prompt_tokens = prompt_tokens[: args.prompt_limit]
    reference = None
    reference_tokens: list[int] = []
    if args.teacher_reference:
        reference = json.loads(args.teacher_reference.read_text())
        reference_tokens = [int(token) for token in reference["generation"]["completion_token_ids"]]
        if reference["prompt"]["token_ids"] != prompt_tokens:
            raise ValueError("teacher reference prompt tokens do not match this run")
        if args.tokens > len(reference_tokens):
            raise ValueError(f"reference has only {len(reference_tokens)} completion tokens")
    if len(prompt_tokens) + args.tokens > args.max_seq_len:
        raise ValueError("prompt plus completion exceeds --max-seq-len")

    cpu._install_cpu_kernel_modules()
    official = cpu._load_source_module("deepseek_v4_official_gate_up_bfp2", checkpoint / "inference/model.py")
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
    patched = install_gate_up_policy(model, official)
    expected_patched = args.layers * config["n_routed_experts"] * 2
    if len(patched) != expected_patched:
        raise AssertionError(f"patched {len(patched)} routed W1/W3 modules, expected {expected_patched}")
    gc.collect()
    model.eval()

    metadata: dict[str, Any] = {
        "schema_version": 1,
        "status": "running",
        "model_id": "deepseek-ai/DeepSeek-V4-Flash-0731",
        "model_revision": cpu._checkpoint_revision(checkpoint),
        "checkpoint": str(checkpoint),
        "precision_policy": {
            "routed_expert_gate_up": "TT BFP2_B source-literal CPU emulation",
            "routed_expert_down": "official MXFP4 source (TT target BFP4_B)",
            "shared_experts": "official source (TT target BFP4_B)",
            "dense_and_control": "official source / selected TT baseline",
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
            "record": args.prompt_record,
            "source_field": "doc.problem",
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
    started = time.perf_counter()
    output_ids, logits, _ = model(input_ids, 0)
    for step in range(args.tokens):
        if step:
            input_token = metadata["evaluation"]["target_token_ids"][-1]
            started = time.perf_counter()
            output_ids, logits, _ = model(
                torch.tensor([[input_token]], dtype=torch.long),
                len(prompt_tokens) + step - 1,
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
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--prompt-record", type=int, default=0)
    parser.add_argument("--layers", type=int, default=1)
    parser.add_argument("--prompt-limit", type=int, default=8)
    parser.add_argument("--tokens", type=int, default=1)
    parser.add_argument("--max-seq-len", type=int, default=256)
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    if not 1 <= args.layers <= 43:
        parser.error("--layers must be in [1, 43]")
    if args.tokens < 1:
        parser.error("--tokens must be positive")
    if args.prompt_limit < 0:
        parser.error("--prompt-limit must be nonnegative (0 means full prompt)")
    if args.teacher_reference is None and args.layers == 43:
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
