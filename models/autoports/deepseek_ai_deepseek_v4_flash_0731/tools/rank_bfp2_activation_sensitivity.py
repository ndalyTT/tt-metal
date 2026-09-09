#!/usr/bin/env python3
"""Rank routed gate/up layers by BFP2 error on real model activations.

The official source path is returned downstream so every layer observes the
same reference hidden state.  Each routed expert is also evaluated with the
exact TT BFP2_B gate/up round trip, and the resulting aggregate MoE output
error is recorded before the shared expert contribution.  This is a CPU-only
precision-policy pre-screen; it does not write a converted checkpoint.
"""

from __future__ import annotations

import argparse
import json
import time
import types
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F

from models.autoports.deepseek_ai_deepseek_v4_flash_0731.tests import (
    run_hf_reference_cpu as cpu,
)
from models.autoports.deepseek_ai_deepseek_v4_flash_0731.tools.run_quantized_reference_cpu import (
    DEFAULT_CHECKPOINT,
    DEFAULT_REFERENCE,
    _bfp2_gate_up_forward,
)


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2) + "\n")
    temporary.replace(path)


def _expert_pair(
    expert: torch.nn.Module,
    value: torch.Tensor,
    weights: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    dtype = value.dtype
    reference_gate = expert.w1(value).float()
    reference_up = expert.w3(value).float()
    candidate_gate = _bfp2_gate_up_forward(expert.w1, value).float()
    candidate_up = _bfp2_gate_up_forward(expert.w3, value).float()
    if expert.swiglu_limit > 0:
        reference_up.clamp_(min=-expert.swiglu_limit, max=expert.swiglu_limit)
        reference_gate.clamp_(max=expert.swiglu_limit)
        candidate_up.clamp_(min=-expert.swiglu_limit, max=expert.swiglu_limit)
        candidate_gate.clamp_(max=expert.swiglu_limit)
    reference_mid = F.silu(reference_gate) * reference_up
    candidate_mid = F.silu(candidate_gate) * candidate_up
    reference_mid.mul_(weights)
    candidate_mid.mul_(weights)
    reference = expert.w2(reference_mid.to(dtype))
    candidate = expert.w2(candidate_mid.to(dtype))
    return reference, candidate


def _record_call(
    stats: dict[str, Any],
    value: torch.Tensor,
    reference: torch.Tensor,
    candidate: torch.Tensor,
) -> None:
    value = value.float()
    reference = reference.float()
    candidate = candidate.float()
    error = candidate - reference
    error_sse = float(error.square().sum())
    input_sse = float(value.square().sum())
    reference_sse = float(reference.square().sum())
    candidate_sse = float(candidate.square().sum())
    cross = float((reference * candidate).sum())
    reference_sum = float(reference.sum())
    candidate_sum = float(candidate.sum())
    elements = reference.numel()
    call = {
        "tokens": value.shape[0],
        "elements": elements,
        "error_sse": error_sse,
        "input_sse": input_sse,
        "reference_sse": reference_sse,
        "candidate_sse": candidate_sse,
        "cross": cross,
        "reference_sum": reference_sum,
        "candidate_sum": candidate_sum,
        "max_abs_error": float(error.abs().max()),
        "relative_input_mse": error_sse / input_sse if input_sse else 0.0,
        "output_nmse": error_sse / reference_sse if reference_sse else 0.0,
    }
    stats["calls"].append(call)


def _dual_moe_forward(
    module: torch.nn.Module,
    value: torch.Tensor,
    input_ids: torch.Tensor,
) -> torch.Tensor:
    shape = value.size()
    value = value.view(-1, module.dim)
    weights, indices = module.gate(value, input_ids.flatten())
    reference = torch.zeros_like(value, dtype=torch.float32)
    candidate = torch.zeros_like(value, dtype=torch.float32)
    counts = torch.bincount(indices.flatten(), minlength=module.n_routed_experts).tolist()
    for expert_id in range(module.experts_start_idx, module.experts_end_idx):
        if counts[expert_id] == 0:
            continue
        expert = module.experts[expert_id]
        token, top = torch.where(indices == expert_id)
        reference_output, candidate_output = _expert_pair(
            expert,
            value[token],
            weights[token, top, None],
        )
        reference[token] += reference_output
        candidate[token] += candidate_output
    if module.experts_start_idx != 0 or module.experts_end_idx != module.n_routed_experts:
        raise RuntimeError("activation sensitivity requires the single-rank CPU reference")
    _record_call(module._dsv4_activation_stats, value, reference, candidate)
    reference += module.shared_experts(value)
    return reference.type_as(value).view(shape)


def _summarize(layer: int, stats: dict[str, Any]) -> dict[str, Any]:
    calls = stats["calls"]
    elements = sum(call["elements"] for call in calls)
    reference_sum = sum(call["reference_sum"] for call in calls)
    candidate_sum = sum(call["candidate_sum"] for call in calls)
    reference_sse = sum(call["reference_sse"] for call in calls)
    candidate_sse = sum(call["candidate_sse"] for call in calls)
    cross = sum(call["cross"] for call in calls)
    covariance = cross - reference_sum * candidate_sum / elements
    reference_variance = reference_sse - reference_sum**2 / elements
    candidate_variance = candidate_sse - candidate_sum**2 / elements
    denominator = max(reference_variance * candidate_variance, 0.0) ** 0.5
    error_sse = sum(call["error_sse"] for call in calls)
    input_sse = sum(call["input_sse"] for call in calls)
    return {
        "layer": layer,
        "calls": len(calls),
        "tokens": sum(call["tokens"] for call in calls),
        "elements": elements,
        "aggregate_relative_input_mse": error_sse / input_sse,
        "aggregate_output_nmse": error_sse / reference_sse,
        "mean_call_relative_input_mse": sum(call["relative_input_mse"] for call in calls) / len(calls),
        "mean_call_output_nmse": sum(call["output_nmse"] for call in calls) / len(calls),
        "pcc": covariance / denominator if denominator else 0.0,
        "max_abs_error": max(call["max_abs_error"] for call in calls),
        "call_metrics": calls,
    }


def run(args: argparse.Namespace) -> dict[str, Any]:
    checkpoint = args.checkpoint.resolve()
    record, rendered, prompt_tokens, _ = cpu._official_prompt(checkpoint, args.prompt_record)
    if args.prompt_limit:
        prompt_tokens = prompt_tokens[: args.prompt_limit]
    reference_payload = json.loads(args.teacher_reference.read_text())
    reference_tokens = [int(token) for token in reference_payload["generation"]["completion_token_ids"]]
    if args.decode_tokens > len(reference_tokens):
        raise ValueError("teacher reference does not contain enough decode tokens")

    cpu._install_cpu_kernel_modules()
    official = cpu._load_source_module(
        "deepseek_v4_official_activation_sensitivity",
        checkpoint / "inference/model.py",
    )
    config = json.loads((checkpoint / "inference/config.json").read_text())
    config.update(
        n_layers=43,
        n_mtp_layers=0,
        dspark_block_size=0,
        dspark_target_layer_ids=(),
        max_batch_size=1,
        max_seq_len=args.max_seq_len,
        temperature=0.0,
    )
    torch.set_default_dtype(torch.bfloat16)
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    torch.manual_seed(33377335)
    model = official.Transformer(official.ModelArgs(**config))
    model.requires_grad_(False)
    load_report = cpu.load_official_checkpoint(model, checkpoint)

    for layer, block in enumerate(model.layers):
        block.ffn._dsv4_activation_stats = {"calls": []}
        block.ffn.forward = types.MethodType(_dual_moe_forward, block.ffn)
        for expert in block.ffn.experts:
            expert.w1._dsv4_scale_fmt = official.scale_fmt
            expert.w1._dsv4_scale_dtype = official.scale_dtype
            expert.w3._dsv4_scale_fmt = official.scale_fmt
            expert.w3._dsv4_scale_dtype = official.scale_dtype

    started = time.perf_counter()
    input_ids = torch.tensor(prompt_tokens, dtype=torch.long).unsqueeze(0)
    output_ids, logits, _ = model(input_ids, 0)
    candidate_ids = [int(output_ids.item())]
    for step in range(args.decode_tokens):
        output_ids, logits, _ = model(
            torch.tensor([[reference_tokens[step]]], dtype=torch.long),
            len(prompt_tokens) + step,
        )
        candidate_ids.append(int(output_ids.item()))
    elapsed = time.perf_counter() - started

    per_layer = [_summarize(layer, block.ffn._dsv4_activation_stats) for layer, block in enumerate(model.layers)]
    ranking = sorted(
        per_layer,
        key=lambda item: item["mean_call_relative_input_mse"],
        reverse=True,
    )
    payload = {
        "schema_version": 1,
        "status": "complete",
        "checkpoint": str(checkpoint),
        "model_revision": cpu._checkpoint_revision(checkpoint),
        "method": (
            "official-path real activations; exact TT BFP2 gate/up counterfactual; "
            "aggregate routed MoE output error; official output returned downstream"
        ),
        "selection_metric": "mean_call_relative_input_mse",
        "selected_top_layers": [item["layer"] for item in ranking[: args.select_layers]],
        "ranking": ranking,
        "per_layer": sorted(per_layer, key=lambda item: item["layer"]),
        "prompt": {
            "record": args.prompt_record,
            "expected_answer": str(record.get("doc", {}).get("answer")),
            "rendered_text": rendered,
            "token_ids": prompt_tokens,
            "tokens": len(prompt_tokens),
        },
        "decode_tokens": args.decode_tokens,
        "source_candidate_token_ids": candidate_ids,
        "runtime": {
            "elapsed_seconds": elapsed,
            "threads": args.threads,
            "load": {
                "expected_parameters": load_report.expected_parameters,
                "loaded_parameters": load_report.loaded_parameters,
                "loaded_bytes": load_report.loaded_bytes,
                "elapsed_seconds": load_report.elapsed_seconds,
            },
        },
    }
    _write_json(args.output, payload)
    for item in ranking:
        print(
            f"layer={item['layer']:02d} "
            f"mean_call_rel_input_mse={item['mean_call_relative_input_mse']:.8f} "
            f"output_nmse={item['aggregate_output_nmse']:.8f} "
            f"pcc={item['pcc']:.8f}",
            flush=True,
        )
    print(
        "selected_top_layers=" + ",".join(str(layer) for layer in payload["selected_top_layers"]),
        flush=True,
    )
    return payload


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--teacher-reference", type=Path, default=DEFAULT_REFERENCE)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--prompt-record", type=int, default=0)
    parser.add_argument("--prompt-limit", type=int, default=0)
    parser.add_argument("--decode-tokens", type=int, default=3)
    parser.add_argument("--max-seq-len", type=int, default=256)
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--select-layers", type=int, default=8)
    args = parser.parse_args()
    if args.prompt_limit < 0:
        parser.error("--prompt-limit must be nonnegative")
    if args.decode_tokens < 0:
        parser.error("--decode-tokens must be nonnegative")
    if not 1 <= args.select_layers <= 43:
        parser.error("--select-layers must be within [1, 43]")
    return args


if __name__ == "__main__":
    run(parse_args())
