"""Run the qualified batch-one DeepSeek V4 Flash vLLM latency sweep.

The process loads the all-resident model once, performs an unreported compile
warmup for each exact input length, then records one 512-token request.  Every
result is checkpointed to JSON immediately so a long sweep remains auditable
if a later point fails or is interrupted.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path
from typing import Any

from vllm import LLM, SamplingParams
from vllm.inputs import TokensPrompt

DEFAULT_ISLS = (128, 1_024, 4_096, 8_192, 16_384, 32_768, 65_536, 130_560)
PROMPT_SEED = (
    "Tenstorrent inference benchmark fixture. Measure attention, routing, "
    "cache writes, and autoregressive decode using a deterministic sequence "
    "of ordinary language tokens. This text is repeated only to create exact "
    "input-token lengths; prefix caching is disabled. "
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--artifact-json", type=Path, required=True)
    parser.add_argument("--isls", default=",".join(str(value) for value in DEFAULT_ISLS))
    parser.add_argument("--osl", type=int, default=512)
    parser.add_argument("--warmup-output-tokens", type=int, default=2)
    return parser.parse_args()


def _write_artifact(path: Path, artifact: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(artifact, indent=2) + "\n")
    temporary.replace(path)


def _exact_prompt_tokens(tokenizer: Any, isl: int) -> list[int]:
    seed = list(tokenizer.encode(PROMPT_SEED, add_special_tokens=False))
    if not seed:
        raise RuntimeError("tokenizer produced an empty benchmark seed")
    repeats = (isl + len(seed) - 1) // len(seed)
    tokens = (seed * repeats)[:isl]
    if len(tokens) != isl:
        raise AssertionError(f"expected {isl} prompt tokens, got {len(tokens)}")
    return tokens


def _raw_metrics(metrics: Any) -> dict[str, Any] | None:
    if metrics is None:
        return None
    return {
        name: getattr(metrics, name)
        for name in (
            "arrival_time",
            "queued_ts",
            "scheduled_ts",
            "first_token_ts",
            "last_token_ts",
            "first_token_latency",
            "num_generation_tokens",
            "is_corrupted",
        )
    }


def _run_request(
    llm: LLM,
    prompt_token_ids: list[int],
    output_tokens: int,
) -> tuple[Any, float]:
    sampling = SamplingParams(temperature=0.0, max_tokens=output_tokens, ignore_eos=True)
    prompt: TokensPrompt = {"prompt_token_ids": prompt_token_ids}
    started = time.perf_counter()
    outputs = llm.generate([prompt], sampling, use_tqdm=False)
    wall_seconds = time.perf_counter() - started
    if len(outputs) != 1 or len(outputs[0].outputs) != 1:
        raise RuntimeError(f"expected one request/completion, got {len(outputs)} requests")
    return outputs[0], wall_seconds


def _measurement(request: Any, wall_seconds: float, isl: int, osl: int) -> dict[str, Any]:
    completion = request.outputs[0]
    actual_isl = len(request.prompt_token_ids or ())
    actual_osl = len(completion.token_ids)
    if actual_isl != isl:
        raise RuntimeError(f"requested ISL {isl}, vLLM returned {actual_isl}")
    if actual_osl != osl:
        raise RuntimeError(f"requested OSL {osl}, vLLM returned {actual_osl}")
    metrics = request.metrics
    if metrics is None:
        raise RuntimeError("vLLM did not return per-request metrics")
    metric_tokens = int(metrics.num_generation_tokens)
    if metric_tokens != osl:
        raise RuntimeError(f"vLLM metrics count {metric_tokens} output tokens, expected {osl}")
    decode_seconds = float(metrics.last_token_ts - metrics.first_token_ts)
    tpot_ms = 1_000.0 * decode_seconds / (osl - 1)
    ttft_ms = 1_000.0 * float(metrics.first_token_latency)
    e2el_ms = 1_000.0 * wall_seconds
    output_token_ids_sha256 = hashlib.sha256(
        ",".join(str(int(token)) for token in completion.token_ids).encode()
    ).hexdigest()
    return {
        "isl": isl,
        "osl": osl,
        "ttft_ms": ttft_ms,
        "tpot_ms": tpot_ms,
        "e2el_ms": e2el_ms,
        "tokens_per_second_per_user": 1_000.0 / tpot_ms,
        "ttft_percent_of_e2el": 100.0 * ttft_ms / e2el_ms,
        "output_token_ids_sha256": output_token_ids_sha256,
        "first_output_token_id": int(completion.token_ids[0]),
        "last_output_token_id": int(completion.token_ids[-1]),
        "finish_reason": completion.finish_reason,
        "raw_vllm_metrics": _raw_metrics(metrics),
    }


def main() -> None:
    args = parse_args()
    isls = tuple(int(value.strip()) for value in args.isls.split(",") if value.strip())
    if not isls or any(value <= 0 for value in isls):
        raise ValueError(f"invalid ISLs: {isls}")
    if args.osl <= 1:
        raise ValueError("OSL must exceed one to define TPOT")
    if max(isls) + args.osl > 131_072:
        raise ValueError("ISL + OSL exceeds the qualified 131072-token context")

    artifact: dict[str, Any] = {
        "schema_version": 1,
        "status": "starting",
        "checkpoint": str(args.checkpoint.resolve()),
        "isls": list(isls),
        "osl": args.osl,
        "warmup_output_tokens": args.warmup_output_tokens,
        "methodology": {
            "batch_size": 1,
            "concurrency": 1,
            "prefix_caching": False,
            "exact_token_prompts": True,
            "model_loads": 1,
            "warmup": "one excluded request at each ISL",
            "ttft": "vLLM RequestStateStats.first_token_latency",
            "tpot": "(last_token_ts-first_token_ts)/(OSL-1)",
            "e2el": "wall time around synchronous LLM.generate",
            "tokens_per_second_per_user": "1000/tpot_ms",
            "ttft_percent_of_e2el": "100*ttft_ms/e2el_ms",
        },
        "deployment": {
            "max_model_len": 131_072,
            "max_num_seqs": 1,
            "max_num_batched_tokens": 131_072,
            "block_size": 128,
            "sample_on_device_mode": "all",
            "trace_mode": "all",
            "mesh": [4, 1],
        },
        "results": [],
    }
    _write_artifact(args.artifact_json, artifact)

    llm = None
    try:
        startup = time.perf_counter()
        llm = LLM(
            model=str(args.checkpoint),
            tokenizer=str(args.checkpoint),
            tokenizer_mode="deepseek_v4",
            trust_remote_code=True,
            dtype="bfloat16",
            max_model_len=131_072,
            max_num_seqs=1,
            max_num_batched_tokens=131_072,
            block_size=128,
            enable_prefix_caching=False,
            disable_log_stats=False,
            additional_config={
                "tt": {
                    "sample_on_device_mode": "all",
                    "trace_mode": "all",
                    "enable_model_warmup": False,
                    "trace_region_size": 268_435_456,
                    "l1_small_size": 2_048,
                    "fabric_config": "FABRIC_1D_RING",
                    "fabric_reliability_mode": "RELAXED_INIT",
                }
            },
        )
        artifact["startup_seconds"] = time.perf_counter() - startup
        artifact["status"] = "running"
        _write_artifact(args.artifact_json, artifact)

        tokenizer = llm.get_tokenizer()
        for isl in isls:
            prompt_token_ids = _exact_prompt_tokens(tokenizer, isl)
            warmup, warmup_wall = _run_request(
                llm,
                prompt_token_ids,
                args.warmup_output_tokens,
            )
            if len(warmup.outputs[0].token_ids) != args.warmup_output_tokens:
                raise RuntimeError(f"ISL {isl} warmup did not produce the requested token count")
            request, wall_seconds = _run_request(llm, prompt_token_ids, args.osl)
            result = _measurement(request, wall_seconds, isl, args.osl)
            result["warmup_wall_seconds"] = warmup_wall
            artifact["results"].append(result)
            artifact["completed_isls"] = [item["isl"] for item in artifact["results"]]
            _write_artifact(args.artifact_json, artifact)
        artifact["status"] = "passed"
    except BaseException as exc:
        artifact["status"] = "failed"
        artifact["error"] = f"{type(exc).__name__}: {exc}"
        raise
    finally:
        _write_artifact(args.artifact_json, artifact)
        if llm is not None:
            shutdown = getattr(llm, "shutdown", None)
            if callable(shutdown):
                shutdown()


if __name__ == "__main__":
    main()
