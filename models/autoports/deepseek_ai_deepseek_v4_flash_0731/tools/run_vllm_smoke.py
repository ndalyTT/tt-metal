"""Run one local vLLM request through the dynamic DeepSeek V4 TT bundle."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

from vllm import LLM, SamplingParams


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--artifact-json", type=Path, required=True)
    parser.add_argument("--prompt", default="Hello")
    parser.add_argument(
        "--prompt-artifact",
        type=Path,
        help="use prompt.rendered_text from a CPU-reference JSON artifact",
    )
    parser.add_argument("--max-tokens", type=int, default=2)
    return parser.parse_args()


def _metric_fields(metrics: Any) -> dict[str, Any] | None:
    if metrics is None:
        return None
    result = {}
    for name in (
        "arrival_time",
        "queued_ts",
        "scheduled_ts",
        "first_token_ts",
        "last_token_ts",
        "first_token_latency",
        "num_generation_tokens",
        "is_corrupted",
    ):
        value = getattr(metrics, name, None)
        if value is not None:
            result[name] = value
    return result


def main() -> None:
    args = parse_args()
    prompt = args.prompt
    if args.prompt_artifact is not None:
        prompt_record = json.loads(args.prompt_artifact.read_text())
        try:
            prompt = prompt_record["prompt"]["rendered_text"]
        except (KeyError, TypeError) as exc:
            raise ValueError(f"{args.prompt_artifact} does not contain prompt.rendered_text") from exc
    args.artifact_json.parent.mkdir(parents=True, exist_ok=True)
    artifact: dict[str, Any] = {
        "status": "failed",
        "checkpoint": str(args.checkpoint.resolve()),
        "prompt": prompt,
        "prompt_artifact": None if args.prompt_artifact is None else str(args.prompt_artifact.resolve()),
        "max_tokens": args.max_tokens,
        "deployment": {
            "max_model_len": 131_072,
            "max_num_seqs": 1,
            "block_size": 128,
            "sample_on_device_mode": "all",
            "trace_mode": "all",
            "mesh": [4, 1],
        },
    }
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
        sampling = SamplingParams(
            temperature=0.0,
            max_tokens=args.max_tokens,
            ignore_eos=True,
        )
        request_start = time.perf_counter()
        outputs = llm.generate([prompt], sampling, use_tqdm=False)
        artifact["request_wall_seconds"] = time.perf_counter() - request_start
        if len(outputs) != 1 or len(outputs[0].outputs) != 1:
            raise RuntimeError(f"expected one request/completion, got {len(outputs)} requests")
        completion = outputs[0].outputs[0]
        artifact["prompt_token_ids"] = list(outputs[0].prompt_token_ids)
        artifact["output_token_ids"] = list(completion.token_ids)
        artifact["output_text"] = completion.text
        artifact["finish_reason"] = completion.finish_reason
        artifact["metrics"] = _metric_fields(outputs[0].metrics)
        metrics = outputs[0].metrics
        if metrics is not None:
            token_count = int(metrics.num_generation_tokens)
            decode_seconds = float(metrics.last_token_ts - metrics.first_token_ts)
            tpot_ms = 1_000.0 * decode_seconds / (token_count - 1) if token_count > 1 else None
            artifact["derived_metrics"] = {
                "ttft_ms": 1_000.0 * float(metrics.first_token_latency),
                "tpot_ms": tpot_ms,
                "tokens_per_second_per_user": None if tpot_ms in (None, 0.0) else 1_000.0 / tpot_ms,
                "e2el_ms": 1_000.0 * artifact["request_wall_seconds"],
                "ttft_percent_of_e2el": (100.0 * float(metrics.first_token_latency) / artifact["request_wall_seconds"]),
            }
        artifact["status"] = "passed"
    except BaseException as exc:
        artifact["error"] = f"{type(exc).__name__}: {exc}"
        raise
    finally:
        args.artifact_json.write_text(json.dumps(artifact, indent=2) + "\n")
        if llm is not None:
            shutdown = getattr(llm, "shutdown", None)
            if callable(shutdown):
                shutdown()


if __name__ == "__main__":
    main()
