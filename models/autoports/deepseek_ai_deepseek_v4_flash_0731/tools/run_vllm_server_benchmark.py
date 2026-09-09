"""Benchmark a resident DeepSeek V4 Flash vLLM OpenAI server.

This is the server-mode counterpart to ``run_vllm_benchmark.py``.  It sends
exact token-ID prompts to a previously loaded server, measures token arrival
times from the streaming completions API, and checkpoints every completed ISL
atomically so the multi-hour long-context sweep can be resumed safely.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any


DEFAULT_ISLS = (128, 1_024, 4_096, 8_192, 16_384, 32_768, 65_536, 130_560)
PROMPT_SEED = (
    "Tenstorrent inference benchmark fixture. Measure attention, routing, "
    "cache writes, and autoregressive decode using a deterministic sequence "
    "of ordinary language tokens. This text is repeated only to create exact "
    "input-token lengths; prefix caching is disabled. "
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--api-base", default="http://127.0.0.1:8010/v1")
    parser.add_argument("--model", default="deepseek-ai/DeepSeek-V4-Flash-0731")
    parser.add_argument("--artifact-json", type=Path, required=True)
    parser.add_argument("--isls", default=",".join(str(value) for value in DEFAULT_ISLS))
    parser.add_argument("--osl", type=int, default=512)
    parser.add_argument("--warmup-output-tokens", type=int, default=2)
    parser.add_argument(
        "--socket-timeout-seconds",
        type=float,
        default=14_400.0,
        help="Per-request socket timeout; long prefill produces no stream data.",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Continue an existing artifact and skip its completed ISLs.",
    )
    return parser.parse_args()


def _write_artifact(path: Path, artifact: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(artifact, indent=2) + "\n")
    temporary.replace(path)


def _post_json(url: str, payload: dict[str, Any], timeout: float) -> dict[str, Any]:
    body = json.dumps(payload, separators=(",", ":")).encode()
    request = urllib.request.Request(
        url,
        data=body,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return json.loads(response.read())
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode(errors="replace")
        raise RuntimeError(f"POST {url} returned HTTP {exc.code}: {detail}") from exc


def _get_json(url: str, timeout: float) -> dict[str, Any]:
    try:
        with urllib.request.urlopen(url, timeout=timeout) as response:
            return json.loads(response.read())
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode(errors="replace")
        raise RuntimeError(f"GET {url} returned HTTP {exc.code}: {detail}") from exc


def _server_root(api_base: str) -> str:
    normalized = api_base.rstrip("/")
    if not normalized.endswith("/v1"):
        raise ValueError(f"--api-base must end in /v1, got {api_base!r}")
    return normalized[:-3]


def _seed_token_ids(api_base: str, model: str, timeout: float) -> list[int]:
    response = _post_json(
        _server_root(api_base) + "/tokenize",
        {
            "model": model,
            "prompt": PROMPT_SEED,
            "add_special_tokens": False,
        },
        timeout,
    )
    tokens = [int(token) for token in response.get("tokens", ())]
    if not tokens:
        raise RuntimeError(f"tokenizer produced no tokens: {response}")
    return tokens


def _exact_prompt_tokens(seed: list[int], isl: int) -> list[int]:
    repeats = (isl + len(seed) - 1) // len(seed)
    tokens = (seed * repeats)[:isl]
    if len(tokens) != isl:
        raise AssertionError(f"expected {isl} prompt tokens, got {len(tokens)}")
    return tokens


def _completion_payload(
    model: str,
    prompt_token_ids: list[int],
    output_tokens: int,
) -> dict[str, Any]:
    return {
        "model": model,
        "prompt": prompt_token_ids,
        "max_tokens": output_tokens,
        # vllm-tt-plugin classifies min_tokens as host-sampling-only, so exact
        # OSL is enforced with max_tokens plus ignore_eos instead. top_k=1 is
        # deterministic and remains on the qualified device-sampling path.
        "temperature": 0.0,
        "top_p": 1.0,
        "top_k": 1,
        "seed": 0,
        "ignore_eos": True,
        "stream": True,
        "stream_options": {"include_usage": True},
        "return_token_ids": True,
    }


def _stream_request(
    api_base: str,
    model: str,
    prompt_token_ids: list[int],
    output_tokens: int,
    timeout: float,
) -> dict[str, Any]:
    payload = _completion_payload(model, prompt_token_ids, output_tokens)
    body = json.dumps(payload, separators=(",", ":")).encode()
    request = urllib.request.Request(
        api_base.rstrip("/") + "/completions",
        data=body,
        headers={"Content-Type": "application/json"},
        method="POST",
    )

    output_token_ids: list[int] = []
    token_timestamps: list[float] = []
    usage: dict[str, Any] | None = None
    finish_reason: str | None = None
    stream_events = 0
    max_tokens_per_event = 0
    started = time.perf_counter()
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            for raw_line in response:
                line = raw_line.decode(errors="replace").strip()
                if not line or not line.startswith("data:"):
                    continue
                data = line[5:].strip()
                if data == "[DONE]":
                    break
                event = json.loads(data)
                if event.get("error") is not None:
                    raise RuntimeError(f"vLLM streaming error: {event['error']}")
                stream_events += 1
                if event.get("usage") is not None:
                    usage = event["usage"]
                for choice in event.get("choices", ()):
                    if choice.get("finish_reason") is not None:
                        finish_reason = str(choice["finish_reason"])
                    token_ids = [int(token) for token in choice.get("token_ids") or ()]
                    if token_ids:
                        arrived = time.perf_counter()
                        output_token_ids.extend(token_ids)
                        token_timestamps.extend([arrived] * len(token_ids))
                        max_tokens_per_event = max(max_tokens_per_event, len(token_ids))
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode(errors="replace")
        raise RuntimeError(
            f"completion request returned HTTP {exc.code}: {detail}"
        ) from exc
    completed = time.perf_counter()

    if len(output_token_ids) != output_tokens:
        raise RuntimeError(
            f"server returned {len(output_token_ids)} output tokens, expected {output_tokens}"
        )
    if usage is None:
        raise RuntimeError("stream ended without the requested usage chunk")
    if int(usage.get("prompt_tokens", -1)) != len(prompt_token_ids):
        raise RuntimeError(
            f"server counted {usage.get('prompt_tokens')} prompt tokens, "
            f"expected {len(prompt_token_ids)}"
        )
    if int(usage.get("completion_tokens", -1)) != output_tokens:
        raise RuntimeError(
            f"server counted {usage.get('completion_tokens')} output tokens, "
            f"expected {output_tokens}"
        )

    return {
        "wall_seconds": completed - started,
        "first_token_seconds": token_timestamps[0] - started,
        "last_token_seconds": token_timestamps[-1] - started,
        "output_token_ids": output_token_ids,
        "finish_reason": finish_reason,
        "usage": usage,
        "stream_events": stream_events,
        "max_tokens_per_event": max_tokens_per_event,
    }


def _measurement(request: dict[str, Any], isl: int, osl: int) -> dict[str, Any]:
    decode_seconds = request["last_token_seconds"] - request["first_token_seconds"]
    tpot_ms = 1_000.0 * decode_seconds / (osl - 1)
    ttft_ms = 1_000.0 * request["first_token_seconds"]
    e2el_ms = 1_000.0 * request["wall_seconds"]
    token_ids = request["output_token_ids"]
    return {
        "isl": isl,
        "osl": osl,
        "ttft_ms": ttft_ms,
        "tpot_ms": tpot_ms,
        "e2el_ms": e2el_ms,
        "tokens_per_second_per_user": 1_000.0 / tpot_ms,
        "ttft_percent_of_e2el": 100.0 * ttft_ms / e2el_ms,
        "output_token_ids_sha256": hashlib.sha256(
            ",".join(str(token) for token in token_ids).encode()
        ).hexdigest(),
        "first_output_token_id": token_ids[0],
        "last_output_token_id": token_ids[-1],
        "finish_reason": request["finish_reason"],
        "server_usage": request["usage"],
        "stream_events": request["stream_events"],
        "max_tokens_per_event": request["max_tokens_per_event"],
    }


def _new_artifact(args: argparse.Namespace, isls: tuple[int, ...]) -> dict[str, Any]:
    models = _get_json(args.api_base.rstrip("/") + "/models", args.socket_timeout_seconds)
    return {
        "schema_version": 1,
        "status": "starting",
        "server_api_base": args.api_base,
        "server_models": models,
        "model": args.model,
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
            "ttft": "client wall time to first streamed output token",
            "tpot": "client time from first to last streamed token/(OSL-1)",
            "e2el": "client wall time around the streaming completion request",
            "tokens_per_second_per_user": "1000/tpot_ms",
            "ttft_percent_of_e2el": "100*ttft_ms/e2el_ms",
            "sampling": "deterministic temperature=0, top_p=1, top_k=1, seed=0",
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


def main() -> None:
    args = parse_args()
    isls = tuple(int(value.strip()) for value in args.isls.split(",") if value.strip())
    if not isls or any(value <= 0 for value in isls):
        raise ValueError(f"invalid ISLs: {isls}")
    if args.osl <= 1:
        raise ValueError("OSL must exceed one to define TPOT")
    if max(isls) + args.osl > 131_072:
        raise ValueError("ISL + OSL exceeds the qualified 131072-token context")
    if args.warmup_output_tokens <= 0:
        raise ValueError("warmup output token count must be positive")

    if args.resume:
        artifact = json.loads(args.artifact_json.read_text())
        if artifact.get("isls") != list(isls) or artifact.get("osl") != args.osl:
            raise ValueError("resume artifact ISL/OSL configuration does not match")
    else:
        if args.artifact_json.exists():
            raise FileExistsError(
                f"artifact already exists; pass --resume to continue: {args.artifact_json}"
            )
        artifact = _new_artifact(args, isls)
        _write_artifact(args.artifact_json, artifact)

    completed_isls = {int(result["isl"]) for result in artifact.get("results", ())}
    seed = _seed_token_ids(args.api_base, args.model, args.socket_timeout_seconds)
    artifact["prompt_seed_token_ids"] = seed
    artifact["status"] = "running"
    artifact.pop("error", None)
    _write_artifact(args.artifact_json, artifact)

    try:
        for isl in isls:
            if isl in completed_isls:
                continue
            prompt_token_ids = _exact_prompt_tokens(seed, isl)
            warmup = _stream_request(
                args.api_base,
                args.model,
                prompt_token_ids,
                args.warmup_output_tokens,
                args.socket_timeout_seconds,
            )
            request = _stream_request(
                args.api_base,
                args.model,
                prompt_token_ids,
                args.osl,
                args.socket_timeout_seconds,
            )
            result = _measurement(request, isl, args.osl)
            result["warmup_wall_seconds"] = warmup["wall_seconds"]
            result["warmup_first_token_seconds"] = warmup["first_token_seconds"]
            artifact["results"].append(result)
            artifact["completed_isls"] = [item["isl"] for item in artifact["results"]]
            _write_artifact(args.artifact_json, artifact)
            print(json.dumps(result, sort_keys=True), flush=True)
        artifact["status"] = "passed"
    except BaseException as exc:
        artifact["status"] = "failed"
        artifact["error"] = f"{type(exc).__name__}: {exc}"
        raise
    finally:
        _write_artifact(args.artifact_json, artifact)


if __name__ == "__main__":
    main()
