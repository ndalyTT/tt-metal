"""Bounded real-weight stochastic sampler lifecycle probe on the TP4 mesh."""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

os.environ.setdefault("TT_METAL_DISABLE_FABRIC_TWO_ERISC", "1")

import ttnn
from models.autoports.deepseek_ai_deepseek_v4_flash_0731.tests.run_full_model_probe import (
    configure_fabric,
    official_aime_prompt,
)
from models.autoports.deepseek_ai_deepseek_v4_flash_0731.tt.generator import Generator
from models.autoports.deepseek_ai_deepseek_v4_flash_0731.tt.model import DeepSeekV4FlashModel
from models.common.sampling import SamplingParams


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--artifact-json", type=Path, required=True)
    parser.add_argument("--tokens", type=int, default=8)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    _, prompt_ids = official_aime_prompt(args.checkpoint)
    prompt_ids = prompt_ids[:5]
    artifact: dict[str, object] = {
        "status": "failed",
        "checkpoint": str(args.checkpoint),
        "layer_indices": [0],
        "max_context": 129,
        "prompt_token_count": int(prompt_ids.numel()),
        "tokens_per_request": args.tokens,
        "request_seeds": [1234, 1234, 5678],
        "sampling_params": {
            "temperature": 0.8,
            "top_k": 8,
            "top_p": 0.95,
            "presence_penalty": 0.1,
            "frequency_penalty": 0.1,
            "repetition_penalty": 1.05,
        },
        "runtime_fallback_audit": {"throw_exception_on_fallback": True},
    }
    args.artifact_json.parent.mkdir(parents=True, exist_ok=True)
    mesh = None
    generator = None
    original_fallback = ttnn.CONFIG.throw_exception_on_fallback
    try:
        ttnn.CONFIG.throw_exception_on_fallback = True
        configure_fabric()
        mesh = ttnn.open_mesh_device(
            mesh_shape=ttnn.MeshShape(4, 1),
            trace_region_size=268_435_456,
            l1_small_size=2048,
        )
        build_start = time.perf_counter()
        model = DeepSeekV4FlashModel.from_checkpoint(
            args.checkpoint,
            mesh,
            max_context=129,
            layer_indices=(0,),
            allow_reduced_probe=True,
        )
        artifact["build_seconds"] = time.perf_counter() - build_start
        generator = Generator(model, allow_reduced_probe=True)

        sequences = []
        request_seconds = []
        for request_index, seed in enumerate(artifact["request_seeds"]):
            if request_index:
                generator.reset()
            generator.set_sampling_params(
                SamplingParams(
                    temperature=artifact["sampling_params"]["temperature"],
                    top_k=artifact["sampling_params"]["top_k"],
                    top_p=artifact["sampling_params"]["top_p"],
                    presence_penalty=artifact["sampling_params"]["presence_penalty"],
                    frequency_penalty=artifact["sampling_params"]["frequency_penalty"],
                    repetition_penalty=artifact["sampling_params"]["repetition_penalty"],
                    seed=seed,
                )
            )
            started = time.perf_counter()
            sequences.append(
                generator.generate_token_ids(
                    prompt_ids,
                    max_new_tokens=args.tokens,
                    sampling_mode="device",
                    enable_trace=True,
                )
            )
            ttnn.synchronize_device(mesh)
            request_seconds.append(time.perf_counter() - started)

        artifact["sequences"] = sequences
        artifact["request_seconds"] = request_seconds
        artifact["same_seed_reproducible"] = sequences[0] == sequences[1]
        artifact["different_seed_diverges"] = sequences[0] != sequences[2]
        artifact["sampler_trace_bypassed_for_explicit_seed"] = generator.audit.sampler_trace_replays == 0
        artifact["runtime_audit"] = dict(generator.audit.__dict__)
        artifact["final_seed_counter_slot0"] = generator.sampling.seed_manager.seed_counters[0]

        assert artifact["same_seed_reproducible"]
        assert artifact["different_seed_diverges"]
        assert artifact["sampler_trace_bypassed_for_explicit_seed"]
        assert generator.audit.model_trace_replays == 3 * (args.tokens - 1)
        assert generator.audit.sampler_eager_steps == 3 * args.tokens
        assert generator.audit.sampler_state_initializations == 3
        assert generator.audit.sampler_rng_advance_calls == 3 * (args.tokens - 1)
        assert generator.audit.host_logit_reads == 0
        assert generator.audit.host_token_feedback_writes == 0
        assert generator.audit.cache_resets == 2
        assert artifact["final_seed_counter_slot0"] == args.tokens
        artifact["status"] = "passed"
    except BaseException as exc:
        artifact["error"] = f"{type(exc).__name__}: {exc}"
        raise
    finally:
        args.artifact_json.write_text(json.dumps(artifact, indent=2) + "\n")
        ttnn.CONFIG.throw_exception_on_fallback = original_fallback
        try:
            if generator is not None:
                generator.release_decode_trace()
        finally:
            try:
                if mesh is not None:
                    ttnn.close_mesh_device(mesh)
            finally:
                ttnn.set_fabric_config(ttnn.FabricConfig.DISABLED)


if __name__ == "__main__":
    main()
