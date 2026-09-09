from __future__ import annotations

import importlib.util
import inspect
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

BUNDLE = Path(__file__).parents[1] / "vllm_models" / "deepseek_v4_flash_0731"
BENCHMARK = Path(__file__).parents[1] / "tools" / "run_vllm_benchmark.py"
SERVER_BENCHMARK = Path(__file__).parents[1] / "tools" / "run_vllm_server_benchmark.py"


def _adapter_module():
    spec = importlib.util.spec_from_file_location(
        "deepseek_v4_flash_vllm_adapter",
        BUNDLE / "deepseek_v4_flash_adapter.py",
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _benchmark_module():
    spec = importlib.util.spec_from_file_location(
        "deepseek_v4_flash_vllm_benchmark",
        BENCHMARK,
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _server_benchmark_module():
    spec = importlib.util.spec_from_file_location(
        "deepseek_v4_flash_vllm_server_benchmark",
        SERVER_BENCHMARK,
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_vllm_bundle_metadata_matches_official_hf_architecture():
    metadata = json.loads((BUNDLE / "vllm_metadata.json").read_text())
    assert metadata == {
        "arch": "DeepseekV4ForCausalLM",
        "main_class": "deepseek_v4_flash_adapter:DeepseekV4ForCausalLM",
    }


def test_vllm_adapter_advertises_only_qualified_capabilities():
    adapter = _adapter_module()
    assert adapter.DeepseekV4ForCausalLM.model_capabilities == {
        "supports_prefix_caching": False,
        "supports_async_decode": False,
        "supports_sample_on_device": True,
    }


def test_vllm_adapter_selects_activation_screened_precision_policy():
    adapter = _adapter_module()
    source = inspect.getsource(adapter.DeepseekV4ForCausalLM.initialize_vllm_model)
    assert "deployment_mode=QUIETBOX2_SELECTIVE_BFP4_POLICY" in source


@pytest.mark.parametrize(
    "kwargs,match",
    [
        ({"max_model_len": 131_071}, "max_model_len=131072"),
        ({"max_num_seqs": 2}, "max_num_seqs=1"),
        ({"tt_data_parallel": 2}, "vLLM DP must be 1"),
    ],
)
def test_vllm_adapter_rejects_unqualified_scheduler_modes(kwargs, match, expect_error):
    adapter = _adapter_module()
    with expect_error(ValueError, match):
        adapter.DeepseekV4ForCausalLM.get_max_tokens_all_users(**kwargs)
    assert (
        adapter.DeepseekV4ForCausalLM.get_max_tokens_all_users(
            max_model_len=131_072,
            max_num_seqs=1,
            tt_data_parallel=1,
        )
        == 131_072
    )


def test_vllm_adapter_checkpoint_resolution_is_local_and_explicit(tmp_path, monkeypatch):
    adapter = _adapter_module()
    checkpoint = tmp_path / "checkpoint"
    checkpoint.mkdir()
    (checkpoint / "config.json").write_text("{}\n")
    monkeypatch.setenv(adapter.CHECKPOINT_ENV, str(checkpoint))
    assert adapter._checkpoint_path(SimpleNamespace(_name_or_path="/ignored")) == checkpoint.resolve()
    monkeypatch.delenv(adapter.CHECKPOINT_ENV)
    assert adapter._checkpoint_path(SimpleNamespace(_name_or_path=str(checkpoint))) == checkpoint.resolve()


def test_vllm_adapter_single_slot_helpers_fail_closed(expect_error):
    adapter = _adapter_module()
    assert adapter._single_value(torch.tensor([7]), name="position") == 7
    with expect_error(ValueError, "one active request"):
        adapter._single_value(torch.tensor([1, 2]), name="position")
    adapter.DeepseekV4ForCausalLM._validate_slot(torch.tensor([0]), name="slot")
    with expect_error(ValueError, "slot 0"):
        adapter.DeepseekV4ForCausalLM._validate_slot(torch.tensor([1]), name="slot")


def test_vllm_adapter_prefill_start_is_one_batch_position(expect_error):
    adapter = _adapter_module()
    assert adapter._prefill_start_position(None) == 0
    assert adapter._prefill_start_position(torch.tensor([7])) == 7
    with expect_error(ValueError, "one active request"):
        adapter._prefill_start_position(torch.tensor([0, 1]))


def test_vllm_adapter_requires_device_sampling_compatible_request(expect_error):
    adapter = _adapter_module()
    with expect_error(ValueError, "device-sampling-compatible"):
        adapter.DeepseekV4ForCausalLM._require_device_sampling(None)
    assert adapter.DeepseekV4ForCausalLM._require_device_sampling(object()) is None


def test_vllm_adapter_releases_request_trace_without_zeroing_full_cache():
    adapter = _adapter_module()
    calls = []
    bridge = object.__new__(adapter.DeepseekV4ForCausalLM)
    bridge.generator = SimpleNamespace(release_decode_trace=lambda: calls.append("release_trace"))
    bridge._token_buffer = object()
    bridge._active_position = 17
    bridge._has_request = True

    bridge._reset_for_new_request()

    assert calls == ["release_trace"]
    assert bridge._token_buffer is None
    assert bridge._active_position is None
    assert bridge._has_request is False


def test_vllm_adapter_bounds_distinct_prompt_programs_without_per_request_clear():
    adapter = _adapter_module()
    calls = []
    bridge = object.__new__(adapter.DeepseekV4ForCausalLM)
    bridge.model = SimpleNamespace(mesh_device=SimpleNamespace(clear_program_cache=lambda: calls.append("clear")))
    bridge._program_cache_prompt_lengths = set()

    bridge._reserve_program_cache_for_prompt(232)
    bridge._reserve_program_cache_for_prompt(511)
    bridge._reserve_program_cache_for_prompt(1024)

    assert calls == []
    assert len(bridge._program_cache_prompt_lengths) == adapter.PROGRAM_CACHE_PROMPT_SHAPES
    assert bridge._program_cache_prompt_lengths == {128}

    bridge._reserve_program_cache_for_prompt(64)

    assert calls == ["clear"]
    assert bridge._program_cache_prompt_lengths == {64}

    bridge._reserve_program_cache_for_prompt(64)

    assert calls == ["clear"]


def test_vllm_adapter_routes_only_sequential_one_token_prefill_continuation_to_decode(expect_error):
    adapter = _adapter_module()
    bridge = object.__new__(adapter.DeepseekV4ForCausalLM)
    bridge._has_request = True
    bridge._active_position = 4
    bridge._token_buffer = object()
    calls = []

    def decode_forward(**kwargs):
        calls.append(kwargs)
        return torch.tensor([99])

    bridge.decode_forward = decode_forward
    sampling_params = object()
    result = bridge.prefill_forward(
        tokens=torch.tensor([[10, 11, 12, 13, 14]], dtype=torch.int32),
        prompt_lens=[5],
        sampling_params=sampling_params,
        start_pos=torch.tensor([4], dtype=torch.int32),
        empty_slots=torch.tensor([0], dtype=torch.int32),
    )
    assert result.tolist() == [99]
    assert len(calls) == 1
    assert calls[0]["tokens"].tolist() == [14]
    assert calls[0]["start_pos"].tolist() == [4]
    assert calls[0]["sampling_params"] is sampling_params

    with expect_error(ValueError, "only the plugin's one-token"):
        bridge.prefill_forward(
            tokens=torch.tensor([[10, 11, 12, 13, 14, 15]], dtype=torch.int32),
            prompt_lens=[6],
            sampling_params=sampling_params,
            start_pos=torch.tensor([4], dtype=torch.int32),
            empty_slots=torch.tensor([0], dtype=torch.int32),
        )


def test_vllm_adapter_records_model_owned_cache_contract_without_allocating(expect_error):
    adapter = _adapter_module()
    bridge = object.__new__(adapter.DeepseekV4ForCausalLM)
    bridge._kv_cache_contract = None
    result = bridge.allocate_kv_cache((1025, 1, 128, 512), torch.bfloat16, 43)
    assert result == {
        "scheduler_shape": (1025, 1, 128, 512),
        "scheduler_dtype": torch.bfloat16,
        "model_owned": True,
        "max_context": 131_072,
    }
    with expect_error(ValueError, "expected 43"):
        bridge.allocate_kv_cache((1, 1, 128, 512), torch.bfloat16, 42)


def test_vllm_adapter_publishes_uniform_model_owned_scheduler_cache_spec():
    adapter = _adapter_module()
    model_config = SimpleNamespace(
        dtype=torch.bfloat16,
        get_num_kv_heads=lambda _parallel_config: 16,
        get_head_size=lambda: 128,
    )
    vllm_config = SimpleNamespace(
        model_config=model_config,
        cache_config=SimpleNamespace(block_size=128),
        parallel_config=SimpleNamespace(),
    )
    result = adapter.DeepseekV4ForCausalLM.get_kv_cache_spec(vllm_config)
    assert list(result) == ["model_owned_cache"]
    spec = result["model_owned_cache"]
    assert spec.block_size == 128
    assert spec.num_kv_heads == 16
    assert spec.head_size == 128
    assert spec.dtype == torch.bfloat16
    assert spec.sliding_window is None


def test_vllm_benchmark_builds_exact_deterministic_prompt_lengths():
    benchmark = _benchmark_module()
    tokenizer = SimpleNamespace(encode=lambda *_args, **_kwargs: [11, 12, 13])
    assert benchmark._exact_prompt_tokens(tokenizer, 8) == [11, 12, 13, 11, 12, 13, 11, 12]


def test_vllm_benchmark_derives_requested_metrics():
    benchmark = _benchmark_module()
    completion = SimpleNamespace(
        token_ids=[7] * 512,
        finish_reason="length",
    )
    metrics = SimpleNamespace(
        arrival_time=1.0,
        queued_ts=2.0,
        scheduled_ts=3.0,
        first_token_ts=4.0,
        last_token_ts=6.0,
        first_token_latency=0.25,
        num_generation_tokens=512,
        is_corrupted=False,
    )
    request = SimpleNamespace(
        outputs=[completion],
        prompt_token_ids=[5] * 128,
        metrics=metrics,
    )
    result = benchmark._measurement(request, 3.0, 128, 512)
    assert result["ttft_ms"] == 250.0
    assert result["tpot_ms"] == pytest.approx(2_000.0 / 511)
    assert result["e2el_ms"] == 3_000.0
    assert result["tokens_per_second_per_user"] == pytest.approx(511.0 / 2.0)
    assert result["ttft_percent_of_e2el"] == pytest.approx(100.0 / 12.0)
    assert len(result["output_token_ids_sha256"]) == 64


def test_vllm_server_benchmark_builds_exact_prompt_and_client_metrics():
    benchmark = _server_benchmark_module()
    assert benchmark._exact_prompt_tokens([11, 12, 13], 8) == [11, 12, 13, 11, 12, 13, 11, 12]
    payload = benchmark._completion_payload("model", [11, 12], 512)
    assert payload["max_tokens"] == 512
    assert payload["ignore_eos"] is True
    assert payload["temperature"] == 0.0
    assert payload["top_k"] == 1
    assert "min_tokens" not in payload
    request = {
        "first_token_seconds": 0.25,
        "last_token_seconds": 2.25,
        "wall_seconds": 3.0,
        "output_token_ids": [7] * 512,
        "finish_reason": "length",
        "usage": {"prompt_tokens": 128, "completion_tokens": 512},
        "stream_events": 513,
        "max_tokens_per_event": 1,
    }
    result = benchmark._measurement(request, 128, 512)
    assert result["ttft_ms"] == 250.0
    assert result["tpot_ms"] == pytest.approx(2_000.0 / 511)
    assert result["e2el_ms"] == 3_000.0
    assert result["tokens_per_second_per_user"] == pytest.approx(511.0 / 2.0)
    assert result["ttft_percent_of_e2el"] == pytest.approx(100.0 / 12.0)
    assert len(result["output_token_ids_sha256"]) == 64
