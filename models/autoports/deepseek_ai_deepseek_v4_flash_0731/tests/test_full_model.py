"""Host/static gates for the full-model and split-sampling contracts."""

from __future__ import annotations

import hashlib
import inspect
import json
import struct
from pathlib import Path
from types import SimpleNamespace

import torch

from models.autoports.deepseek_ai_deepseek_v4_flash_0731.config import DeepSeekV4FlashConfig
from models.autoports.deepseek_ai_deepseek_v4_flash_0731.tests.run_full_model_readiness import (
    require_readiness_bar,
    score_top_k,
)
from models.autoports.deepseek_ai_deepseek_v4_flash_0731.tt.generator import (
    _UNCHANGED_PAGE_TABLE,
    Generator,
    RuntimeAudit,
    _page_table_version_changed,
    build_generator,
)
from models.autoports.deepseek_ai_deepseek_v4_flash_0731.tt import model as model_module
from models.autoports.deepseek_ai_deepseek_v4_flash_0731.tt.model import (
    FULL_DECODER_WEIGHT_BYTES_PER_DEVICE,
    FULL_LAYER_INDICES,
    QUIETBOX2_CONTEXT,
    QUIETBOX2_QUANTIZED_DECODER_WEIGHT_BYTES_PER_DEVICE,
    QUIETBOX2_SELECTIVE_BFP4_DECODER_WEIGHT_BYTES_PER_DEVICE,
    STREAMING_PREFILL_BLOCK_SIZE,
    STREAMING_PREFILL_PROGRAM_CACHE_BLOCKS,
    TERMINAL_WEIGHT_BYTES_PER_DEVICE,
    USABLE_P300C_DRAM_BYTES_PER_DEVICE,
    DeepSeekV4FlashModel,
    FullModelCapacityError,
    _prefill_execution_length,
    _should_clear_streaming_program_cache,
    estimate_full_model_capacity,
    require_locked_deployment_policy,
    require_selected_decoder_policy,
)
from models.autoports.deepseek_ai_deepseek_v4_flash_0731.tt.multichip_decoder import (
    QUIETBOX2_MIXED_BFP2_POLICY,
    QUIETBOX2_SELECTIVE_BFP4_LAYERS,
    QUIETBOX2_SELECTIVE_BFP4_POLICY,
    STOCK_PRECISION_POLICY,
)
from models.common.sampling import SamplingParams


def test_full_context_capacity_is_recomputed_and_physically_impossible_on_tp4() -> None:
    estimate = estimate_full_model_capacity()
    assert estimate.max_context == 1_048_576
    assert estimate.layer_count == 43
    assert estimate.decoder_weight_bytes_per_device == FULL_DECODER_WEIGHT_BYTES_PER_DEVICE
    assert estimate.kv_cache_bytes_per_device == 4_252_943_904
    assert estimate.terminal_weight_bytes_per_device == TERMINAL_WEIGHT_BYTES_PER_DEVICE == 531_898_368
    assert estimate.required_bytes_per_device == 57_998_069_952
    assert estimate.usable_bytes_per_device == USABLE_P300C_DRAM_BYTES_PER_DEVICE
    assert estimate.over_budget_bytes_per_device == 24_087_774_400
    assert not estimate.fits
    minimum = estimate_full_model_capacity(max_context=1)
    assert minimum.required_bytes_per_device == 53_749_321_312
    assert minimum.over_budget_bytes_per_device == 19_839_025_760
    contract = json.loads((Path(__file__).parents[1] / "doc" / "context_contract.json").read_text())
    assert contract["full_model_runnable"] is True
    assert contract["full_model_status"] == "qualified-mixed-bfp2"
    assert contract["supported_context"]["prefill"] == 130_560
    assert contract["supported_context"]["decode"] == 131_072
    assert contract["capacity_evidence"]["stock_required_bytes_per_device_at_hf_context"] == 57_998_069_952
    assert contract["capacity_evidence"]["stock_deficit_bytes_per_device_at_hf_context"] == 24_087_774_400
    assert contract["inherited_multichip_decoder_context"]["supported_context"] == {
        "prefill": 8192,
        "decode": 1048576,
    }
    assert not minimum.fits


def test_production_build_fails_capacity_before_checkpoint_or_device_work(expect_error) -> None:
    with expect_error(FullModelCapacityError, "hard p300c DRAM deficit"):
        DeepSeekV4FlashModel.from_checkpoint("/path/that/must/not/be/read", object())
    with expect_error(FullModelCapacityError, "hard p300c DRAM deficit"):
        build_generator("/path/that/must/not/be/read", object())


def test_quantized_quietbox2_capacity_matches_exact_selected_layout() -> None:
    estimate = estimate_full_model_capacity(deployment_mode=QUIETBOX2_MIXED_BFP2_POLICY)
    assert estimate.deployment_mode == QUIETBOX2_MIXED_BFP2_POLICY
    assert estimate.max_context == QUIETBOX2_CONTEXT == 131_072
    assert estimate.max_batch_size == 1
    assert estimate.decoder_weight_bytes_per_device == QUIETBOX2_QUANTIZED_DECODER_WEIGHT_BYTES_PER_DEVICE
    assert estimate.decoder_weight_bytes_per_device == 30_149_255_680
    assert estimate.kv_cache_bytes_per_device == 541_220_896
    assert estimate.required_bytes_per_device == 31_267_920_576
    assert estimate.over_budget_bytes_per_device == -2_642_374_976
    assert estimate.fits


def test_selective_bfp4_quietbox2_capacity_matches_exact_selected_layout() -> None:
    estimate = estimate_full_model_capacity(deployment_mode=QUIETBOX2_SELECTIVE_BFP4_POLICY)
    assert estimate.deployment_mode == QUIETBOX2_SELECTIVE_BFP4_POLICY
    assert estimate.max_context == QUIETBOX2_CONTEXT == 131_072
    assert estimate.max_batch_size == 1
    assert QUIETBOX2_SELECTIVE_BFP4_LAYERS == frozenset({2, 27, 29, 32, 34, 36, 41, 42})
    assert estimate.decoder_weight_bytes_per_device == QUIETBOX2_SELECTIVE_BFP4_DECODER_WEIGHT_BYTES_PER_DEVICE
    assert estimate.decoder_weight_bytes_per_device == 32_296_739_328
    assert estimate.kv_cache_bytes_per_device == 541_220_896
    assert estimate.required_bytes_per_device == 33_415_404_224
    assert estimate.over_budget_bytes_per_device == -494_891_328
    assert estimate.fits


def test_quantized_quietbox2_admission_is_exact_and_fails_closed(expect_error) -> None:
    with expect_error(ValueError, "qualified only for all 43 layers"):
        DeepSeekV4FlashModel.from_checkpoint(
            "/path/that/must/not/be/read",
            object(),
            deployment_mode=QUIETBOX2_MIXED_BFP2_POLICY,
            max_context=QUIETBOX2_CONTEXT - 1,
        )
    with expect_error(ValueError, "qualified only for all 43 layers"):
        DeepSeekV4FlashModel.from_checkpoint(
            "/path/that/must/not/be/read",
            object(),
            deployment_mode=QUIETBOX2_MIXED_BFP2_POLICY,
            max_batch_size=2,
        )
    with expect_error(ValueError, "qualified only for all 43 layers"):
        DeepSeekV4FlashModel.from_checkpoint(
            "/path/that/must/not/be/read",
            object(),
            deployment_mode=QUIETBOX2_SELECTIVE_BFP4_POLICY,
            max_context=QUIETBOX2_CONTEXT - 1,
        )


def test_quantized_reduced_probe_requires_explicit_admission(monkeypatch, expect_error) -> None:
    class FakeLayerCheckpoint:
        def __init__(self, *_args, **_kwargs) -> None:
            pass

        def materialize(self):
            return {}, None, None, None

    class FakeDecoder:
        def __init__(self, *_args, **kwargs) -> None:
            self.rope_cos = object()
            self.rope_sin = object()
            self.rope_trans = object()
            self.moe_compute_profile = kwargs.get("moe_compute_profile", "lofi")
            self.dense_compute_profile = kwargs.get("dense_compute_profile", "lofi")

    def fake_model_init(self, **kwargs) -> None:
        self.__dict__.update(kwargs)

    sentinel = object()
    monkeypatch.setattr(model_module, "load_terminal_weights", lambda *_args, **_kwargs: sentinel)
    monkeypatch.setattr(model_module, "LayerCheckpoint", FakeLayerCheckpoint)
    monkeypatch.setattr(model_module, "MultichipDecoder", FakeDecoder)
    monkeypatch.setattr(DeepSeekV4FlashModel, "__init__", fake_model_init)

    model = DeepSeekV4FlashModel.from_checkpoint(
        "/path/that/must/not/be/read",
        object(),
        deployment_mode=QUIETBOX2_SELECTIVE_BFP4_POLICY,
        layer_indices=(0,),
        max_context=128,
        allow_reduced_probe=True,
        moe_compute_profile="lofi_fp32",
        dense_compute_profile="hifi2",
    )

    assert model.reduced_probe
    assert model.layer_indices == (0,)
    assert model.max_context == 128
    assert model.deployment_mode == QUIETBOX2_SELECTIVE_BFP4_POLICY
    assert model.moe_compute_profile == "lofi_fp32"
    assert model.dense_compute_profile == "hifi2"

    with expect_error(ValueError, "explicit reduced probes"):
        DeepSeekV4FlashModel.from_checkpoint(
            "/path/that/must/not/be/read",
            object(),
            deployment_mode=QUIETBOX2_SELECTIVE_BFP4_POLICY,
            moe_compute_profile="lofi_fp32",
        )


def test_full_model_deployment_policy_fails_closed_on_experiment_env(monkeypatch, expect_error) -> None:
    monkeypatch.setenv("DSV4_MULTICHIP_CCL_DTYPE", "bfp8")
    with expect_error(RuntimeError, "qualified no-override policy"):
        require_locked_deployment_policy()
    with expect_error(RuntimeError, "DSV4_MULTICHIP_CCL_DTYPE"):
        DeepSeekV4FlashModel.from_checkpoint("/path/that/must/not/be/read", object())
    monkeypatch.delenv("DSV4_MULTICHIP_CCL_DTYPE")
    monkeypatch.setenv("DSV4_FUTURE_EXPERIMENT", "enabled")
    with expect_error(RuntimeError, "DSV4_FUTURE_EXPERIMENT"):
        build_generator("/path/that/must/not/be/read", object())


def test_direct_model_policy_validation_rejects_stale_or_changed_decoder_policy(expect_error) -> None:
    layer = SimpleNamespace(
        experimental_policy_overrides=(),
        optimization_policy=SimpleNamespace(name="optimized"),
        ccl_dtype="bf16",
        topology_experiment="grouped_o_a_split_shared_dram",
        qr_projection_experiment="separate",
        residual_layout="replicated",
        attention_ccl_placement="post_matmul_allreduce",
        moe=SimpleNamespace(projection_experiment="packed"),
        deployment_precision=STOCK_PRECISION_POLICY,
        moe_compute_profile="lofi",
        dense_compute_profile="lofi",
    )
    require_selected_decoder_policy([layer])
    layer.ccl_dtype = "bfp8"
    with expect_error(RuntimeError, "ccl_dtype.*bfp8"):
        require_selected_decoder_policy([layer])
    layer.ccl_dtype = "bf16"
    layer.experimental_policy_overrides = ("DSV4_ROUTED_GATE_BLOCK",)
    with expect_error(RuntimeError, "DSV4_ROUTED_GATE_BLOCK"):
        require_selected_decoder_policy([layer])
    layer.experimental_policy_overrides = ()
    with expect_error(RuntimeError, "deployment_precision.*stock"):
        require_selected_decoder_policy([layer], deployment_mode=QUIETBOX2_MIXED_BFP2_POLICY)
    layer.deployment_precision = QUIETBOX2_MIXED_BFP2_POLICY
    with expect_error(RuntimeError, "moe_compute_profile.*lofi"):
        require_selected_decoder_policy(
            [layer],
            deployment_mode=QUIETBOX2_MIXED_BFP2_POLICY,
            moe_compute_profile="lofi_fp32",
        )


def test_prefill_sampling_admission_places_slot_state_and_resets_request() -> None:
    class FakeSampling:
        def __init__(self) -> None:
            self.tt_sampling = SimpleNamespace(max_batch_size=32)
            self.calls = []

        def apply_prefill_state(self, **kwargs) -> None:
            self.calls.append(kwargs)

    generator = object.__new__(Generator)
    generator.model = SimpleNamespace(max_batch_size=32)
    generator.sampling = FakeSampling()
    generator.audit = RuntimeAudit()
    generator._sampling_params = SamplingParams(
        temperature=0.7,
        top_k=4,
        top_p=0.9,
        presence_penalty=0.25,
        frequency_penalty=0.5,
        repetition_penalty=1.1,
        seed=1234,
    )
    prompt = torch.tensor([10, 20, 10], dtype=torch.int64)

    generator._apply_prefill_sampling_state(prompt, slot=7)

    assert len(generator.sampling.calls) == 1
    call = generator.sampling.calls[0]
    assert call["empty_slots"] == [7]
    assert call["replicate_seeds"] is False
    assert call["sampling_params"].top_k[7] == 4
    assert call["sampling_params"].presence_penalty[7] == 0.25
    assert call["sampling_params"].seed[0] == 1234
    assert call["prompt_tokens"].shape == (32, 3)
    torch.testing.assert_close(call["prompt_tokens"][7], prompt)
    assert torch.all(call["prompt_tokens"][:7] == -1)
    assert torch.all(call["prompt_tokens"][8:] == -1)
    assert generator.audit.sampler_state_initializations == 1


def test_decode_sampling_advances_rng_and_reports_actual_trace_mode() -> None:
    replay = inspect.getsource(Generator.decode_trace_step)
    eager = inspect.getsource(Generator.generate_token_ids)
    assert replay.index("seed_manager.get_new_values([state.slot])") < replay.index("self.sampling.sample(")
    assert "enable_trace=state.sampler_traced" in replay
    assert "if state.sampler_traced:" in replay
    assert "self.audit.sampler_eager_steps += 1" in replay
    assert eager.index("seed_manager.get_new_values([slot])") < eager.rindex("self.sampling.sample(")


def test_reduced_build_is_explicitly_probe_only(expect_error) -> None:
    with expect_error(ValueError, "explicit representative-layer probes"):
        DeepSeekV4FlashModel.from_checkpoint(
            "/path/that/must/not/be/read",
            object(),
            layer_indices=(0, 2, 3, 4),
        )


def test_full_model_preserves_selected_decoder_and_terminal_path() -> None:
    constructor = inspect.getsource(DeepSeekV4FlashModel.from_checkpoint)
    embed = inspect.getsource(DeepSeekV4FlashModel.embed_tokens)
    hyper = inspect.getsource(DeepSeekV4FlashModel._hyper_head)
    decode = inspect.getsource(DeepSeekV4FlashModel.decode_forward)
    assert "MultichipDecoder(" in constructor
    assert 'optimization_profile="optimized"' in constructor
    assert "weights_dtype=ttnn.bfloat16" in constructor
    assert "deployment_precision=deployment_mode" in constructor
    assert "shared_rope.get(rope_kind)" in constructor
    assert "shared_rope.setdefault" in constructor
    assert "ttnn.all_gather" in embed
    assert "ttnn.Topology.Ring" in embed
    assert "ttnn.repeat" in embed
    assert "self.hyper_head_scale" in hyper
    assert "self.final_norm" in inspect.getsource(DeepSeekV4FlashModel.terminal_logits)
    assert "self.lm_head.forward" in inspect.getsource(DeepSeekV4FlashModel.terminal_logits)
    assert "ttnn.plus_one(current_pos, skip_negative_entries=True)" in decode


def test_public_prefill_owns_non_aligned_and_mixed_prompt_slicing() -> None:
    source = inspect.getsource(DeepSeekV4FlashModel.prepare_prefill)
    forward = inspect.getsource(DeepSeekV4FlashModel.prefill_forward)
    assert "exact = token_ids[row, :length].contiguous()" in source
    assert "length > self.max_context" in source
    assert "slot_ids must be unique" in source
    assert "query_chunk_size=query_chunk_size" in source
    assert "logits_by_slot.get(slot, inactive)" in forward
    assert "ttnn.zeros_like(template)" in forward


def test_long_prefill_is_bounded_to_hca_aligned_blocks() -> None:
    prepare = inspect.getsource(DeepSeekV4FlashModel.prepare_prefill)
    forward = inspect.getsource(DeepSeekV4FlashModel.prefill_forward)
    assert STREAMING_PREFILL_BLOCK_SIZE == 128
    assert _prefill_execution_length(128) == 128
    assert _prefill_execution_length(129) == 256
    assert _prefill_execution_length(232) == 256
    assert _prefill_execution_length(130_560) == 130_560
    assert STREAMING_PREFILL_PROGRAM_CACHE_BLOCKS == 64
    assert not _should_clear_streaming_program_cache(63, 1020)
    assert _should_clear_streaming_program_cache(64, 1020)
    assert _should_clear_streaming_program_cache(960, 1020)
    assert not _should_clear_streaming_program_cache(1020, 1020)
    assert "length > STREAMING_PREFILL_BLOCK_SIZE" in prepare
    assert "self._upload_position_ids(execution_length)" in prepare
    assert "valid_seq_len=valid_seq_len" in forward
    assert "range(0, execution_length, STREAMING_PREFILL_BLOCK_SIZE)" in forward
    assert "terminal_offset = (lane.prompt_length - 1) % STREAMING_PREFILL_BLOCK_SIZE" in forward
    assert ".prefill_forward_block(" in forward
    assert "ttnn.deallocate(previous)" in forward
    assert "ttnn.deallocate(position_ids)" in forward
    assert "self.mesh_device.clear_program_cache()" in forward
    assert "ttnn.synchronize_device(self.mesh_device)" in forward
    assert "streamwise_hc_collapse(" in inspect.getsource(DeepSeekV4FlashModel._hyper_head)


def test_explicit_cache_page_table_and_reset_contracts() -> None:
    cache_state = inspect.getsource(DeepSeekV4FlashModel.cache_state)
    updates = inspect.getsource(DeepSeekV4FlashModel.update_page_tables)
    reset = inspect.getsource(Generator.reset)
    assert '"local"' in cache_state and '"compressed"' in cache_state and '"indexer"' in cache_state
    assert updates.count("ttnn.copy_host_to_device_tensor") == 2
    assert "physical_row_lut" in updates
    assert ".reshape(1, -1)" in updates
    assert "conflicting updates" in updates
    assert "ttnn.fill(" in reset
    release = inspect.getsource(Generator.release_decode_trace)
    assert "state.model_trace.release" in release
    assert "self.sampling.reset_trace()" in release
    assert "ttnn.synchronize_device" in release
    assert "ttnn.deallocate(tensor, force=True)" in release


def test_canonical_split_sampling_and_separate_trace_contract() -> None:
    init = inspect.getsource(Generator.__init__)
    token_buffer = inspect.getsource(Generator._new_token_buffer)
    prepare = inspect.getsource(Generator.prepare_decode_trace)
    replay = inspect.getsource(Generator.decode_trace_step)
    assert "SamplingGenerator(" in init
    assert '"allow_force_argmax": False' in init
    assert "pad_logits_to_power_of_2=True" in init
    assert "self.model.capture_decode_trace" in prepare
    assert "self.sampling.capture_trace" in prepare
    assert prepare.index("self.model.capture_decode_trace") < prepare.index("self.sampling.capture_trace")
    assert "tt_out_tok=token_buffer" in prepare
    sampler_capture = prepare.index("self.sampling.capture_trace")
    assert prepare.index("self._copy_host(token_host", sampler_capture) > sampler_capture
    assert prepare.index("self._copy_host(position_host", sampler_capture) > sampler_capture
    assert "state.model_trace.execute" in replay
    assert "tt_out_tok=state.token_buffer" in replay
    assert "_page_table_version_changed(page_table_version, state.page_table_version)" in replay
    assert "torch.zeros((1, 1, 1, 32)" in token_buffer
    assert "host[0, 0, 0, slot]" in token_buffer
    decode = inspect.getsource(DeepSeekV4FlashModel.decode_forward)
    assert "[0, 0, 0, slot]" in decode
    assert "(slot, 31 - slot)" in decode


def test_optimized_device_mode_has_no_host_logits_or_token_feedback() -> None:
    replay = inspect.getsource(Generator.decode_trace_step)
    branch_start = replay.index('if state.sampling_mode == "device"')
    branch_else = replay.index("else:", branch_start)
    device_branch = replay[branch_start:branch_else]
    host_branch = replay[branch_else:]
    assert "gather_logits_for_host" not in device_branch
    assert "copy_host" not in device_branch
    assert "gather_logits_for_host" in host_branch
    assert "host_token_feedback_writes" in host_branch


def test_production_generator_rejects_reduced_model_and_build_interface_is_standard() -> None:
    assert str(inspect.signature(build_generator)).startswith("(model_dir:")
    generate_signature = inspect.signature(Generator.generate)
    assert generate_signature.parameters["enable_trace"].kind is inspect.Parameter.KEYWORD_ONLY
    assert generate_signature.parameters["next_input"].kind is inspect.Parameter.KEYWORD_ONLY
    source = inspect.getsource(Generator.__init__)
    assert "production Generator rejects reduced-layer/context probe models" in source
    assert FULL_LAYER_INDICES == tuple(range(DeepSeekV4FlashConfig().num_hidden_layers))


def test_readiness_top_k_reports_all_required_cutoffs(expect_error) -> None:
    reference = torch.arange(200, dtype=torch.int64).reshape(2, 100)
    report = score_top_k([0, 150], reference)
    assert report.samples == 2
    assert report.top1 == 50.0
    assert report.top5 == 50.0
    assert report.top100 == 100.0
    with expect_error(AssertionError, "top5=50.000%"):
        require_readiness_bar(report, label="unit")
    require_readiness_bar(score_top_k([0], reference[:1]), label="unit-pass")


def test_omitted_page_table_version_means_unchanged() -> None:
    assert not _page_table_version_changed(_UNCHANGED_PAGE_TABLE, "identity")
    assert not _page_table_version_changed("identity", "identity")
    assert _page_table_version_changed("permuted", "identity")
    assert _page_table_version_changed(None, "identity")


def test_fresh_aime24_reference_is_complete_and_self_consistent() -> None:
    evidence = Path(__file__).parents[1] / "doc" / "full_model"
    artifact_path = evidence / "aime24_hf_reference_100_cpu.json"
    status = json.loads((evidence / "aime24_reference_status.json").read_text())
    artifact_bytes = artifact_path.read_bytes()
    artifact = json.loads(artifact_bytes)

    assert status["status"] == artifact["status"] == "complete"
    assert status["artifact"]["valid"] is True
    assert status["model_revision"] == artifact["model_revision"] == "7872f01b1d1fe23eabc4c98b48bffcef5a386062"
    assert hashlib.sha256(artifact_bytes).hexdigest() == status["artifact"]["sha256"]
    assert artifact["runtime"]["layers"] == 43
    assert artifact["runtime"]["load"]["expected_parameters"] == 67_569
    assert artifact["runtime"]["load"]["loaded_parameters"] == 67_569
    runner_path = Path(__file__).parent / "run_hf_reference_cpu.py"
    assert artifact["runtime"]["runner"] == str(runner_path.resolve())
    assert artifact["runtime"]["runner_sha256"] == hashlib.sha256(runner_path.read_bytes()).hexdigest()
    assert status["runtime"]["runner_sha256"] == artifact["runtime"]["runner_sha256"]
    assert set(artifact["runtime"]["source_sha256"]) == {
        "inference/model.py",
        "inference/kernel.py",
        "inference/config.json",
        "encoding/encoding_dsv4.py",
        "tokenizer.json",
        "model.safetensors.index.json",
    }

    prompt = artifact["prompt"]
    assert prompt["source_field"] == "doc.problem"
    assert prompt["tokens"] == len(prompt["token_ids"]) == 135
    assert hashlib.sha256(prompt["rendered_text"].encode()).hexdigest() == prompt["text_sha256"]
    token_bytes = struct.pack(f"<{len(prompt['token_ids'])}q", *prompt["token_ids"])
    assert hashlib.sha256(token_bytes).hexdigest() == prompt["token_ids_sha256"]

    generation = artifact["generation"]
    tokens = generation["completion_token_ids"]
    top100 = generation["hf_top100_token_ids"]
    assert generation["requested_tokens"] == generation["completed_tokens"] == 100
    assert len(tokens) == len(top100) == 100
    assert all(len(row) == len(set(row)) == 100 for row in top100)
    assert all(token == row[0] for token, row in zip(tokens, top100))

    for filename, tt_token, expected_rank in (
        ("reference_linkage_layer1_seq5.json", 126_264, 5),
        ("reference_linkage_layer1_seq31.json", 13_736, 1),
    ):
        linkage = json.loads((evidence / filename).read_text())
        assert linkage["status"] == "reduced-validation"
        assert linkage["runtime"]["runner_sha256"] == artifact["runtime"]["runner_sha256"]
        assert linkage["generation"]["hf_top100_token_ids"][0].index(tt_token) + 1 == expected_rank
