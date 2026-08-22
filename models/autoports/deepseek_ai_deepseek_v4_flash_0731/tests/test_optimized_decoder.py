"""Static and host-side gates for the per-device optimized decoder path."""

from __future__ import annotations

import ast
import inspect
import textwrap
from types import SimpleNamespace

from models.autoports.deepseek_ai_deepseek_v4_flash_0731.tt.fused_decoder import FusedDecoder
from models.autoports.deepseek_ai_deepseek_v4_flash_0731.tt.optimized_decoder import (
    OptimizedDeepSeekSparseMoE,
    OptimizedDecoder,
    optimization_policy,
)


def test_optimized_decoder_is_a_distinct_runtime_class() -> None:
    assert OptimizedDecoder is not FusedDecoder
    assert OptimizedDecoder.__module__.endswith(".optimized_decoder")
    assert OptimizedDecoder._hc_pre.__module__.endswith(".optimized_decoder")


def test_named_profiles_are_explicit_and_validated(expect_error) -> None:
    assert optimization_policy("fused_control").sinkhorn_iters == 20
    assert optimization_policy("sinkhorn_1").sinkhorn_iters == 1
    assert optimization_policy("sinkhorn_2").sinkhorn_iters == 2
    assert optimization_policy("sinkhorn_4").sinkhorn_iters == 4
    assert optimization_policy("sinkhorn_8").sinkhorn_iters == 8
    assert optimization_policy("sinkhorn_10").sinkhorn_iters == 10
    assert optimization_policy("sinkhorn_11").sinkhorn_iters == 11
    assert optimization_policy("sinkhorn_12").sinkhorn_iters == 12
    assert optimization_policy("sinkhorn_16").sinkhorn_iters == 16
    assert optimization_policy("moe_bfp8_hifi4_g64_b16_s2").moe_grid == (8, 8)
    assert optimization_policy("moe_bfp4_lofi_g64_b16_s2").moe_weight_dtype == "bfp4"
    assert optimization_policy("moe_bfp4_lofi_g32_b16_s4").moe_out_subblock_w == 4
    assert optimization_policy("moe_bfp4_lofi_g16_b16_s8").moe_fidelity == "lofi"
    assert optimization_policy("cumulative_bfp8_cache").cache_dtype == "bfp8"
    assert optimization_policy("cumulative_bfp8_cache").moe_l1_decode
    assert optimization_policy("cumulative_bfp8_cache").batch_sinkhorn_iters == 12
    assert not optimization_policy("cumulative_bfp8_cache_no_l1_moe").moe_l1_decode
    with expect_error(ValueError, "unknown DeepSeek optimized-decoder policy"):
        optimization_policy("functional")


def test_delivered_default_is_the_measured_optimized_policy() -> None:
    policy = optimization_policy("optimized")
    assert policy != optimization_policy("fused_control")
    assert policy.sinkhorn_iters == 11
    assert policy.batch_sinkhorn_iters == 12
    assert policy.moe_weight_dtype == "bfp4"
    assert policy.moe_fidelity == "lofi"
    assert policy.moe_grid == (8, 4)
    assert policy.moe_in0_block_w == 16
    assert policy.moe_out_subblock_w == 4
    assert policy.sharded_decode_norms
    assert policy.dram_sharded_dense
    assert policy.moe_l1_decode
    assert policy.sinkhorn_dtype == "bf16"
    assert policy.dense_weight_dtype == "bfp4"
    assert policy.dense_fidelity == "lofi"
    assert policy.cache_dtype == "bfp8"
    assert policy.packed_attention_projections
    assert policy.dram_attention_input_cores == 8
    assert policy.dram_output_input_cores == 8
    assert policy.dram_in0_block_w == 16
    assert policy.grouped_output_dram_sharded
    assert policy.grouped_output_in0_block_w == 16
    assert policy.pack_two_attention_projections
    assert policy.carry_q_norm_shard
    assert policy.moe_l1_prefill
    assert policy.shared_dram_sharded
    assert policy.dram_dense_min_n == 2560
    assert not policy.explicit_prefill_dense_program
    assert not policy.hc_norm_l1
    assert not policy.ffn_norm_l1


def test_optimized_hc_pre_executes_policy_not_fused_fallback() -> None:
    source = inspect.getsource(OptimizedDecoder._hc_pre)
    tree = ast.parse(textwrap.dedent(source))
    calls = {ast.unparse(node.func) for node in ast.walk(tree) if isinstance(node, ast.Call)}
    assert "self._optimized_rms_norm" in calls
    assert "ttnn.rms_norm" in inspect.getsource(OptimizedDecoder._optimized_rms_norm)
    assert "ttnn.linear" in calls
    assert "ttnn.softmax" in calls
    assert "ttnn.sum" in calls
    assert "super" not in calls
    assert "FusedDecoder" not in source
    assert "self._sinkhorn_iters" in source


def test_bfp8_prefill_cache_uses_exact_fill_dtype_without_changing_decode_updates() -> None:
    helper = inspect.getsource(OptimizedDecoder._paged_fill_cache)
    prefill = inspect.getsource(OptimizedDecoder._fill_prefill_cache)
    history = inspect.getsource(OptimizedDecoder._fill_raw_prefill_state)
    assert "value.dtype == target.tensor.dtype" in helper
    assert "ttnn.typecast(value, target.tensor.dtype)" in helper
    assert "ttnn.experimental.paged_fill_cache" in helper
    assert prefill.count("self._paged_fill_cache") == 3
    assert "self._paged_fill_cache" in history
    assert "_paged_update" not in OptimizedDecoder.__dict__


def test_measured_entrypoints_are_device_only_optimized_overrides() -> None:
    for method_name in (
        "prefill_forward",
        "decode_forward",
        "_project_q_kv",
        "_grouped_output_projection",
        "_hc_pre",
    ):
        method = OptimizedDecoder.__dict__[method_name]
        source = inspect.getsource(method)
        assert method.__module__.endswith(".optimized_decoder")
        assert "torch." not in source
        assert "from_torch" not in source
        assert "to_torch" not in source
    assert "OptimizedDecoder" in inspect.getsource(
        __import__(
            "models.autoports.deepseek_ai_deepseek_v4_flash_0731.tests.run_optimized_decoder_gate",
            fromlist=["main"],
        )
    )


def test_sinkhorn_policy_depends_on_active_batch_not_capacity() -> None:
    decoder = object.__new__(OptimizedDecoder)
    decoder.optimization_policy = optimization_policy("optimized")
    decoder._batch_lanes = tuple(SimpleNamespace(_sinkhorn_iters=-1) for _ in range(32))
    decoder._set_active_batch_sinkhorn(1)
    assert decoder._batch_lanes[0]._sinkhorn_iters == 11
    assert decoder._batch_lanes[1]._sinkhorn_iters == -1
    decoder._set_active_batch_sinkhorn(32)
    assert all(lane._sinkhorn_iters == 12 for lane in decoder._batch_lanes)
    decoder._set_active_batch_sinkhorn(1)
    assert decoder._batch_lanes[0]._sinkhorn_iters == 11


def test_indexed_sparse_path_has_exact_top_k_contract_without_nnz() -> None:
    decode_source = inspect.getsource(OptimizedDeepSeekSparseMoE.forward)
    prefill_source = inspect.getsource(OptimizedDeepSeekSparseMoE._forward_l1_prefill)
    for source in (decode_source, prefill_source):
        assert '"indices"' in source or "indices=indices" in source
        assert "self.top_k" in source
        assert '"nnz"' not in source
        assert "nnz=" not in source
