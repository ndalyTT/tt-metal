"""Host/static gates for the fixed four-device multichip decoder."""

from __future__ import annotations

import ast
import inspect
import textwrap
from types import SimpleNamespace

import torch

import ttnn
from models.autoports.deepseek_ai_deepseek_v4_flash_0731.config import DeepSeekV4FlashConfig
from models.autoports.deepseek_ai_deepseek_v4_flash_0731.tt.multichip_decoder import (
    CCL_NUM_LINKS,
    INDEXER_SEQUENCE_AXIS,
    MULTICHIP_STRATEGY,
    QUIETBOX2_MIXED_BFP2_POLICY,
    QUIETBOX2_SELECTIVE_BFP4_LAYERS,
    QUIETBOX2_SELECTIVE_BFP4_POLICY,
    STOCK_PRECISION_POLICY,
    TARGET_MESH_SHAPE,
    TP_AXIS,
    TP_DEGREE,
    MultichipDecoder,
    MultichipDeepSeekSparseMoE,
    _contiguous_page_runs,
    _cyclic_permutation,
    multichip_cache_bytes,
    multichip_cache_shapes,
    multichip_stack_cache_bytes,
    tensor_parallel_shapes,
)
from models.autoports.deepseek_ai_deepseek_v4_flash_0731.tt.optimized_decoder import OptimizedDecoder


def _calls(method) -> set[str]:
    tree = ast.parse(textwrap.dedent(inspect.getsource(method)))
    return {ast.unparse(node.func) for node in ast.walk(tree) if isinstance(node, ast.Call)}


def test_multichip_decoder_is_a_real_optimized_subclass() -> None:
    assert MultichipDecoder is not OptimizedDecoder
    assert issubclass(MultichipDecoder, OptimizedDecoder)
    assert MultichipDecoder.__module__.endswith(".multichip_decoder")
    upload = inspect.getsource(MultichipDecoder._upload_dense_weights)
    assert "super()._upload_dense_weights(state)" in upload
    constructor = inspect.getsource(MultichipDecoder.__init__)
    assert 'profile != "optimized"' in constructor
    assert "weights_dtype != ttnn.bfloat16" in constructor


def test_host_packed_attention_preserves_compressor_and_indexer_ranges() -> None:
    upload = inspect.getsource(MultichipDecoder._upload_dense_weights)

    assert "old_packed_width = int(old_packed.shape[-1])" in upload
    assert 'attn.compressor.wkv.weight' in upload
    assert 'attn.compressor.wgate.weight' in upload
    assert 'attn.indexer.compressor.wkv.weight' in upload
    assert 'attn.indexer.compressor.wgate.weight' in upload
    assert 'attn.indexer.weights_proj.weight' in upload
    assert "packed_host.shape[-1] != old_packed_width" in upload


def test_only_complete_quietbox_mesh_strategy_is_exposed() -> None:
    assert TARGET_MESH_SHAPE == (4, 1)
    assert TP_DEGREE == 4
    assert TP_AXIS == 0
    assert CCL_NUM_LINKS == 2
    assert INDEXER_SEQUENCE_AXIS == 1
    assert MULTICHIP_STRATEGY.mesh_shape == TARGET_MESH_SHAPE
    assert MULTICHIP_STRATEGY.residual == "replicated"
    assert MULTICHIP_STRATEGY.kv_cache == "replicated_single_kv_head"
    assert MULTICHIP_STRATEGY.experts == "top6_intermediate_tensor_parallel"


def test_quantized_precision_policy_changes_only_routed_gate_up(monkeypatch) -> None:
    module = __import__(
        "models.autoports.deepseek_ai_deepseek_v4_flash_0731.tt.multichip_decoder",
        fromlist=["MultichipDeepSeekSparseMoE"],
    )
    captured = []

    def fake_moe(*args, **kwargs):
        captured.append(kwargs)
        return SimpleNamespace()

    monkeypatch.setattr(module, "MultichipDeepSeekSparseMoE", fake_moe)
    decoder = object.__new__(MultichipDecoder)
    decoder.mesh_device = object()
    decoder._prefix = "layers.0"
    decoder.layer_idx = 0
    decoder.config = SimpleNamespace(
        hidden_size=4096,
        moe_intermediate_size=2048,
        num_experts=256,
        num_experts_per_tok=6,
        swiglu_limit=7.0,
    )
    sentinel = object()
    host = SimpleNamespace(
        expert_w1=sentinel,
        expert_w2=sentinel,
        expert_w3=sentinel,
        tensors={
            "layers.0.ffn.shared_experts.w1.weight": sentinel,
            "layers.0.ffn.shared_experts.w2.weight": sentinel,
            "layers.0.ffn.shared_experts.w3.weight": sentinel,
        },
    )

    decoder.deployment_precision = QUIETBOX2_MIXED_BFP2_POLICY
    decoder.moe_compute_profile = "lofi"
    decoder._build_moe(host)
    decoder.deployment_precision = QUIETBOX2_SELECTIVE_BFP4_POLICY
    decoder.layer_idx = min(QUIETBOX2_SELECTIVE_BFP4_LAYERS)
    decoder._build_moe(host)
    decoder.layer_idx = next(layer for layer in range(43) if layer not in QUIETBOX2_SELECTIVE_BFP4_LAYERS)
    decoder._build_moe(host)
    decoder.deployment_precision = STOCK_PRECISION_POLICY
    decoder._build_moe(host)

    assert captured[0]["routed_gate_up_dtype"] == ttnn.bfloat2_b
    assert captured[0]["weights_dtype"] == ttnn.bfloat4_b
    assert captured[1]["routed_gate_up_dtype"] == ttnn.bfloat4_b
    assert captured[1]["weights_dtype"] == ttnn.bfloat4_b
    assert captured[2]["routed_gate_up_dtype"] == ttnn.bfloat2_b
    assert captured[2]["weights_dtype"] == ttnn.bfloat4_b
    assert captured[3]["routed_gate_up_dtype"] == ttnn.bfloat4_b
    assert captured[3]["weights_dtype"] == ttnn.bfloat4_b


def test_shared_rope_and_precision_are_explicit_constructor_inputs() -> None:
    constructor = inspect.getsource(MultichipDecoder.__init__)
    build_moe = inspect.getsource(MultichipDecoder._build_moe)
    hc_pre = inspect.getsource(MultichipDecoder._hc_pre)
    assert "shared_rope is None" in constructor
    assert "self.rope_cos, self.rope_sin, self.rope_trans = shared_rope" in constructor
    assert "deployment_precision not in SUPPORTED_PRECISION_POLICIES" in constructor
    assert "ttnn.bfloat2_b" in build_moe
    assert "routed_gate_up_dtype=routed_gate_up_dtype" in build_moe
    assert 'self.hc_collapse_strategy = "streamwise_fp32"' in constructor
    assert 'getattr(self, "hc_collapse_strategy", "reduce") == "streamwise_fp32"' in hc_pre


def test_calculated_global_and_local_tensor_shapes() -> None:
    c = DeepSeekV4FlashConfig()
    assert tensor_parallel_shapes(c) == {
        "q_b_weight": ((1024, 32768), (1024, 8192)),
        "query": ((1, 64, 1, 512), (1, 16, 1, 512)),
        "o_a_weight": ((1, 8, 4096, 1024), (1, 2, 4096, 1024)),
        "o_b_weight": ((8192, 4096), (2048, 4096)),
        "expert_gate_up_weight": ((256, 4096, 2048), (256, 4096, 512)),
        "expert_gate_up_packed_weight": ((1, 256, 4096, 4096), (1, 256, 4096, 1024)),
        "expert_down_weight": ((256, 2048, 4096), (256, 512, 4096)),
        "shared_gate_up_weight": ((4096, 2048), (4096, 512)),
        "shared_gate_up_packed_weight": ((4096, 4096), (4096, 1024)),
        "shared_down_weight": ((2048, 4096), (512, 4096)),
    }


def test_attention_and_moe_each_have_one_explicit_ring_reduction() -> None:
    attention_source = inspect.getsource(MultichipDecoder._grouped_output_projection)
    moe_source = inspect.getsource(MultichipDecoder._moe_forward)
    local_moe_source = inspect.getsource(MultichipDeepSeekSparseMoE.forward)
    assert attention_source.count("_all_reduce_partial") == 1
    assert moe_source.count("_all_reduce_partial") == 1
    assert local_moe_source.count("_all_reduce_partial") == 0
    helper_source = inspect.getsource(
        __import__(
            "models.autoports.deepseek_ai_deepseek_v4_flash_0731.tt.multichip_decoder",
            fromlist=["_all_reduce_partial"],
        )._all_reduce_partial
    )
    assert "ttnn.Topology.Ring" in helper_source
    assert "os.environ" not in helper_source
    assert 'ccl_dtype: str = "bf16"' in helper_source


def test_moe_collective_occurs_once_after_all_chunks(monkeypatch) -> None:
    module = __import__(
        "models.autoports.deepseek_ai_deepseek_v4_flash_0731.tt.multichip_decoder",
        fromlist=["_all_reduce_partial"],
    )
    decoder = object.__new__(MultichipDecoder)
    decoder.moe = SimpleNamespace(_shared_dram_programs={}, use_shared_dram_sharding=False)
    decoder.ccl_dtype = "bf16"
    partial = object()
    calls = []
    monkeypatch.setattr(OptimizedDecoder, "_moe_forward", lambda self, x, ids: partial, raising=False)
    monkeypatch.setattr(
        module,
        "_all_reduce_partial",
        lambda value, persistent=None, *, ccl_dtype: calls.append((value, ccl_dtype)) or "reduced",
    )
    assert decoder._moe_forward("hidden", "ids") == "reduced"
    assert calls == [(partial, "bf16")]


def test_runtime_reshapes_use_rank_local_tensor_dimensions() -> None:
    project_source = inspect.getsource(MultichipDecoder._project_q_kv)
    prefill_source = inspect.getsource(MultichipDecoder._attention_prefill)
    output_source = inspect.getsource(MultichipDecoder._grouped_output_projection)
    moe_source = inspect.getsource(MultichipDeepSeekSparseMoE.forward)
    assert "local_heads = c.num_attention_heads // TP_DEGREE" in project_source
    assert "[1, x.shape[2], local_heads, c.head_dim]" in project_source
    assert "[1, local_heads, chunk.end, c.head_dim]" in prefill_source
    assert "local_groups = c.o_groups // TP_DEGREE" in output_source
    assert "local_groups * c.o_lora_rank" in output_source
    assert "self._optimized_linear(projected, self.o_b)" in output_source
    assert "self.local_intermediate_size" in moe_source
    assert "(self.top_k, 1, self.intermediate_size)" not in moe_source
    assert moe_source.count("self._sparse_projection") >= 2
    assert "self.routed_gate_up" in moe_source
    assert "self.routed_gate" in moe_source
    assert "self.routed_up" in moe_source
    assert 'self.projection_experiment == "packed"' in moe_source
    upload_source = inspect.getsource(MultichipDecoder._upload_dense_weights)
    assert 'self._configure_tp_dram_linear("q_b", "q_b")' in upload_source
    assert 'self._configure_tp_dram_linear("o_b", "o_b")' in upload_source


def test_replicated_indexer_does_not_treat_tp_as_sequence_parallel() -> None:
    source = inspect.getsource(MultichipDecoder._indexer_topk)
    assert "seq_shard_axes=[INDEXER_SEQUENCE_AXIS]" in source
    assert "chunk_start_idx=index_bank.shape[2] - 32" in source


def test_streaming_prefill_batches_attention_and_preserves_ring_boundaries() -> None:
    forward = inspect.getsource(MultichipDecoder.prefill_forward_block)
    attention = inspect.getsource(MultichipDecoder._attention_streaming_block)
    boundary = inspect.getsource(MultichipDecoder._streaming_csa_boundary_entries)

    assert "_attention_streaming_block(" in forward
    assert "_attention_decode(" not in forward
    assert "for chunk_start in range(0, seq_len, 32)" in attention
    assert "previous_count = min(block_start, c.sliding_window)" in attention
    assert "current_local = ttnn.typecast(current_local, previous_local.dtype)" in attention
    assert "ttnn.concat([previous_local, current_local], dim=2)" in attention
    assert "local_fill_rows = _round_up(valid_seq_len, c.page_size)" in attention
    assert "_streaming_fill_page_aligned(self.cache.local, local_fill, block_start)" in attention
    assert "_streaming_raw_plan(input_ids, position_ids, block_start, valid_seq_len)" in attention
    assert "valid_seq_len >= self.kind.compress_ratio" in attention
    assert "self._streaming_fill_page_aligned(self.cache.compressed, compressed, entry_start)" in attention
    assert "self._streaming_fill_page_aligned(self.cache.indexer, index_entries, entry_start)" in attention
    assert "torch.arange(block_start - 4, block_start" in boundary
    assert "current = ttnn.typecast(current, previous.dtype)" in boundary
    assert "block_start // self.kind.compress_ratio" in boundary


def test_streaming_cache_fill_splits_physical_ring_wraps() -> None:
    assert _contiguous_page_runs(()) == ()
    assert _contiguous_page_runs((0, 1, 2, 3)) == ((0, 4),)
    assert _contiguous_page_runs((3, 4, 0, 1)) == ((0, 2), (2, 4))
    assert _contiguous_page_runs((4, 0, 1, 2)) == ((0, 1), (1, 4))
    assert _contiguous_page_runs((2, 1, 0, 4)) == ((0, 1), (1, 2), (2, 3), (3, 4))


def test_moe_preserves_indexed_top6_active_expert_execution() -> None:
    source = inspect.getsource(MultichipDeepSeekSparseMoE.forward)
    calls = _calls(MultichipDeepSeekSparseMoE.forward)
    assert "self._sparse_projection" in calls
    assert "self.top_k" in source
    assert "selected_experts" in source
    assert "indices" in source
    assert "nnz" not in source
    assert "range(self.num_experts)" not in source


def test_shared_dram_candidate_has_exact_tp_local_bank_geometry() -> None:
    configure = inspect.getsource(MultichipDeepSeekSparseMoE.configure_shared_dram_sharding)
    linear = inspect.getsource(MultichipDeepSeekSparseMoE._shared_linear)
    constructor = inspect.getsource(MultichipDecoder.__init__)
    assert '("shared_gate_up", dram_cores, 16, 1)' in configure
    assert '("shared_down", shared_down_input_cores, shared_down_block, 2)' in configure
    assert "dram_cores != 8" in configure
    assert "(k, n // dram_cores)" in configure
    assert "shape=(32, k // input_cores)" in configure
    assert "MatmulMultiCoreReuseMultiCastDRAMShardedProgramConfig" in configure
    assert "self._shared_interleaved_weights[attribute] = weight" in configure
    assert "L1_WIDTH_SHARDED_MEMORY_CONFIG" in linear
    assert "sharded_to_interleaved" in linear
    assert "not self.use_shared_dram_sharding" in linear
    assert "self._shared_interleaved_weights.get" in linear
    assert '"grouped_o_a_split_shared_dram"' in constructor


def test_shared_dram_winner_is_decode_only_and_prefill_keeps_the_baseline() -> None:
    source = inspect.getsource(MultichipDecoder._moe_forward)
    assert "x.shape[2] == 1" in source
    assert "super()._moe_forward(x, input_ids)" in source
    assert "finally:" in source
    assert "self.moe.use_shared_dram_sharding = False" in source


def test_grouped_o_a_candidate_splits_exact_rank_local_pairs() -> None:
    configure = inspect.getsource(MultichipDecoder._configure_grouped_o_a_split)
    project = inspect.getsource(MultichipDecoder._grouped_output_projection)
    assert "wo_a[local_group::2]" in configure
    assert "shard_dim=1" in configure
    assert "weight.shape[-1] // dram_cores" in configure
    assert "shape=(32, self.config.grouped_attention_width // dram_cores)" in configure
    assert 'os.environ.get("DSV4_GROUPED_O_A_BLOCK", "16")' in configure
    assert "per_core_N=1" in configure
    assert "if self._grouped_o_a_split_weights:" in project
    assert "local_group * heads_per_group" in project
    assert "zip(group_inputs, self._grouped_o_a_split_weights, strict=True)" in project
    assert "ttnn.to_memory_config(weight, ttnn.DRAM_MEMORY_CONFIG)" in project
    assert "ttnn.deallocate(interleaved_weight)" in project
    assert "ttnn.concat(outputs, dim=1)" in project


def test_optimized_multichip_defaults_preserve_replicated_sparse_contract() -> None:
    upload = inspect.getsource(MultichipDecoder._upload_dense_weights)
    constructor = inspect.getsource(MultichipDecoder.__init__)
    shared = inspect.getsource(MultichipDeepSeekSparseMoE.configure_shared_dram_sharding)
    moe_forward = inspect.getsource(MultichipDecoder._moe_forward)

    assert 'os.environ.get("DSV4_MULTICHIP_ROUTER_DTYPE", "bf16")' in upload
    assert 'os.environ.get("DSV4_SHARED_DOWN_INPUT_CORES", "4")' in shared
    assert 'os.environ.get("DSV4_SHARED_DOWN_BLOCK", "4")' in shared
    assert 'os.environ.get("DSV4_RESIDUAL_LAYOUT", "replicated")' in constructor
    assert 'os.environ.get("DSV4_ATTENTION_CCL_PLACEMENT", "post_matmul_allreduce")' in constructor
    assert "self.experimental_policy_overrides" in constructor
    assert 'os.environ.get("DSV4_MULTICHIP_MOE_PROJECTION", "packed")' in inspect.getsource(
        MultichipDeepSeekSparseMoE.__init__
    )
    assert "return _all_reduce_partial(partial, persistent, ccl_dtype=self.ccl_dtype)" in moe_forward
    assert "reduce_scatter" in moe_forward


def test_measured_combined_topology_is_the_production_default() -> None:
    constructor = inspect.getsource(MultichipDecoder.__init__)
    assert '"grouped_o_a_split_shared_dram",' in constructor
    assert "os.environ.get(" in constructor
    assert '"DSV4_MULTICHIP_TOPOLOGY_EXPERIMENT"' in constructor


def test_runtime_overrides_are_device_only_and_do_not_fallback() -> None:
    strict_methods = (
        MultichipDeepSeekSparseMoE.forward,
        MultichipDecoder._grouped_output_projection,
    )
    for method in strict_methods:
        source = inspect.getsource(method)
        assert "super" not in source
        assert "OptimizedDecoder" not in source
    for method in (
        MultichipDeepSeekSparseMoE.forward,
        MultichipDecoder._attention_prefill,
        MultichipDecoder._gathered_attention,
        MultichipDecoder._grouped_output_projection,
        MultichipDecoder._indexer_topk,
        MultichipDecoder._moe_forward,
        MultichipDecoder._paged_update,
        MultichipDecoder._project_q_kv,
    ):
        source = inspect.getsource(method)
        assert "torch." not in source
        assert "from_torch" not in source
        assert "to_torch" not in source


def test_stack_feasible_cache_preserves_public_sequence_contract() -> None:
    c = DeepSeekV4FlashConfig()
    context = c.max_position_embeddings
    logical_pages = context // c.page_size
    sliding = multichip_cache_shapes(c, 0, context)
    csa = multichip_cache_shapes(c, 2, context)
    hca = multichip_cache_shapes(c, 3, context)
    assert sliding == {
        "local": (5, logical_pages, 512),
        "compressed": None,
        "compressor": None,
        "indexer": None,
    }
    assert csa == {
        "local": (5, logical_pages, 512),
        "compressed": (8192, 8192, 512),
        "compressor": (2, logical_pages, 2560),
        "indexer": (8193, 8193, 128),
    }
    assert hca == {
        "local": (5, logical_pages, 512),
        "compressed": (256, 256, 512),
        "compressor": (5, logical_pages, 1024),
        "indexer": None,
    }
    # Cache tensor payload plus all device page-table/row-LUT tensors stays
    # well below 32 GiB for the complete 43-layer schedule.
    assert multichip_cache_bytes(c, 0, context) == 4_412_416
    assert multichip_cache_bytes(c, 2, context) == 189_336_992
    assert multichip_cache_bytes(c, 3, context) == 13_402_112
    assert multichip_stack_cache_bytes(c, context) == 4_252_943_904
    assert multichip_stack_cache_bytes(c, context) < 32 * 1024**3

    # Identity and reverse logical page tables retain their exact cyclic order
    # without imposing a sequence-alignment restriction.
    assert _cyclic_permutation(tuple(range(8)), logical_pages=8, physical_pages=5) == (0, 1, 2, 3, 4)
    assert _cyclic_permutation(tuple(reversed(range(8))), logical_pages=8, physical_pages=5) == (2, 1, 0, 4, 3)
    for method_name in ("_page_tensor", "prepare_prefill", "capture_decode_trace"):
        assert method_name not in MultichipDecoder.__dict__
    assert "cyclic=True" in inspect.getsource(MultichipDecoder._allocate_cache)
    update_source = inspect.getsource(MultichipDecoder._paged_update)
    assert "cache_position_modulo=cache.rows" in update_source
    assert "cache.rows >= logical_rows" in update_source
    source = inspect.getsource(MultichipDecoder._grouped_output_projection)
    assert "% 32" not in source
    assert "seq_len %" not in source


def test_real_gate_adapter_cannot_select_a_single_chip_decoder() -> None:
    runner = __import__(
        "models.autoports.deepseek_ai_deepseek_v4_flash_0731.tests.run_multichip_decoder_gate",
        fromlist=["main"],
    )
    source = inspect.getsource(runner.main)
    fabric = inspect.getsource(runner._configure_quietbox_fabric)
    assert "class EvidenceMultichipDecoder(MultichipDecoder)" in source
    assert "decoder_class = EvidenceMultichipDecoder" in source
    assert "run_real_layer_gate.FunctionalDecoder = decoder_class" in source
    assert "assert run_real_layer_gate.FunctionalDecoder is EvidenceMultichipDecoder" in source
    assert "create_submesh" not in source
    assert "FabricConfig.FABRIC_1D_RING" in fabric
    assert "FabricReliabilityMode.RELAXED_INIT" in fabric
    assert "8 * 1024" in fabric
    assert "ttnn.CONFIG.throw_exception_on_fallback = True" in source


def test_real_gate_records_effective_cache_and_enforces_rank_trace_contracts() -> None:
    runner = __import__(
        "models.autoports.deepseek_ai_deepseek_v4_flash_0731.tests.run_multichip_decoder_gate",
        fromlist=["main"],
    )
    cache = SimpleNamespace(host_page_table=(2, 1, 0, 4, 3, 2, 1, 0), rows=160, width=512)
    record = runner._host_table_record(cache)
    assert record["logical_pages"] == 8
    assert record["physical_pages"] == 5
    assert record["cyclic"] is True
    assert record["first_pages"] == [2, 1, 0, 4, 3, 2, 1, 0]
    assert len(record["sha256"]) == 64

    source = inspect.getsource(runner.main)
    assert 'metrics["effective_multichip_cache"]' in source
    assert 'metrics["rank_replication_evidence"]' in source
    assert 'metrics.get("traced_decode_deterministic", False)' in source
    assert "a replicated tensor differed across TP ranks" in source
    assert "a replicated tensor contained a non-finite value" in source
    assert "advancing decode reused a physical cache slot" in source


def test_real_gate_adapters_support_model_local_direct_output_capture() -> None:
    optimized_runner = __import__(
        "models.autoports.deepseek_ai_deepseek_v4_flash_0731.tests.run_optimized_decoder_gate",
        fromlist=["main"],
    )
    multichip_runner = __import__(
        "models.autoports.deepseek_ai_deepseek_v4_flash_0731.tests.run_multichip_decoder_gate",
        fromlist=["main"],
    )
    capture = __import__(
        "models.autoports.deepseek_ai_deepseek_v4_flash_0731.tests.direct_output_capture",
        fromlist=["DirectOutputRecorder"],
    )
    optimized_source = inspect.getsource(optimized_runner.main)
    multichip_source = inspect.getsource(multichip_runner.main)
    capture_source = inspect.getsource(capture)
    single_mesh_source = inspect.getsource(optimized_runner._SingleChipMeshProxy)
    assert 'pop_direct_output_args(sys.argv, default_label="optimized")' in optimized_source
    assert 'pop_direct_output_args(sys.argv, default_label="multichip")' in multichip_source
    assert "original_open(mesh_shape=ttnn.MeshShape(1, 1)" in optimized_source
    assert "return self.mesh" in single_mesh_source
    assert "recorder.wrap_decoder_class" in optimized_source
    assert "recorder.wrap_decoder_class" in multichip_source
    assert "finish_successful_capture(recorder" in optimized_source
    assert "finish_successful_capture(recorder" in multichip_source
    assert "--direct-output-capture" in capture_source
    assert "--direct-output-compare" in capture_source
    assert "compare_capture_bundles" in capture_source


def test_attention_column_then_row_parallel_algebra() -> None:
    torch.manual_seed(7)
    x = torch.randn(3, 16)
    q_b = torch.randn(16, 32)
    o_b = torch.randn(32, 16)
    expected = (x @ q_b) @ o_b
    partials = []
    for rank in range(TP_DEGREE):
        q_local = q_b.chunk(TP_DEGREE, dim=-1)[rank]
        o_local = o_b.chunk(TP_DEGREE, dim=-2)[rank]
        partials.append((x @ q_local) @ o_local)
    torch.testing.assert_close(sum(partials), expected)


def test_active_expert_inner_parallel_algebra() -> None:
    torch.manual_seed(11)
    experts, top_k, hidden, intermediate = 8, 3, 16, 12
    x = torch.randn(hidden)
    selected = torch.tensor([1, 5, 7])
    routing = torch.softmax(torch.randn(top_k), dim=0)
    w1 = torch.randn(experts, hidden, intermediate)
    w3 = torch.randn(experts, hidden, intermediate)
    w2 = torch.randn(experts, intermediate, hidden)

    dense = torch.zeros(hidden)
    for slot, expert in enumerate(selected):
        gate = torch.nn.functional.silu(x @ w1[expert])
        dense += routing[slot] * ((gate * (x @ w3[expert])) @ w2[expert])

    partials = []
    for rank in range(TP_DEGREE):
        local = torch.zeros(hidden)
        for slot, expert in enumerate(selected):
            gate = torch.nn.functional.silu(x @ w1[expert].chunk(TP_DEGREE, dim=-1)[rank])
            up = x @ w3[expert].chunk(TP_DEGREE, dim=-1)[rank]
            down = w2[expert].chunk(TP_DEGREE, dim=-2)[rank]
            local += routing[slot] * ((gate * up) @ down)
        partials.append(local)
    torch.testing.assert_close(sum(partials), dense, rtol=1e-5, atol=1e-5)
