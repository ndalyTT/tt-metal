"""Static and host-side gates for the graph-fused decoder path."""

from __future__ import annotations

import ast
import inspect
import textwrap

from models.autoports.deepseek_ai_deepseek_v4_flash_0731.tt.functional_decoder import FunctionalDecoder
from models.autoports.deepseek_ai_deepseek_v4_flash_0731.tt.fused_decoder import FusedDecoder, FusedDeepSeekSparseMoE
from models.autoports.deepseek_ai_deepseek_v4_flash_0731.tt.sparse_moe import DeepSeekSparseMoE


def test_fused_decoder_is_a_distinct_runtime_class() -> None:
    assert FusedDecoder is not FunctionalDecoder
    assert FusedDecoder.__module__.endswith(".fused_decoder")
    assert FusedDecoder._page_tensor.__module__.endswith(".fused_decoder")
    assert FusedDecoder._allocate_cache.__module__.endswith(".fused_decoder")
    assert FusedDecoder._cache_rows.__module__.endswith(".fused_decoder")
    assert FusedDecoder._gathered_attention.__module__.endswith(".fused_decoder")
    assert FusedDecoder._rope.__module__.endswith(".fused_decoder")
    assert FusedDecoder._hc_pre.__module__.endswith(".fused_decoder")
    assert FusedDecoder._hc_post.__module__.endswith(".fused_decoder")
    assert FusedDecoder._compress_prefill.__module__.endswith(".fused_decoder")
    assert FusedDecoder._fill_raw_prefill_state.__module__.endswith(".fused_decoder")
    assert FusedDecoder._project_q_kv.__module__.endswith(".fused_decoder")
    assert FusedDecoder._update_compressor_decode.__module__.endswith(".fused_decoder")
    assert FusedDecoder._attention_prefill.__module__.endswith(".fused_decoder")
    assert FusedDecoder._attention_decode.__module__.endswith(".fused_decoder")


def test_fused_cache_path_uses_lossless_lut_gather_without_fallback() -> None:
    source = inspect.getsource(FusedDecoder._cache_rows)
    tree = ast.parse(textwrap.dedent(source))
    calls = {ast.unparse(node.func) for node in ast.walk(tree) if isinstance(node, ast.Call)}
    assert "ttnn.gather" in calls
    assert "ttnn.embedding" in calls
    assert "super" not in calls


def test_fused_row_lut_has_exact_device_mapping_for_full_context() -> None:
    source = inspect.getsource(FusedDecoder._cache_rows)
    assert "MAX_ROW_LUT_GATHER_ROWS" in source
    assert "cache.page_table" in source
    assert "ttnn.div" in source
    assert "ttnn.remainder" in source
    assert "super" not in source


def test_fused_compressor_histories_share_paged_tensors() -> None:
    allocate = inspect.getsource(FusedDecoder._allocate_cache)
    fill = inspect.getsource(FusedDecoder._fill_raw_prefill_state)
    update = inspect.getsource(FusedDecoder._update_compressor_decode)
    assert "compressor,\n                compressor" in allocate
    assert allocate.count("compressor,") >= 6
    assert "fill(kv_cache, packed)" in fill
    assert "fill(score_cache" not in fill
    assert "_fused_prefill_history_pending" in fill
    assert "_fused_decode_history_pending" in update
    assert update.count("self._cache_rows") == 1


def test_fused_decode_uses_dedicated_sink_aware_sdpa() -> None:
    source = inspect.getsource(FusedDecoder._gathered_attention)
    assert "ttnn.transformer.scaled_dot_product_attention" in source
    assert "attention_sink=self.attention_sink" in source
    assert "if q_len == 1" in source
    assert "FunctionalDecoder" not in source


def test_fused_rope_uses_dedicated_kernel() -> None:
    source = inspect.getsource(FusedDecoder._rope)
    assert "ttnn.experimental.rotary_embedding_llama" in source
    assert "ttnn.matmul" not in source
    assert "is_decode_mode=False" in source


def test_fused_mhc_folds_linear_scale_bias_and_residual_ops() -> None:
    pre = inspect.getsource(FusedDecoder._hc_pre)
    post = inspect.getsource(FusedDecoder._hc_post)
    upload = inspect.getsource(FusedDecoder._upload_dense_weights)
    assert "fold_hc_scale" in upload
    assert "bias=base" in pre
    assert "ttnn.addcmul" not in pre
    assert pre.count("input_tensor_a_activations=[ttnn.UnaryOpType.SIGMOID]") == 2
    assert "ttnn.sigmoid" not in pre
    assert "ttnn.mul(streams_fp32" in pre
    assert "transpose_a=True" in post
    assert "ttnn.permute" not in post
    assert "return ttnn.addcmul" in post


def test_fused_moe_packs_routed_and_shared_gate_up() -> None:
    init = inspect.getsource(FusedDeepSeekSparseMoE.__init__)
    forward = inspect.getsource(FusedDeepSeekSparseMoE.forward)
    swiglu = inspect.getsource(FusedDeepSeekSparseMoE._swiglu)
    build = inspect.getsource(FusedDecoder._build_moe)
    assert "self.routed_gate_up" in init
    assert "self.shared_gate_up" in init
    assert "torch.cat([expert_w1, expert_w3], dim=1)" in init
    assert "torch.cat([shared_w1, shared_w3], dim=0)" in init
    assert forward.count("ttnn.sparse_matmul") == 2
    assert "self.routed_gate_up" in forward
    assert "ttnn.mul(routed" not in forward
    assert "ttnn.matmul" in forward
    assert forward.count("ttnn.linear") == 2
    assert "input_tensor_a_activations=[ttnn.UnaryOpType.SILU]" in swiglu
    assert "ttnn.silu" not in swiglu
    assert "FusedDeepSeekSparseMoE" in build


def test_fused_prefill_reuses_compressor_projections() -> None:
    compress = inspect.getsource(FusedDecoder._compress_prefill)
    fill = inspect.getsource(FusedDecoder._fill_raw_prefill_state)
    assert "_fused_prefill_projections" in compress
    assert "cache.pop" in fill
    assert "Prompts shorter than the compressor ratio" in fill


def test_fused_attention_packs_shared_lhs_projections() -> None:
    upload = inspect.getsource(FusedDecoder._upload_dense_weights)
    project = inspect.getsource(FusedDecoder._project_q_kv)
    decode_compressor = inspect.getsource(FusedDecoder._update_compressor_decode)
    assert "ttnn.concat(projections, dim=-1)" in upload
    assert "ttnn.deallocate(projection)" in upload
    assert "self.index_weight" in upload
    assert "self._packed_qr_projection" in upload
    assert "ttnn.linear(x, self._packed_attention_projection)" in project
    assert "_fused_attention_projections" in decode_compressor
    assert "ttnn.linear(x, kv_weight)" not in decode_compressor


def test_fused_csa_consumes_packed_query_and_index_projections() -> None:
    upload = inspect.getsource(FusedDecoder._upload_dense_weights)
    prefill = inspect.getsource(FusedDecoder._attention_prefill)
    decode = inspect.getsource(FusedDecoder._attention_decode)
    assert "index_scale" in upload
    for source in (prefill, decode):
        assert "_fused_index_q_projection" in source
        assert "_fused_index_weight_projection" in source
        assert "index_head_dim**-0.5" not in source
        assert "ttnn.linear(qr, self.index_q)" not in source
        assert "ttnn.linear(x, self.index_weight)" not in source


def test_fused_module_has_no_runtime_host_fallback_calls() -> None:
    def methods_for(cls: type) -> dict[str, ast.FunctionDef | ast.AsyncFunctionDef]:
        tree = ast.parse(inspect.getsource(cls))
        return {
            node.name: node for node in tree.body[0].body if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
        }

    # Public orchestration is inherited, while every graph-critical fused
    # override wins exactly as Python method dispatch does at runtime.
    decoder_methods = {**methods_for(FunctionalDecoder), **methods_for(FusedDecoder)}
    moe_methods = {**methods_for(DeepSeekSparseMoE), **methods_for(FusedDeepSeekSparseMoE)}
    reachable: set[tuple[str, str]] = {
        ("decoder", "prefill_forward"),
        ("decoder", "decode_forward"),
    }
    pending = list(reachable)
    while pending:
        owner, name = pending.pop()
        methods = decoder_methods if owner == "decoder" else moe_methods
        method = methods[name]
        for call in (node for node in ast.walk(method) if isinstance(node, ast.Call)):
            target: tuple[str, str] | None = None
            if isinstance(call.func, ast.Attribute) and isinstance(call.func.value, ast.Name):
                if call.func.value.id == "self" and call.func.attr in methods:
                    target = (owner, call.func.attr)
            elif (
                owner == "decoder"
                and isinstance(call.func, ast.Attribute)
                and call.func.attr == "forward"
                and isinstance(call.func.value, ast.Attribute)
                and isinstance(call.func.value.value, ast.Name)
                and call.func.value.value.id == "self"
                and call.func.value.attr == "moe"
            ):
                target = ("moe", "forward")
            if target is not None and target not in reachable:
                reachable.add(target)
                pending.append(target)

    forbidden = []
    for owner, name in sorted(reachable):
        methods = decoder_methods if owner == "decoder" else moe_methods
        for node in ast.walk(methods[name]):
            if not isinstance(node, ast.Call):
                continue
            rendered = ast.unparse(node.func)
            if rendered.startswith("torch.") or rendered in {
                "ttnn.from_torch",
                "ttnn.to_torch",
                "ttnn.as_tensor",
            }:
                forbidden.append(f"{owner}.{name}: {rendered}")

    assert forbidden == []
    assert FusedDecoder._cache_rows.__module__.endswith(".fused_decoder")
    assert FusedDeepSeekSparseMoE.forward.__module__.endswith(".fused_decoder")
