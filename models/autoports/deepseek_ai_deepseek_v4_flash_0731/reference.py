"""Torch reference adapter for the repository's DeepSeek-V4 decoder.

The official checkpoint uses the lightweight ``inference/model.py`` names while
the repository reference follows Hugging Face naming and packs routed experts.
This module is the explicit, tested bridge between those two representations.
It is used only at setup/test boundaries; no TTNN runtime path imports it.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping

import torch
from transformers import DynamicCache

from models.demos.deepseek_v3_d_p.reference.deepseek_v4.configuration_deepseek_v4 import DeepseekV4Config
from models.demos.deepseek_v3_d_p.reference.deepseek_v4.modeling_deepseek_v4 import (
    DeepseekV4DecoderLayer,
    DeepseekV4RotaryEmbedding,
)

from .config import AttentionKind, DeepSeekV4FlashConfig, RouterKind


def make_reference_config(config: DeepSeekV4FlashConfig | None = None) -> DeepseekV4Config:
    """Construct the exact 43-layer HF-compatible capability schedule."""

    config = DeepSeekV4FlashConfig() if config is None else config
    config.validate()
    layer_types = []
    mlp_layer_types = []
    for layer_idx in range(config.num_hidden_layers):
        kind = config.layer_kind(layer_idx)
        layer_types.append(
            "sliding_attention"
            if kind.attention is AttentionKind.SLIDING
            else "compressed_sparse_attention"
            if kind.attention is AttentionKind.CSA
            else "heavily_compressed_attention"
        )
        mlp_layer_types.append("hash_moe" if kind.router is RouterKind.HASH else "moe")
    return DeepseekV4Config(
        architectures=list(config.architectures),
        vocab_size=config.vocab_size,
        hidden_size=config.hidden_size,
        moe_intermediate_size=config.moe_intermediate_size,
        num_hidden_layers=config.num_hidden_layers,
        num_attention_heads=config.num_attention_heads,
        num_key_value_heads=config.num_key_value_heads,
        head_dim=config.head_dim,
        q_lora_rank=config.q_lora_rank,
        num_experts_per_tok=config.num_experts_per_tok,
        n_routed_experts=config.num_experts,
        n_shared_experts=config.num_shared_experts,
        scoring_func="sqrtsoftplus",
        routed_scaling_factor=config.routed_scaling_factor,
        max_position_embeddings=config.max_position_embeddings,
        rope_theta=config.rope_theta,
        rope_scaling={
            "rope_type": "yarn",
            "factor": config.rope_factor,
            "original_max_position_embeddings": config.original_max_position_embeddings,
            "beta_fast": config.beta_fast,
            "beta_slow": config.beta_slow,
        },
        layer_types=layer_types,
        compress_rates={
            "compressed_sparse_attention": 4,
            "heavily_compressed_attention": 128,
        },
        compress_rope_theta=config.compress_rope_theta,
        hc_mult=config.hc_mult,
        hc_sinkhorn_iters=config.hc_sinkhorn_iters,
        hc_eps=config.hc_eps,
        mlp_layer_types=mlp_layer_types,
        swiglu_limit=config.swiglu_limit,
        sliding_window=config.sliding_window,
        o_groups=config.o_groups,
        o_lora_rank=config.o_lora_rank,
        index_n_heads=config.index_n_heads,
        index_head_dim=config.index_head_dim,
        index_topk=config.index_topk,
        rms_norm_eps=config.rms_norm_eps,
        attention_dropout=0.0,
        _attn_implementation="eager",
    )


def _stack_experts(
    state: Mapping[str, torch.Tensor], config: DeepSeekV4FlashConfig, layer_idx: int, projection: str
) -> torch.Tensor:
    convenience = f"expert_{projection}"
    if convenience in state:
        return state[convenience]
    prefix = f"layers.{layer_idx}.ffn.experts"
    return torch.stack([state[f"{prefix}.{expert}.{projection}.weight"] for expert in range(config.num_experts)])


def reference_state_dict(
    source: Mapping[str, torch.Tensor], config: DeepSeekV4FlashConfig, layer_idx: int
) -> dict[str, torch.Tensor]:
    """Map dequantized official source keys to one repository reference layer."""

    prefix = f"layers.{layer_idx}"

    def get(suffix: str) -> torch.Tensor:
        try:
            return source[f"{prefix}.{suffix}"]
        except KeyError as exc:
            raise KeyError(f"missing required source tensor {prefix}.{suffix}") from exc

    mapped = {
        "self_attn.sinks": get("attn.attn_sink"),
        "self_attn.q_a_proj.weight": get("attn.wq_a.weight"),
        "self_attn.q_a_norm.weight": get("attn.q_norm.weight"),
        "self_attn.q_b_proj.weight": get("attn.wq_b.weight"),
        "self_attn.kv_proj.weight": get("attn.wkv.weight"),
        "self_attn.kv_norm.weight": get("attn.kv_norm.weight"),
        "self_attn.o_a_proj.weight": get("attn.wo_a.weight"),
        "self_attn.o_b_proj.weight": get("attn.wo_b.weight"),
        "mlp.gate.weight": get("ffn.gate.weight"),
        "mlp.shared_experts.gate_proj.weight": get("ffn.shared_experts.w1.weight"),
        "mlp.shared_experts.up_proj.weight": get("ffn.shared_experts.w3.weight"),
        "mlp.shared_experts.down_proj.weight": get("ffn.shared_experts.w2.weight"),
        "input_layernorm.weight": get("attn_norm.weight"),
        "post_attention_layernorm.weight": get("ffn_norm.weight"),
        "attn_hc.fn": get("hc_attn_fn"),
        "attn_hc.base": get("hc_attn_base"),
        "attn_hc.scale": get("hc_attn_scale"),
        "ffn_hc.fn": get("hc_ffn_fn"),
        "ffn_hc.base": get("hc_ffn_base"),
        "ffn_hc.scale": get("hc_ffn_scale"),
    }
    w1 = _stack_experts(source, config, layer_idx, "w1")
    w2 = _stack_experts(source, config, layer_idx, "w2")
    w3 = _stack_experts(source, config, layer_idx, "w3")
    mapped["mlp.experts.gate_up_proj"] = torch.cat((w1, w3), dim=1)
    mapped["mlp.experts.down_proj"] = w2

    kind = config.layer_kind(layer_idx)
    if kind.router is RouterKind.HASH:
        mapped["mlp.gate.tid2eid"] = get("ffn.gate.tid2eid").long()
    else:
        mapped["mlp.gate.e_score_correction_bias"] = get("ffn.gate.bias")

    if kind.compress_ratio:
        mapped.update(
            {
                "self_attn.compressor.position_bias": get("attn.compressor.ape"),
                "self_attn.compressor.kv_proj.weight": get("attn.compressor.wkv.weight"),
                "self_attn.compressor.gate_proj.weight": get("attn.compressor.wgate.weight"),
                "self_attn.compressor.kv_norm.weight": get("attn.compressor.norm.weight"),
            }
        )
    if kind.attention is AttentionKind.CSA:
        mapped.update(
            {
                "self_attn.compressor.indexer.position_bias": get("attn.indexer.compressor.ape"),
                "self_attn.compressor.indexer.kv_proj.weight": get("attn.indexer.compressor.wkv.weight"),
                "self_attn.compressor.indexer.gate_proj.weight": get("attn.indexer.compressor.wgate.weight"),
                "self_attn.compressor.indexer.kv_norm.weight": get("attn.indexer.compressor.norm.weight"),
                "self_attn.compressor.indexer.q_b_proj.weight": get("attn.indexer.wq_b.weight"),
                "self_attn.compressor.indexer.scorer.weights_proj.weight": get("attn.indexer.weights_proj.weight"),
            }
        )
    return mapped


def sliding_causal_mask(seq_len: int, window: int, *, dtype: torch.dtype = torch.bfloat16) -> torch.Tensor:
    query = torch.arange(seq_len).reshape(-1, 1)
    key = torch.arange(seq_len).reshape(1, -1)
    valid = (key <= query) & (key >= query - window + 1)
    return torch.zeros((1, 1, seq_len, seq_len), dtype=dtype).masked_fill(~valid, float("-inf"))


@dataclass
class ReferenceDecoder:
    """Exact CPU decoder wrapper with stateful paged-semantics-equivalent cache calls."""

    layer: DeepseekV4DecoderLayer
    rotary: DeepseekV4RotaryEmbedding
    hf_config: DeepseekV4Config
    layer_idx: int

    @classmethod
    def from_state_dict(
        cls,
        source: Mapping[str, torch.Tensor],
        layer_idx: int,
        *,
        config: DeepSeekV4FlashConfig | None = None,
    ) -> "ReferenceDecoder":
        config = DeepSeekV4FlashConfig() if config is None else config
        hf_config = make_reference_config(config)
        with torch.device("meta"):
            layer = DeepseekV4DecoderLayer(hf_config, layer_idx)
        layer.load_state_dict(reference_state_dict(source, config, layer_idx), strict=True, assign=True)
        # RoPE frequencies are nonpersistent buffers, so strict state assignment
        # correctly has no checkpoint value with which to replace their meta
        # storage. Rehydrate only these tiny derived modules on CPU.
        compressor = layer.self_attn.compressor
        if compressor is not None:
            compressor.rotary_emb = DeepseekV4RotaryEmbedding(hf_config)
            if hasattr(compressor, "indexer"):
                compressor.indexer.rotary_emb = DeepseekV4RotaryEmbedding(hf_config)
        layer.eval()
        rotary = DeepseekV4RotaryEmbedding(hf_config).eval()
        return cls(layer, rotary, hf_config, layer_idx)

    def _position_embeddings(
        self, hidden_streams: torch.Tensor, position_ids: torch.Tensor
    ) -> dict[str, tuple[torch.Tensor, torch.Tensor]]:
        sample = hidden_streams[:, :, 0, :]
        return {
            "main": self.rotary(sample, position_ids=position_ids, layer_type="main"),
            "compress": self.rotary(sample, position_ids=position_ids, layer_type="compress"),
        }

    @torch.no_grad()
    def prefill_forward(
        self,
        hidden_streams: torch.Tensor,
        input_ids: torch.Tensor,
        *,
        cache: DynamicCache | None = None,
    ) -> tuple[torch.Tensor, DynamicCache | None]:
        batch_size = hidden_streams.shape[0]
        seq_len = hidden_streams.shape[1]
        position_ids = torch.arange(seq_len, dtype=torch.long).reshape(1, -1).expand(batch_size, -1)
        mask = sliding_causal_mask(seq_len, self.hf_config.sliding_window).expand(batch_size, -1, -1, -1)
        output = self.layer(
            hidden_streams,
            input_ids=input_ids.reshape(batch_size, seq_len),
            position_embeddings=self._position_embeddings(hidden_streams, position_ids),
            position_ids=position_ids,
            attention_mask=mask,
            past_key_values=cache,
        )
        return output, cache

    @torch.no_grad()
    def decode_forward(
        self,
        hidden_streams: torch.Tensor,
        input_ids: torch.Tensor,
        current_pos: int,
        cache: DynamicCache,
    ) -> torch.Tensor:
        batch_size = hidden_streams.shape[0]
        position_ids = torch.full((batch_size, 1), current_pos, dtype=torch.long)
        local_length = min(current_pos + 1, self.hf_config.sliding_window)
        mask = torch.zeros((batch_size, 1, 1, local_length), dtype=hidden_streams.dtype)
        return self.layer(
            hidden_streams,
            input_ids=input_ids.reshape(batch_size, 1),
            position_embeddings=self._position_embeddings(hidden_streams, position_ids),
            position_ids=position_ids,
            attention_mask=mask,
            past_key_values=cache,
        )

    def new_cache(self) -> DynamicCache:
        return DynamicCache(config=self.hf_config)
