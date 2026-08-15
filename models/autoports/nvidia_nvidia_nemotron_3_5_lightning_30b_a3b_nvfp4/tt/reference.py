# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""CPU HF reference for a single NemotronH decoder block.

Runs the installed ``transformers`` NemotronHBlock in float32 (same weight
values as the TTNN path, higher-precision math) as the PCC oracle for prefill
and stepwise decode.
"""

import torch
from transformers.cache_utils import DynamicCache
from transformers.models.nemotron_h.modeling_nemotron_h import NemotronHBlock


def build_reference_block(config, layer_idx, state_dict):
    config = type(config).from_dict(config.to_dict())
    config.use_mamba_kernels = False
    config._attn_implementation = "eager"
    block = NemotronHBlock(config, layer_idx)
    block = block.float().eval()
    load_sd = {k: v.float() for k, v in state_dict.items()}
    missing, unexpected = block.load_state_dict(load_sd, strict=False)
    # e_score_correction_bias is a registered buffer: load_state_dict handles it.
    assert not missing, missing
    assert not unexpected, unexpected
    return block


def _causal_mask(seq_len, past_len=0, dtype=torch.float32):
    mask = torch.full((seq_len, past_len + seq_len), torch.finfo(dtype).min, dtype=dtype)
    mask = torch.triu(mask, diagonal=past_len + 1)
    return mask[None, None, :, :]


@torch.no_grad()
def reference_prefill(block, hidden_states, cache=None):
    """Full-sequence prefill. hidden_states: (batch, seq, hidden) float32."""
    kwargs = {}
    if block.block_type == "attention":
        kwargs["attention_mask"] = _causal_mask(hidden_states.shape[1])
    if cache is None:
        cache = DynamicCache(config=block.config)
    out = block(hidden_states, past_key_values=cache, use_cache=True, **kwargs)
    return out, cache


@torch.no_grad()
def reference_decode_step(block, hidden_states, cache):
    """Single decode step with existing cache. hidden_states: (batch, 1, hidden)."""
    return block(hidden_states, past_key_values=cache, use_cache=True)
