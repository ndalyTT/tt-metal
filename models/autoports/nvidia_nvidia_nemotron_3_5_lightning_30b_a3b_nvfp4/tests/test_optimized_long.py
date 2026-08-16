# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""Long-context validation of the optimized decoder at the advertised context
(1,048,576 tokens), gated behind NEMOTRON_LONG_TESTS=1.

The optimized attention layer switches the paged KV cache from bf16 to
BFP8, which halves cache DRAM but adds block-float quantization on top of the
flash-decode rescale path, so the advertised-context claims are re-proven
against the optimized implementation:

- decode at the last advertised position 1,048,575 over a fully populated 1M
  BFP8 paged cache (clustered KV, distinct per-head noise);
- a 511-token continuation chunk (non-block-aligned) at 512-aligned
  chunk_start 1,048,064 via chunked SDPA;
- mamba: the optimized transposed group-width SSM state carried across a
  4 x 32K = 131,072-token chunked prefill (state-carry contract; the SSD math
  is position-independent beyond the carried state, and the functional stage
  proved the same algorithm at the full 1M).
"""

import os

import pytest
import torch
from transformers.cache_utils import DynamicCache

import ttnn
from models.autoports.nvidia_nvidia_nemotron_3_5_lightning_30b_a3b_nvfp4.tests.utils import (
    PCC_BAR,
    from_tt,
    load_config,
    load_state_dict,
    make_page_table,
    rand_hidden,
    to_tt,
)
from models.autoports.nvidia_nvidia_nemotron_3_5_lightning_30b_a3b_nvfp4.tt.functional_decoder import PagedCacheConfig
from models.autoports.nvidia_nvidia_nemotron_3_5_lightning_30b_a3b_nvfp4.tt.long_reference import (
    attention_rows,
    mamba_mixer_chunked,
)
from models.autoports.nvidia_nvidia_nemotron_3_5_lightning_30b_a3b_nvfp4.tt.optimized_decoder import OptimizedDecoder
from models.autoports.nvidia_nvidia_nemotron_3_5_lightning_30b_a3b_nvfp4.tt.reference import (
    build_reference_block,
    reference_decode_step,
)
from models.common.utility_functions import comp_pcc

pytestmark = pytest.mark.skipif(
    not os.getenv("NEMOTRON_LONG_TESTS"), reason="set NEMOTRON_LONG_TESTS=1 for long-context tests"
)

BLOCK = 64
ADVERTISED = 1_048_576
CHUNK = 32_768


@pytest.fixture(scope="module")
def mesh():
    device = ttnn.open_mesh_device(ttnn.MeshShape(1, 1), trace_region_size=0)
    yield device
    ttnn.close_mesh_device(device)


@pytest.fixture(scope="module")
def cfg():
    return load_config()


def _rms(cfg, sd, x):
    xf = x.float()
    var = xf.pow(2).mean(-1, keepdim=True)
    return sd["norm.weight"].float() * xf * torch.rsqrt(var + cfg.layer_norm_epsilon)


def _inject_kv(mesh, dec, pt_torch, k_all, v_all, seg=65536):
    """Fill the paged cache with given K/V, cast to the cache dtype (BFP8)."""
    S = k_all.shape[1]
    cache_dtype = dec.mixer.k_cache.dtype
    for s0 in range(0, S, seg):
        s1 = min(s0 + seg, S)
        blk0, blk1 = s0 // BLOCK, -(-s1 // BLOCK)
        pt_slice = to_tt(mesh, pt_torch[:, blk0:blk1], ttnn.int32, ttnn.ROW_MAJOR_LAYOUT)
        for cache, src in ((dec.mixer.k_cache, k_all), (dec.mixer.v_cache, v_all)):
            t = to_tt(mesh, src[:, s0:s1].unsqueeze(0).contiguous(), cache_dtype)
            ttnn.experimental.paged_fill_cache(cache, t, pt_slice, batch_idx=0)


def test_attention_advertised_1m_decode_and_offset_chunk_bfp8_cache(mesh, cfg):
    """Optimized decoder (BFP8 paged cache): continuation chunk at 1,048,064
    and decode at the last advertised position 1,048,575."""
    torch.manual_seed(14)
    sd = load_state_dict("attention", real_weights=False)
    ctx = ADVERTISED
    blocks = ctx // BLOCK  # 16384
    dec = OptimizedDecoder.from_state_dict(
        sd,
        hf_config=cfg,
        layer_idx=5,
        mesh_device=mesh,
        max_batch_size=1,
        max_seq_len=CHUNK,
        paged_config=PagedCacheConfig(BLOCK, blocks),
    )
    pt_torch = make_page_table(1, blocks, blocks, seed=14)
    pt = to_tt(mesh, pt_torch, ttnn.int32, ttnn.ROW_MAJOR_LAYOUT)

    # Clustered synthetic KV (see test_long_context.py for the rationale);
    # the reference uses the BFP8-quantized values actually stored on device
    # is impractical, so the fp32 reference uses the bf16-rounded KV and the
    # PCC absorbs the BFP8 cache quantization - that is the quantity being
    # validated here.
    S0 = ctx - 8 * BLOCK  # 1,048,064
    gen = torch.Generator().manual_seed(140)
    ncl = 64
    kbase = torch.randn(ncl, cfg.head_dim, generator=gen) * 0.5
    vbase = torch.randn(ncl, cfg.head_dim, generator=gen) * 0.5
    cid = torch.randint(0, ncl, (S0,), generator=gen)
    nkv = cfg.num_key_value_heads
    k_all = (
        (kbase[cid].unsqueeze(0) + 0.05 * torch.randn(nkv, S0, cfg.head_dim, generator=gen)).to(torch.bfloat16).float()
    )
    v_all = (
        (vbase[cid].unsqueeze(0) + 0.05 * torch.randn(nkv, S0, cfg.head_dim, generator=gen)).to(torch.bfloat16).float()
    )
    _inject_kv(mesh, dec, pt_torch, k_all, v_all)
    print("[1M bfp8 cache injected]", flush=True)

    ref = build_reference_block(cfg, 5, sd)
    cache = DynamicCache(config=ref.config)
    cache.update(k_all.unsqueeze(0), v_all.unsqueeze(0), 5)

    S_chunk = 8 * BLOCK - 1  # 511 tokens, non-block-aligned
    xc = rand_hidden(1, S_chunk, cfg.hidden_size)
    out_c = from_tt(
        dec.prefill_forward(to_tt(mesh, xc.reshape(1, 1, S_chunk, -1)), page_table=pt, chunk_start_idx=S0)
    ).reshape(1, S_chunk, -1)
    xn = _rms(cfg, sd, xc)
    rows = list(range(0, S_chunk, 7)) + [S_chunk - 1]
    ref_rows = xc[0, rows] + attention_rows(sd, cfg, xn, rows, kv_prefix=(k_all, v_all))
    passing, pcc = comp_pcc(ref_rows, out_c[0, rows], PCC_BAR)
    print(f"[optimized continuation chunk @ {S0}] pcc={pcc}", flush=True)
    assert passing, pcc

    kc = (xn[0].float() @ sd["mixer.k_proj.weight"].float().T).reshape(1, S_chunk, 2, -1).transpose(1, 2)
    vc = (xn[0].float() @ sd["mixer.v_proj.weight"].float().T).reshape(1, S_chunk, 2, -1).transpose(1, 2)
    cache.update(kc, vc, 5)

    cur = torch.tensor([S0 + S_chunk], dtype=torch.int32)  # 1,048,575
    xd = rand_hidden(1, 1, cfg.hidden_size)
    ref_d = reference_decode_step(ref, xd, cache)
    od = dec.decode_forward(
        to_tt(mesh, xd.reshape(1, 1, 1, -1)),
        cur_pos_tensor=to_tt(mesh, cur, ttnn.int32, ttnn.ROW_MAJOR_LAYOUT),
        page_table=pt,
    )
    passing, pcc = comp_pcc(ref_d, from_tt(od).reshape(1, 1, -1), PCC_BAR)
    print(f"[optimized 1M decode @ {int(cur[0])}] pcc={pcc}", flush=True)
    assert passing, pcc


def test_attention_one_shot_32k(mesh, cfg):
    """Optimized attention: one-shot 32K prefill (context-contract row) with
    exact sampled-row references."""
    torch.manual_seed(13)
    sd = load_state_dict("attention", real_weights=False)
    S = CHUNK
    blocks = S // BLOCK
    dec = OptimizedDecoder.from_state_dict(
        sd,
        hf_config=cfg,
        layer_idx=5,
        mesh_device=mesh,
        max_batch_size=1,
        max_seq_len=S,
        paged_config=PagedCacheConfig(BLOCK, blocks + 4),
    )
    pt_torch = make_page_table(1, blocks, blocks + 4, seed=13)
    pt = to_tt(mesh, pt_torch, ttnn.int32, ttnn.ROW_MAJOR_LAYOUT)
    x = rand_hidden(1, S, cfg.hidden_size)
    out = from_tt(dec.prefill_forward(to_tt(mesh, x.reshape(1, 1, S, -1)), page_table=pt)).reshape(1, S, -1)
    xn = _rms(cfg, sd, x)
    rows = list(range(0, S, 261)) + [S - 1]
    ref_rows = x[0, rows] + attention_rows(sd, cfg, xn, rows)
    passing, pcc = comp_pcc(ref_rows, out[0, rows], PCC_BAR)
    print(f"[optimized attention one-shot 32k] pcc={pcc}", flush=True)
    assert passing, pcc


def test_mamba_128k_chunked_state_carry(mesh, cfg):
    """Optimized mamba (transposed group-width SSM state): 4 x 32K chunked
    prefill with device-side state carry, each chunk PCC-checked against the
    linear-memory fp32 reference."""
    torch.manual_seed(11)
    sd = load_state_dict("mamba", real_weights=False)
    dec = OptimizedDecoder.from_state_dict(
        sd,
        hf_config=cfg,
        layer_idx=0,
        mesh_device=mesh,
        max_batch_size=1,
        max_seq_len=CHUNK,
        paged_config=PagedCacheConfig(BLOCK, 8),
    )
    gen = torch.Generator().manual_seed(11)
    state, tail = None, None
    n_chunks = 4  # 131,072 tokens
    for ci in range(n_chunks):
        x = rand_hidden(1, CHUNK, cfg.hidden_size, gen=gen)
        out = from_tt(dec.prefill_forward(to_tt(mesh, x.reshape(1, 1, CHUNK, -1)), chunk_start_idx=ci * CHUNK)).reshape(
            1, CHUNK, -1
        )
        ref_mix, state, tail = mamba_mixer_chunked(sd, cfg, _rms(cfg, sd, x), initial_ssm=state, conv_tail=tail)
        ref = x + ref_mix
        # 0.98 synthetic-weight diagnostic bar for mamba (BFP4 projection
        # weights; real-checkpoint acceptance is 0.995 in the main suite - see
        # SYNTH_BAR in test_optimized_decoder.py). This test's target is the
        # state-carry contract; a carry bug collapses PCC far below 0.9.
        passing, pcc = comp_pcc(ref, out, 0.98)
        print(f"[optimized mamba chunk {ci} @ {ci * CHUNK}] pcc={pcc}", flush=True)
        assert passing, f"chunk {ci} pcc={pcc}"
