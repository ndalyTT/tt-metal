# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""Long-context validation of the multichip decoder at the advertised context
(1,048,576 tokens) on the 1x4 mesh, gated behind NEMOTRON_LONG_TESTS=1.

Tensor parallelism changes the per-device KV-cache layout (1 local KV head per
device, half the global cache bytes), so the advertised-context claims are
re-proven against the multichip implementation:

- decode at the last advertised position 1,048,575 over a fully populated 1M
  BFP8 paged cache (clustered KV, distinct per-head noise, per-device local
  KV head injection);
- a 511-token continuation chunk (non-block-aligned) at 512-aligned
  chunk_start 1,048,064 via chunked SDPA;
- attention one-shot 32K prefill (context-contract row);
- mamba: the per-device 2-group transposed group-width SSM state carried
  across a 4 x 32K = 131,072-token chunked prefill.
"""

import os

import pytest
import torch
from transformers.cache_utils import DynamicCache

import ttnn
from models.autoports.nvidia_nvidia_nemotron_3_5_lightning_30b_a3b_nvfp4.tests.utils import (
    PCC_BAR,
    load_config,
    load_state_dict,
    make_page_table,
    rand_hidden,
)
from models.autoports.nvidia_nvidia_nemotron_3_5_lightning_30b_a3b_nvfp4.tests.utils_mc import TP, from_mesh, to_mesh
from models.autoports.nvidia_nvidia_nemotron_3_5_lightning_30b_a3b_nvfp4.tt.functional_decoder import PagedCacheConfig
from models.autoports.nvidia_nvidia_nemotron_3_5_lightning_30b_a3b_nvfp4.tt.long_reference import (
    attention_rows,
    mamba_mixer_chunked,
)
from models.autoports.nvidia_nvidia_nemotron_3_5_lightning_30b_a3b_nvfp4.tt.multichip_decoder import (
    MultichipDecoder,
    get_ccl_manager,
    open_multichip_mesh,
)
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
    device = open_multichip_mesh()
    get_ccl_manager(device)
    yield device
    ttnn.close_mesh_device(device)


@pytest.fixture(scope="module")
def cfg():
    return load_config()


def _rms(cfg, sd, x):
    xf = x.float()
    var = xf.pow(2).mean(-1, keepdim=True)
    return sd["norm.weight"].float() * xf * torch.rsqrt(var + cfg.layer_norm_epsilon)


def _inject_kv_tp(mesh, dec, pt_torch, k_all, v_all, kv_g, seg=65536):
    """Fill the per-device paged caches: device d stores global KV head
    (d * kv_g) // TP, matching the wqkv sharding."""
    S = k_all.shape[1]
    cache_dtype = dec.mixer.k_cache.dtype
    for s0 in range(0, S, seg):
        s1 = min(s0 + seg, S)
        blk0, blk1 = s0 // BLOCK, -(-s1 // BLOCK)
        pt_slice = to_mesh(mesh, pt_torch[:, blk0:blk1], ttnn.int32, ttnn.ROW_MAJOR_LAYOUT)
        for cache, src in ((dec.mixer.k_cache, k_all), (dec.mixer.v_cache, v_all)):
            # (TP, 1, seg, head_dim): row d = local head of device d.
            local = torch.stack([src[(d * kv_g) // TP, s0:s1] for d in range(TP)], dim=0).unsqueeze(1).contiguous()
            t = ttnn.from_torch(
                local,
                dtype=cache_dtype,
                layout=ttnn.TILE_LAYOUT,
                device=mesh,
                mesh_mapper=ttnn.ShardTensorToMesh(mesh, dim=0),
            )
            ttnn.experimental.paged_fill_cache(cache, t, pt_slice, batch_idx=0)


def test_attention_advertised_1m_decode_and_offset_chunk_bfp8_cache(mesh, cfg):
    """Multichip decoder (per-device local KV head, BFP8 paged cache):
    continuation chunk at 1,048,064 and decode at position 1,048,575."""
    torch.manual_seed(14)
    sd = load_state_dict("attention", real_weights=False)
    ctx = ADVERTISED
    blocks = ctx // BLOCK  # 16384
    dec = MultichipDecoder.from_state_dict(
        sd,
        hf_config=cfg,
        layer_idx=5,
        mesh_device=mesh,
        max_batch_size=1,
        max_seq_len=CHUNK,
        paged_config=PagedCacheConfig(BLOCK, blocks),
    )
    pt_torch = make_page_table(1, blocks, blocks, seed=14)
    pt = to_mesh(mesh, pt_torch, ttnn.int32, ttnn.ROW_MAJOR_LAYOUT)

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
    _inject_kv_tp(mesh, dec, pt_torch, k_all, v_all, nkv)
    print("[1M bfp8 cache injected per-device]", flush=True)

    ref = build_reference_block(cfg, 5, sd)
    cache = DynamicCache(config=ref.config)
    cache.update(k_all.unsqueeze(0), v_all.unsqueeze(0), 5)

    S_chunk = 8 * BLOCK - 1  # 511 tokens, non-block-aligned
    xc = rand_hidden(1, S_chunk, cfg.hidden_size)
    out_c = from_mesh(
        dec.prefill_forward(to_mesh(mesh, xc.reshape(1, 1, S_chunk, -1)), page_table=pt, chunk_start_idx=S0), mesh
    ).reshape(1, S_chunk, -1)
    xn = _rms(cfg, sd, xc)
    rows = list(range(0, S_chunk, 7)) + [S_chunk - 1]
    ref_rows = xc[0, rows] + attention_rows(sd, cfg, xn, rows, kv_prefix=(k_all, v_all))
    passing, pcc = comp_pcc(ref_rows, out_c[0, rows], PCC_BAR)
    print(f"[multichip continuation chunk @ {S0}] pcc={pcc}", flush=True)
    assert passing, pcc

    kc = (xn[0].float() @ sd["mixer.k_proj.weight"].float().T).reshape(1, S_chunk, 2, -1).transpose(1, 2)
    vc = (xn[0].float() @ sd["mixer.v_proj.weight"].float().T).reshape(1, S_chunk, 2, -1).transpose(1, 2)
    cache.update(kc, vc, 5)

    cur = torch.tensor([S0 + S_chunk], dtype=torch.int32)  # 1,048,575
    xd = rand_hidden(1, 1, cfg.hidden_size)
    ref_d = reference_decode_step(ref, xd, cache)
    od = dec.decode_forward(
        to_mesh(mesh, xd.reshape(1, 1, 1, -1)),
        cur_pos_tensor=to_mesh(mesh, cur, ttnn.int32, ttnn.ROW_MAJOR_LAYOUT),
        page_table=pt,
    )
    passing, pcc = comp_pcc(ref_d, from_mesh(od, mesh).reshape(1, 1, -1), PCC_BAR)
    print(f"[multichip 1M decode @ {int(cur[0])}] pcc={pcc}", flush=True)
    assert passing, pcc


def test_attention_one_shot_32k(mesh, cfg):
    """Multichip attention: one-shot 32K prefill with exact sampled rows."""
    torch.manual_seed(13)
    sd = load_state_dict("attention", real_weights=False)
    S = CHUNK
    blocks = S // BLOCK
    dec = MultichipDecoder.from_state_dict(
        sd,
        hf_config=cfg,
        layer_idx=5,
        mesh_device=mesh,
        max_batch_size=1,
        max_seq_len=S,
        paged_config=PagedCacheConfig(BLOCK, blocks + 4),
    )
    pt_torch = make_page_table(1, blocks, blocks + 4, seed=13)
    pt = to_mesh(mesh, pt_torch, ttnn.int32, ttnn.ROW_MAJOR_LAYOUT)
    x = rand_hidden(1, S, cfg.hidden_size)
    out = from_mesh(dec.prefill_forward(to_mesh(mesh, x.reshape(1, 1, S, -1)), page_table=pt), mesh).reshape(1, S, -1)
    xn = _rms(cfg, sd, x)
    rows = list(range(0, S, 261)) + [S - 1]
    ref_rows = x[0, rows] + attention_rows(sd, cfg, xn, rows)
    passing, pcc = comp_pcc(ref_rows, out[0, rows], PCC_BAR)
    print(f"[multichip attention one-shot 32k] pcc={pcc}", flush=True)
    assert passing, pcc


def test_mamba_128k_chunked_state_carry(mesh, cfg):
    """Multichip mamba (per-device 2-group SSM state): 4 x 32K chunked prefill
    with device-side state carry vs the linear-memory fp32 reference."""
    torch.manual_seed(11)
    sd = load_state_dict("mamba", real_weights=False)
    dec = MultichipDecoder.from_state_dict(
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
        out = from_mesh(
            dec.prefill_forward(to_mesh(mesh, x.reshape(1, 1, CHUNK, -1)), chunk_start_idx=ci * CHUNK), mesh
        ).reshape(1, CHUNK, -1)
        ref_mix, state, tail = mamba_mixer_chunked(sd, cfg, _rms(cfg, sd, x), initial_ssm=state, conv_tail=tail)
        ref = x + ref_mix
        # 0.98 synthetic-weight diagnostic bar for mamba (BFP4 projections; see
        # SYNTH_BAR rationale in test_optimized_decoder.py).
        passing, pcc = comp_pcc(ref, out, 0.98)
        print(f"[multichip mamba chunk {ci} @ {ci * CHUNK}] pcc={pcc}", flush=True)
        assert passing, f"chunk {ci} pcc={pcc}"
