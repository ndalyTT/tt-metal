# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""Long-context capability tests (advertised context: 1,048,576 tokens).

Gated behind NEMOTRON_LONG_TESTS=1 (multi-minute runtimes). Evidence produced
here backs doc/context_contract.json:

- mamba: contiguous chunked prefill to the full advertised 1,048,576 tokens
  (linear-time SSD; state carried across 32×32K chunks), plus a one-shot 32K
  prefill, verified against a linear-memory fp32 chunked reference.
- attention: full advertised contiguous chunked prefill (32×32K = 1,048,576
  tokens with self-computed KV, sampled-row exact references at deep chunks),
  decode at position 1,048,575 over a fully populated 1M paged cache, and a
  chunked-prefill continuation chunk (511 tokens) at 512-aligned chunk_start
  1,048,064. One-shot prefill at 32K and 4×32K=131,072 contiguous chunked
  prefill with sampled-row references (a full fp32 CPU reference at 128K+ is
  O(S^2) on host and slow; sampled rows are exact).
- moe: strictly per-token compute (no cross-token coupling); 32K prefill with
  exact reference on sampled tokens.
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
from models.autoports.nvidia_nvidia_nemotron_3_5_lightning_30b_a3b_nvfp4.tt.functional_decoder import (
    FunctionalDecoder,
    PagedCacheConfig,
)
from models.autoports.nvidia_nvidia_nemotron_3_5_lightning_30b_a3b_nvfp4.tt.long_reference import (
    attention_rows,
    mamba_mixer_chunked,
)
from models.autoports.nvidia_nvidia_nemotron_3_5_lightning_30b_a3b_nvfp4.tt.reference import build_reference_block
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


def test_mamba_one_shot_32k(mesh, cfg):
    torch.manual_seed(10)
    sd = load_state_dict("mamba", real_weights=False)
    S = CHUNK
    dec = FunctionalDecoder.from_state_dict(
        sd,
        hf_config=cfg,
        layer_idx=0,
        mesh_device=mesh,
        max_batch_size=1,
        max_seq_len=S,
        paged_config=PagedCacheConfig(BLOCK, 8),
    )
    x = rand_hidden(1, S, cfg.hidden_size)
    out = from_tt(dec.prefill_forward(to_tt(mesh, x.reshape(1, 1, S, -1)))).reshape(1, S, -1)
    ref_mix, _, _ = mamba_mixer_chunked(sd, cfg, _rms(cfg, sd, x))
    ref = x + ref_mix
    passing, pcc = comp_pcc(ref, out, PCC_BAR)
    print(f"[mamba one-shot 32k] pcc={pcc}")
    assert passing, pcc


def test_mamba_advertised_1m_chunked(mesh, cfg):
    """Full advertised 1,048,576-token prefill: 32 chunks of 32K with state carry."""
    torch.manual_seed(11)
    sd = load_state_dict("mamba", real_weights=False)
    dec = FunctionalDecoder.from_state_dict(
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
    pccs = []
    n_chunks = ADVERTISED // CHUNK
    for ci in range(n_chunks):
        x = rand_hidden(1, CHUNK, cfg.hidden_size, gen=gen)
        out = from_tt(dec.prefill_forward(to_tt(mesh, x.reshape(1, 1, CHUNK, -1)), chunk_start_idx=ci * CHUNK)).reshape(
            1, CHUNK, -1
        )
        ref_mix, state, tail = mamba_mixer_chunked(sd, cfg, _rms(cfg, sd, x), initial_ssm=state, conv_tail=tail)
        ref = x + ref_mix
        passing, pcc = comp_pcc(ref, out, PCC_BAR)
        pccs.append(float(pcc))
        print(f"[mamba 1M chunk {ci + 1}/{n_chunks} pos={ci * CHUNK}] pcc={pcc}", flush=True)
        assert passing, f"chunk {ci} pcc={pcc}"
    print(f"[mamba 1M] min_pcc={min(pccs)}")


def _sample_rows(S, n, seed):
    g = torch.Generator().manual_seed(seed)
    rows = {0, 31, 32, 127, 128, S - 1}
    rows.update(torch.randint(0, S, (n,), generator=g).tolist())
    return sorted(rows)


def test_attention_one_shot_32k(mesh, cfg):
    torch.manual_seed(12)
    sd = load_state_dict("attention", real_weights=False)
    S = CHUNK
    blocks = S // BLOCK + 2
    dec = FunctionalDecoder.from_state_dict(
        sd,
        hf_config=cfg,
        layer_idx=5,
        mesh_device=mesh,
        max_batch_size=1,
        max_seq_len=S,
        paged_config=PagedCacheConfig(BLOCK, blocks + 4),
    )
    pt = to_tt(mesh, make_page_table(1, blocks, blocks + 4, seed=12), ttnn.int32, ttnn.ROW_MAJOR_LAYOUT)
    x = rand_hidden(1, S, cfg.hidden_size)
    out = from_tt(dec.prefill_forward(to_tt(mesh, x.reshape(1, 1, S, -1)), page_table=pt)).reshape(1, S, -1)
    rows = _sample_rows(S, 120, 12)
    ref_rows = x[0, rows] + attention_rows(sd, cfg, _rms(cfg, sd, x), rows)
    passing, pcc = comp_pcc(ref_rows, out[0, rows], PCC_BAR)
    print(f"[attention one-shot 32k, {len(rows)} sampled rows] pcc={pcc}")
    assert passing, pcc


def test_attention_contiguous_128k_chunked(mesh, cfg):
    """Contiguous 131,072-token prefill via 4 chunked-SDPA calls."""
    torch.manual_seed(13)
    sd = load_state_dict("attention", real_weights=False)
    S_total = 4 * CHUNK
    blocks = S_total // BLOCK
    dec = FunctionalDecoder.from_state_dict(
        sd,
        hf_config=cfg,
        layer_idx=5,
        mesh_device=mesh,
        max_batch_size=1,
        max_seq_len=CHUNK,
        paged_config=PagedCacheConfig(BLOCK, blocks + 4),
    )
    pt = to_tt(mesh, make_page_table(1, blocks, blocks + 4, seed=13), ttnn.int32, ttnn.ROW_MAJOR_LAYOUT)
    x = rand_hidden(1, S_total, cfg.hidden_size)
    outs = []
    for s0 in range(0, S_total, CHUNK):
        oc = dec.prefill_forward(
            to_tt(mesh, x[:, s0 : s0 + CHUNK].reshape(1, 1, CHUNK, -1)), page_table=pt, chunk_start_idx=s0
        )
        outs.append(from_tt(oc))
        print(f"[attention 128k chunk @ {s0}] done", flush=True)
    out = torch.cat(outs, dim=2).reshape(1, S_total, -1)

    # Exact sampled-row reference on the last chunk (rows see the full 98,304-token prefix).
    xn = _rms(cfg, sd, x)
    prefix = xn[0, : 3 * CHUNK].float()
    nkv, dh = cfg.num_key_value_heads, cfg.head_dim
    kp = (prefix @ sd["mixer.k_proj.weight"].float().T).reshape(-1, nkv, dh).transpose(0, 1)
    vp = (prefix @ sd["mixer.v_proj.weight"].float().T).reshape(-1, nkv, dh).transpose(0, 1)
    rows = _sample_rows(CHUNK, 60, 13)
    ref_rows = x[0, [3 * CHUNK + r for r in rows]] + attention_rows(
        sd, cfg, xn[:, 3 * CHUNK :], rows, kv_prefix=(kp, vp)
    )
    passing, pcc = comp_pcc(ref_rows, out[0, [3 * CHUNK + r for r in rows]], PCC_BAR)
    print(f"[attention 128k contiguous, sampled last-chunk rows] pcc={pcc}")
    assert passing, pcc


def test_attention_advertised_1m_contiguous_prefill(mesh, cfg):
    """Full advertised-context contiguous prefill for the attention kind:
    32 x 32K chunks through the real chunked-SDPA path with self-computed KV
    (each chunk's K/V filled into the paged cache by prefill_forward itself).
    Exact sampled-row references at chunks 1, 8, 16, 24 and 32 (depths up to
    1,048,576) against an incrementally built fp32 K/V prefix."""
    torch.manual_seed(16)
    sd = load_state_dict("attention", real_weights=False)
    n_chunks = ADVERTISED // CHUNK  # 32
    blocks = ADVERTISED // BLOCK
    dec = FunctionalDecoder.from_state_dict(
        sd,
        hf_config=cfg,
        layer_idx=5,
        mesh_device=mesh,
        max_batch_size=1,
        max_seq_len=CHUNK,
        paged_config=PagedCacheConfig(BLOCK, blocks),
    )
    pt_torch = make_page_table(1, blocks, blocks, seed=16)
    pt = to_tt(mesh, pt_torch, ttnn.int32, ttnn.ROW_MAJOR_LAYOUT)

    wk = sd["mixer.k_proj.weight"].float()
    wv = sd["mixer.v_proj.weight"].float()
    nkv, dh = cfg.num_key_value_heads, cfg.head_dim
    kp = torch.zeros(nkv, 0, dh)
    vp = torch.zeros(nkv, 0, dh)
    check_chunks = {0, 7, 15, 23, n_chunks - 1}
    gen = torch.Generator().manual_seed(160)
    pccs = {}
    import time

    for ci in range(n_chunks):
        x = rand_hidden(1, CHUNK, cfg.hidden_size, gen=gen)
        t0 = time.time()
        out = from_tt(
            dec.prefill_forward(to_tt(mesh, x.reshape(1, 1, CHUNK, -1)), page_table=pt, chunk_start_idx=ci * CHUNK)
        ).reshape(1, CHUNK, -1)
        dt = time.time() - t0
        xn = _rms(cfg, sd, x)
        if ci in check_chunks:
            rows = _sample_rows(CHUNK, 12, 160 + ci)
            ref_rows = x[0, rows] + attention_rows(sd, cfg, xn, rows, kv_prefix=(kp, vp) if kp.shape[1] else None)
            passing, pcc = comp_pcc(ref_rows, out[0, rows], PCC_BAR)
            pccs[ci] = float(pcc)
            print(
                f"[attention 1M contiguous chunk {ci + 1}/{n_chunks} depth={ci * CHUNK}] "
                f"pcc={pcc} device_wall={dt:.1f}s",
                flush=True,
            )
            assert passing, f"chunk {ci} pcc={pcc}"
        else:
            print(f"[attention 1M contiguous chunk {ci + 1}/{n_chunks}] device_wall={dt:.1f}s", flush=True)
        kc = (xn[0].float() @ wk.T).reshape(CHUNK, nkv, dh).transpose(0, 1)
        vc = (xn[0].float() @ wv.T).reshape(CHUNK, nkv, dh).transpose(0, 1)
        kp = torch.cat([kp, kc], dim=1)
        vp = torch.cat([vp, vc], dim=1)
    print(f"[attention 1M contiguous] sampled-chunk pccs={pccs}")


def _inject_kv(mesh, dec, pt_torch, k_all, v_all, seg=65536):
    """Fill the paged cache with given K/V (n_kv, S, dh) via paged_fill_cache."""
    S = k_all.shape[1]
    for s0 in range(0, S, seg):
        s1 = min(s0 + seg, S)
        blk0, blk1 = s0 // BLOCK, -(-s1 // BLOCK)
        pt_slice = to_tt(mesh, pt_torch[:, blk0:blk1], ttnn.int32, ttnn.ROW_MAJOR_LAYOUT)
        for cache, src in ((dec.mixer.k_cache, k_all), (dec.mixer.v_cache, v_all)):
            t = to_tt(mesh, src[:, s0:s1].unsqueeze(0).contiguous())
            ttnn.experimental.paged_fill_cache(cache, t, pt_slice, batch_idx=0)


def test_attention_advertised_1m_decode_and_offset_chunk(mesh, cfg):
    """Chunked-prefill continuation chunk (511 tokens) at 512-aligned
    chunk_start 1,048,064 over a fully populated 1M paged KV cache, then decode
    at the last advertised position 1,048,575."""
    torch.manual_seed(14)
    sd = load_state_dict("attention", real_weights=False)
    ctx = ADVERTISED
    blocks = ctx // BLOCK  # 16384
    dec = FunctionalDecoder.from_state_dict(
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

    # Populate the first 1,048,064 positions with clustered synthetic KV
    # (bf16-rounded). Clustered rather than i.i.d.: with 1M i.i.d. keys the
    # softmax is near-uniform, the attention output collapses by ~1/sqrt(N),
    # and PCC measures the flash-decode noise floor instead of correctness.
    # Clustered KV keeps realistic softmax entropy and healthy output
    # magnitude while still writing and reading every one of the 16384 blocks.
    S0 = ctx - 8 * BLOCK  # 1,048,064 = 2047*512: 512-aligned so chunked SDPA can use k_chunk 512
    gen = torch.Generator().manual_seed(140)
    ncl = 64
    kbase = torch.randn(ncl, cfg.head_dim, generator=gen) * 0.5
    vbase = torch.randn(ncl, cfg.head_dim, generator=gen) * 0.5
    cid = torch.randint(0, ncl, (S0,), generator=gen)
    nkv = cfg.num_key_value_heads
    # Distinct per-KV-head noise so a KV-head-indexing bug in the deep paged
    # read path cannot be masked by identical head contents.
    k_all = (
        (kbase[cid].unsqueeze(0) + 0.05 * torch.randn(nkv, S0, cfg.head_dim, generator=gen)).to(torch.bfloat16).float()
    )
    v_all = (
        (vbase[cid].unsqueeze(0) + 0.05 * torch.randn(nkv, S0, cfg.head_dim, generator=gen)).to(torch.bfloat16).float()
    )
    _inject_kv(mesh, dec, pt_torch, k_all, v_all)
    print("[1M cache injected]", flush=True)

    ref = build_reference_block(cfg, 5, sd)
    cache = DynamicCache(config=ref.config)
    cache.update(k_all.unsqueeze(0), v_all.unsqueeze(0), 5)

    # Continuation prefill chunk at chunk_start = 1,048,064. 511 tokens (a
    # non-block-aligned logical length) so decode can land exactly on the last
    # advertised position 1,048,575.
    S_chunk = 8 * BLOCK - 1
    xc = rand_hidden(1, S_chunk, cfg.hidden_size)
    out_c = from_tt(
        dec.prefill_forward(to_tt(mesh, xc.reshape(1, 1, S_chunk, -1)), page_table=pt, chunk_start_idx=S0)
    ).reshape(1, S_chunk, -1)
    xn = _rms(cfg, sd, xc)
    rows = list(range(0, S_chunk, 7)) + [S_chunk - 1]
    ref_rows = xc[0, rows] + attention_rows(sd, cfg, xn, rows, kv_prefix=(k_all, v_all))
    passing, pcc = comp_pcc(ref_rows, out_c[0, rows], PCC_BAR)
    print(f"[attention continuation chunk @ {S0}] pcc={pcc}", flush=True)
    assert passing, pcc

    # Reference cache must also contain the chunk's KV before decode.
    kc = (xn[0].float() @ sd["mixer.k_proj.weight"].float().T).reshape(1, S_chunk, 2, -1).transpose(1, 2)
    vc = (xn[0].float() @ sd["mixer.v_proj.weight"].float().T).reshape(1, S_chunk, 2, -1).transpose(1, 2)
    cache.update(kc, vc, 5)

    # Decode at the advertised context edge.
    from models.autoports.nvidia_nvidia_nemotron_3_5_lightning_30b_a3b_nvfp4.tt.reference import reference_decode_step

    cur = torch.tensor([S0 + S_chunk], dtype=torch.int32)  # 1,048,575: the last valid position
    for step in range(2):
        if int(cur[0]) >= ctx:
            break
        xd = rand_hidden(1, 1, cfg.hidden_size)
        ref_d = reference_decode_step(ref, xd, cache)
        od = dec.decode_forward(
            to_tt(mesh, xd.reshape(1, 1, 1, -1)),
            cur_pos_tensor=to_tt(mesh, cur, ttnn.int32, ttnn.ROW_MAJOR_LAYOUT),
            page_table=pt,
        )
        passing, pcc = comp_pcc(ref_d, from_tt(od).reshape(1, 1, -1), PCC_BAR)
        print(f"[attention 1M decode pos={int(cur[0])}] pcc={pcc}", flush=True)
        assert passing, pcc
        cur += 1


def test_moe_long_32k(mesh, cfg):
    """32K-token MoE prefill; exact reference on sampled tokens (MoE is per-token)."""
    torch.manual_seed(15)
    sd = load_state_dict("moe", real_weights=False)
    S = CHUNK
    dec = FunctionalDecoder.from_state_dict(
        sd,
        hf_config=cfg,
        layer_idx=1,
        mesh_device=mesh,
        max_batch_size=1,
        max_seq_len=S,
        paged_config=PagedCacheConfig(BLOCK, 8),
    )
    x = rand_hidden(1, S, cfg.hidden_size)
    out = from_tt(dec.prefill_forward(to_tt(mesh, x.reshape(1, 1, S, -1)))).reshape(1, S, -1)
    rows = _sample_rows(S, 200, 15)
    ref = build_reference_block(cfg, 1, sd)
    ref_rows = ref(x[:, rows])  # per-token; no cache/mask needed
    passing, pcc = comp_pcc(ref_rows, out[0, rows].unsqueeze(0), PCC_BAR)
    print(f"[moe 32k, {len(rows)} sampled tokens] pcc={pcc}")
    assert passing, pcc
