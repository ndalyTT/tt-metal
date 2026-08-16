# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""Multichip (TP=4) TTNN decoder layer for nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-NVFP4.

Target hardware: QuietBox2 Blackhole — 2 x p300c boards = 4 chips in a
physical Ethernet ring, opened as ``MeshShape(1, 4)`` with
``FABRIC_1D_RING`` and ``ttnn.Topology.Ring`` collectives (the same mapping
the in-tree GPT-OSS factory uses for this SKU). See
``doc/multichip_decoder/mesh_plan.md`` for the full strategy, per-device
shape table, measured CCL costs, and rejected alternatives.

Design (1D tensor parallel, replicated residual, one collective per layer):

- The layer public contract is **replicated** DRAM-interleaved activations
  ``(1, 1, B, hidden)`` (decode) / ``(1, B, S, hidden)`` (prefill) on every
  device — identical in and out, for all three layer kinds, so stacked
  decoder layers compose with no boundary conversion.
- Column-parallel first projections (wqkv / mamba in_proj / MoE up + shared
  up) read the replicated input directly; row-parallel output projections
  (wo / out_proj / MoE down + shared down) produce K-partial outputs that
  are combined with a single all-reduce per layer:
  decode  = ``all_gather_async(dim=0)`` + ``fast_reduce_nc`` (latency path,
  measured 35-39 us for the 32x2688 bf16 payload);
  prefill = ``reduce_scatter_minimal_async(dim=3)`` + ``all_gather_async``
  **pinned to 1 link** (478 us at S=2048): the 2-link composite is faster
  (293 us) but intermittently corrupts devices 1/3 on this platform — see
  ``tests/repro_rs_ag_links2_corruption.py`` and the ``prefill_rs_links``
  comment below. Do not restore 2 links without that repro passing.
- Attention: 8 Q heads + 1 KV head per device (each of the 2 GQA KV heads is
  duplicated on a device pair); the paged KV cache stores only the local KV
  head (per-device cache bytes halve).
- Mamba2: groups are the TP unit (2 of 8 groups per device -> 16 heads,
  inter 1024, conv 1536); the gated RMSNorm is per-group so it stays local;
  the packed in_proj is repacked host-side to per-device
  ``[gate | x | B | C | dt]`` column blocks.
- MoE: active-expert tensor parallelism. The router runs replicated
  (bitwise-identical on every device), so the exact static ``nnz=top_k``
  batch-1 contract from the optimized decoder is preserved per device; the
  stage-02 intermediate padding 1856->1920 divides exactly by TP=4
  (480/device). Gate-selected active-expert execution is unchanged.

The mixers subclass the single-chip optimized mixers and inherit their
prefill/decode forwards unchanged — only construction differs (local dims +
mesh-sharded weights). This keeps the multichip math bit-identical in
structure to the audited stage-02 path.

Stage 04 (optimized multichip decoder) tightens the same path in place —
see ``doc/optimized_multichip_decoder/``:

- All-reduce payloads are BFP8 (decode payload written directly by the
  output projections; prefill typecast once before rs+ag).
- The decode all-gather writes into a persistent output tensor.
- The decode inter-layer residual contract is replicated **width-sharded
  L1** (``resid_cores`` grid): ``decode_forward`` returns the sharded
  residual and accepts either layout at entry, so stacked layers skip both
  boundary conversions. Prefill I/O stays replicated DRAM-interleaved.
- MoE: routed-expert combine is a single matmul over the dense-E down
  output (``moe_combine_matmul``), and the router gate matmul uses BF16
  weights (fp32 logits; top-k selections verified identical).
"""

from dataclasses import dataclass

import torch

import ttnn
from models.autoports.nvidia_nvidia_nemotron_3_5_lightning_30b_a3b_nvfp4.tt.functional_decoder import PagedCacheConfig
from models.autoports.nvidia_nvidia_nemotron_3_5_lightning_30b_a3b_nvfp4.tt.optimized_decoder import (
    TILE,
    OptPolicy,
    _AttentionMixer,
    _ck,
    _dram_mm_cfg,
    _dram_sharded_weight_cfg,
    _MambaMixer,
    _mcast1d_cfg,
    _MoEMixer,
    _sharded_norm_pc,
    _weight_cache_path,
    _width_shard,
)
from models.common.lightweightmodule import LightweightModule
from models.demos.gpt_oss.tt.ccl import CCLManager

TP = 4
MESH_SHAPE = (1, 4)


@dataclass
class MultichipPolicy(OptPolicy):
    """Stage-02 policy with multichip-measured overrides.

    The per-device up-projection sparse matmul has only 15 N tiles (480/32),
    so its 1D grid is core-starved (62 us at 62 GB/s with ibw=12); a full-K
    in0 block (84 tiles) measured best for the static-nnz decode path:
    437 -> 413 us/step, decode PCC 0.9995 re-verified after the change
    (work_log step 8). Prefill up uses ibw=42 (S=2048 MoE prefill
    119.5 -> 92.6 ms, PCC 0.99951 verified); ibw=84 on the dynamic-nnz
    prefill path produced inf on device 1 and left the board needing a
    reset (work_log step 8) — pinned away from it.
    """

    moe_up_dec: tuple = (0, 84)
    moe_up_pf: tuple = (0, 42)
    # -- stage-04 (optimized multichip) selected policy. Every default below
    # is the measured winner from doc/optimized_multichip_decoder/work_log.md;
    # the bench harness sweeps candidates via --policy.
    moe_combine_matmul: bool = True  # combine routed experts as one matmul:
    # decode 413 -> 367 us, prefill 92.6 -> 89.6 ms, PCC unchanged (step 2)
    router_bf16: bool = True  # BF16 gate weights: 367 -> 360 us, identical
    # top-k selections on synthetic + real weights (steps 3b, 9)
    router_l1: bool = True  # router chain anchored in L1: 355 -> 347 us,
    # PCC identical (work_log step 13)
    mamba_state_l1: bool = False  # persistent conv/SSM state in L1: measured
    # ~1 us decode gain but the pinned mid-arena state OOMs the 32K-chunk
    # prefill L1 budget (150994944 B intermediate, bank shortfall 86 KB —
    # work_log step 12); rejected, DRAM state kept
    ccl_bfp8_decode: bool = True  # BFP8 decode all-reduce payload, written
    # directly by the output projections: attn 118 -> 111 us, mamba -> 302
    ccl_bfp8_prefill: bool = True  # BFP8 prefill all-reduce payload:
    # attn prefill 1.2 -> 1.0 ms
    ar_persistent: bool = True  # persistent_output_tensor for the decode AG
    resid_sharded_io: bool = True  # layer decode I/O stays width-sharded L1
    # (inter-layer residual contract; entry accepts either layout)
    prefill_rs_links: int = 1  # rs@2 inside the composite corrupts every call
    # (probe_stage04_ops --probe rs2_ag1); pinned to 1
    prefill_ag_links: int = 1  # ag@2 passed the isolated probe but corrupts
    # the replicated layer contract in the real path (maxdiff 0.03/2.9/inf
    # across kinds, work_log step 8) — pinned to 1; do not raise either link
    # count without both the repro and the full bench passing
    # -- stage-06 (optimized full model) knobs --------------------------------
    moe_ep_prefill: bool = True  # prefill-only expert-parallel MoE weights:
    # (stage-06 measured default: single-layer MoE prefill S=2048
    # 89.5 -> 48.4 ms at identical PCC 0.9995, decode rows unchanged —
    # doc/optimized_full_model/moe_sweep.log)
    # shard the 128 experts across the 4 devices (full 1920 intermediate per
    # expert) instead of the TP intermediate shard. Same per-device FLOPs,
    # but the up sparse matmul's 1D grid gets 60 N tiles instead of 15 and
    # the down matmul's K goes 15 -> 60 tiles. Decode keeps the TP shard +
    # static-nnz contract untouched; the local-expert partial sums flow
    # through the existing per-layer all-reduce. Costs one extra prefill
    # weight copy (~190 MiB/layer/device).
    moe_ep_up: tuple = (0, 42)  # (cores, in0_block_w) for the EP up matmul
    moe_ep_down: tuple = (0, 12)  # (cores, in0_block_w) for the EP down matmul


def open_multichip_mesh(trace_region_size=64 * 1024 * 1024):
    """Open the target 1x4 ring mesh with the fabric the CCLs need."""
    ttnn.set_fabric_config(ttnn.FabricConfig.FABRIC_1D_RING)
    return ttnn.open_mesh_device(ttnn.MeshShape(*MESH_SHAPE), trace_region_size=trace_region_size)


_CCL_CACHE = {}


def get_ccl_manager(mesh_device):
    """One CCLManager (global semaphores) per mesh.

    The cache entry keeps a strong reference to the mesh it was created for
    and is validated by identity, so a close/reopen that reuses the same
    ``id()`` can never hand out semaphores belonging to a freed mesh.
    """
    key = id(mesh_device)
    entry = _CCL_CACHE.get(key)
    if entry is None or entry[0] is not mesh_device:
        _CCL_CACHE[key] = (mesh_device, CCLManager(mesh_device, num_links=1, topology=ttnn.Topology.Ring))
    return _CCL_CACHE[key][1]


# ---------------------------------------------------------------------------
# Mesh weight-loading helpers
# ---------------------------------------------------------------------------


def _repl(mesh, t, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, memory_config=None):
    return ttnn.as_tensor(
        t,
        dtype=dtype,
        layout=layout,
        device=mesh,
        memory_config=memory_config or ttnn.DRAM_MEMORY_CONFIG,
        mesh_mapper=ttnn.ReplicateTensorToMesh(mesh),
    )


def _shard(mesh, t, dim, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, memory_config=None, cache=None):
    """Shard a host tensor along `dim` into TP equal per-device slices."""
    assert t.shape[dim] % TP == 0, f"dim {dim} of {tuple(t.shape)} not divisible by TP={TP}"
    kw = {"cache_file_name": cache} if cache else {}
    return ttnn.as_tensor(
        t,
        dtype=dtype,
        layout=layout,
        device=mesh,
        memory_config=memory_config or ttnn.DRAM_MEMORY_CONFIG,
        mesh_mapper=ttnn.ShardTensorToMesh(mesh, dim=dim),
        **kw,
    )


def _dual_weight_tp(mesh, concat_cols, dtype):
    """(prefill interleaved, decode DRAM-width-sharded) pair of a column-sharded
    weight. `concat_cols` is the host (K, TP*n_local) device-order concat."""
    k = concat_cols.shape[0]
    n_local = concat_cols.shape[1] // TP
    interleaved = _shard(mesh, concat_cols, dim=-1, dtype=dtype)
    sharded = _shard(mesh, concat_cols, dim=-1, dtype=dtype, memory_config=_dram_sharded_weight_cfg(mesh, k, n_local))
    return interleaved, sharded


def _dual_weight_rows(mesh, w, dtype):
    """Row-parallel (K-sharded) weight pair: shard dim -2; the decode copy is
    DRAM width-sharded over the full (unsharded) N."""
    k_local = w.shape[0] // TP
    n = w.shape[1]
    interleaved = _shard(mesh, w, dim=-2, dtype=dtype)
    sharded = _shard(mesh, w, dim=-2, dtype=dtype, memory_config=_dram_sharded_weight_cfg(mesh, k_local, n))
    return interleaved, sharded


def _bmm_cfg_exact(mesh_device, batches, m, k, n, in0_block_w=None, out_subblock_w=None):
    """Batched-matmul config with EXACT core coverage.

    The stage-02 `_bmm_cfg` heuristic can emit grid_cores * per_core_M <
    total_M_tiles (e.g. 90 cores x 2 for 192 tiles at the TP-local batch count
    48); `MatmulMultiCoreReuseProgramConfig` does not validate coverage and
    silently computes garbage for the uncovered tiles (repro in
    doc/multichip_decoder/work_log.md step 7). This variant only returns a
    config when grid_cores * per_core_M == batches * Mt exactly; the caller
    falls back to the default matmul heuristic otherwise.
    """
    grid = mesh_device.compute_with_storage_grid_size()
    mt, kt, nt = -(-m // TILE), -(-k // TILE), -(-n // TILE)
    total_m = batches * mt

    def rect(nc):
        for cy in range(grid.y, 0, -1):
            if nc % cy == 0 and nc // cy <= grid.x:
                return (nc // cy, cy)
        return None

    cands = sorted(
        {d for d in range(1, mt + 1) if mt % d == 0} | {mt * d for d in range(1, batches + 1) if batches % d == 0}
    )
    best = None
    for pcm in cands:
        if pcm > 64 or total_m % pcm:
            continue
        nc = total_m // pcm
        if nc > grid.x * grid.y:
            continue
        r = rect(nc)
        if r and (best is None or nc > best[0]):
            best = (nc, r, pcm)
    if best is None:
        return None
    nc, (gx, gy), pcm = best

    def _fld(x, cap):
        for d in range(cap, 0, -1):
            if x % d == 0:
                return d
        return 1

    return ttnn.MatmulMultiCoreReuseProgramConfig(
        compute_with_storage_grid_size=(gx, gy),
        in0_block_w=in0_block_w or _fld(kt, 8),
        out_subblock_h=1,
        out_subblock_w=out_subblock_w or _fld(nt, 4),
        per_core_M=pcm,
        per_core_N=nt,
    )


# ---------------------------------------------------------------------------
# TP mixers: local dims + mesh-sharded weights, inherited forwards
# ---------------------------------------------------------------------------


class _MambaMixerTP(_MambaMixer):
    def _bmm(self, a, b, dtype, batches, m, k, n, ck=None, in0_block_w=None):
        # Exact-coverage config (see _bmm_cfg_exact); default heuristic otherwise.
        pc = _bmm_cfg_exact(self.mesh, batches, m, k, n, in0_block_w=in0_block_w)
        kw = {"program_config": pc} if pc is not None else {}
        return ttnn.matmul(a, b, compute_kernel_config=ck or self.hifi2, dtype=dtype, **kw)

    def __init__(self, sd, cfg, mesh_device, max_batch_size, max_seq_len, dtype, parent):
        self.mesh = mesh_device
        self.pol = parent.policy
        self.hifi4 = parent.hifi4
        self.hifi2 = parent.hifi2
        self.lofi = _ck(mesh_device, ttnn.MathFidelity.LoFi, False)
        self.proj_ck = self.lofi if self.pol.mamba_proj_lofi else self.hifi2
        self.dtype = dtype
        self.hidden = cfg.hidden_size

        # -- global dims --
        heads_g = cfg.mamba_num_heads  # 64
        groups_g = cfg.n_groups  # 8
        inter_g = heads_g * cfg.mamba_head_dim  # 4096
        state = cfg.ssm_state_size  # 128
        assert heads_g % TP == 0 and groups_g % TP == 0

        # -- local (per-device) dims: groups are the TP unit --
        self.heads = heads_g // TP  # 16
        self.head_dim = cfg.mamba_head_dim  # 64
        self.inter = inter_g // TP  # 1024
        self.groups = groups_g // TP  # 2
        self.state = state
        self.gsize = self.inter // self.groups  # 512 (unchanged)
        self.kernel = cfg.conv_kernel
        self.conv_dim = self.inter + 2 * self.groups * self.state  # 1536
        self.dt_min = cfg.time_step_min
        self.eps = cfg.layer_norm_epsilon
        self.max_batch = max_batch_size
        self.max_chunks = -(-max_seq_len // self.CHUNK)
        assert self.kernel == 4, "conv shift constants assume conv_kernel=4"
        self.hpg = self.heads // self.groups  # 8 (unchanged)
        self.gw = self.hpg * self.head_dim  # 512 (unchanged)

        conv_dim_g = inter_g + 2 * groups_g * state  # 6144
        hpd = self.heads  # heads per device
        gpd = self.groups  # groups per device

        def col_slices(w_cols):
            """Per-device repack of a width-(in_proj-out) tensor:
            [gate_d | x_d | B_d | C_d | dt_d] in device order, concatenated."""
            gate = w_cols[..., :inter_g]
            x = w_cols[..., inter_g : 2 * inter_g]
            Bg = w_cols[..., 2 * inter_g : 2 * inter_g + groups_g * state]
            Cg = w_cols[..., 2 * inter_g + groups_g * state : inter_g + conv_dim_g]
            dt = w_cols[..., inter_g + conv_dim_g :]
            parts = []
            for d in range(TP):
                parts += [
                    gate[..., d * self.inter : (d + 1) * self.inter],
                    x[..., d * self.inter : (d + 1) * self.inter],
                    Bg[..., d * gpd * state : (d + 1) * gpd * state],
                    Cg[..., d * gpd * state : (d + 1) * gpd * state],
                    dt[..., d * hpd : (d + 1) * hpd],
                ]
            return torch.cat(parts, dim=-1)

        def conv_slices(w_ch):
            """Per-device repack along the conv-channel dim [x | B | C]."""
            x = w_ch[..., :inter_g]
            Bg = w_ch[..., inter_g : inter_g + groups_g * state]
            Cg = w_ch[..., inter_g + groups_g * state :]
            parts = []
            for d in range(TP):
                parts += [
                    x[..., d * self.inter : (d + 1) * self.inter],
                    Bg[..., d * gpd * state : (d + 1) * gpd * state],
                    Cg[..., d * gpd * state : (d + 1) * gpd * state],
                ]
            return torch.cat(parts, dim=-1)

        wd = self.pol.mamba_w_dtype
        in_proj_cols = col_slices(sd["in_proj.weight"].T.contiguous())  # (2688, 4*2576)
        self.in_proj, self.in_proj_ds = _dual_weight_tp(mesh_device, in_proj_cols, wd)
        self.n_proj_out = in_proj_cols.shape[1] // TP  # 2576 = gate 1024 + xBC 1536 + dt 16
        # out_proj rows are ordered by head; local heads are contiguous -> plain row shard.
        self.out_proj, self.out_proj_ds = _dual_weight_rows(mesh_device, sd["out_proj.weight"].T.contiguous(), wd)

        # Decode program configs on local dims (same helper family as stage 02).
        rc = self.pol.resid_cores
        self.in_proj_pc = _dram_mm_cfg(TILE, self.hidden, self.n_proj_out, rc)
        self.in_proj_out_cfg = _width_shard(mesh_device, TILE, self.in_proj_pc.per_core_N * TILE * rc, rc)
        oc = self.pol.mamba_out_cores
        self.out_proj_pc = _dram_mm_cfg(TILE, self.inter, self.hidden, oc)
        self.z_shard_cfg = _width_shard(mesh_device, TILE, self.inter, oc)
        self.out_proj_out_cfg = _width_shard(mesh_device, TILE, self.out_proj_pc.per_core_N * TILE * oc, oc)
        self.in_proj_pc_1d = _mcast1d_cfg(mesh_device, TILE, self.hidden, self.n_proj_out)
        self.out_proj_pc_1d = _mcast1d_cfg(mesh_device, TILE, self.inter, self.hidden)
        self._prefill_pc_cache = {}

        # Depthwise conv weights, repacked to the local channel layout.
        w_conv = sd["conv1d.weight"].float().squeeze(1)  # (conv_dim_g, 4)
        taps_repack = conv_slices(w_conv.T.reshape(self.kernel, 1, 1, conv_dim_g))  # (4,1,1,TP*1536)
        self.conv_taps = [
            _shard(mesh_device, taps_repack[k].reshape(1, 1, 1, TP * self.conv_dim), dim=-1, dtype=dtype)
            for k in range(self.kernel)
        ]
        conv_block32 = torch.zeros(1, 1, TILE, TP * self.conv_dim)
        conv_block32[0, 0, TILE - self.kernel :, :] = taps_repack.reshape(self.kernel, TP * self.conv_dim)
        self.conv_block32 = _shard(mesh_device, conv_block32, dim=-1, dtype=dtype)
        bias_repack = conv_slices(sd["conv1d.bias"].float().reshape(1, 1, 1, conv_dim_g))
        self.conv_bias = _shard(mesh_device, bias_repack, dim=-1, dtype=dtype)

        # SSM parameters: per-head slices (heads contiguous per device).
        A = -torch.exp(sd["A_log"].float())
        self.A_row = _shard(mesh_device, A.reshape(1, 1, 1, heads_g), dim=-1, dtype=ttnn.float32)
        self.dt_bias_row = _shard(
            mesh_device, sd["dt_bias"].float().reshape(1, 1, 1, heads_g), dim=-1, dtype=ttnn.float32
        )
        D = sd["D"].float()
        self.D_row = _shard(
            mesh_device, D.repeat_interleave(self.head_dim).reshape(1, 1, 1, inter_g), dim=-1, dtype=dtype
        )
        self.gated_norm_weight = _shard(
            mesh_device, sd["norm.weight"].float().reshape(1, 1, 1, inter_g), dim=-1, dtype=dtype
        )

        # Local head -> head*P expansion selector (identical on every device).
        E = torch.zeros(self.heads, self.inter)
        for h in range(self.heads):
            E[h, h * self.head_dim : (h + 1) * self.head_dim] = 1.0
        self.expand_hp = _repl(mesh_device, E.reshape(1, 1, self.heads, self.inter), ttnn.float32)

        # Constant masks / helper matrices (shape-only; replicated).
        NEG_INF = -1e9
        l = self.CHUNK
        triu_l = torch.triu(torch.ones(l, l))
        self.triu_l = _repl(mesh_device, triu_l.reshape(1, 1, l, l), ttnn.float32)
        mask_l = torch.where(torch.tril(torch.ones(l, l)).bool(), 0.0, NEG_INF)
        self.mask_l_b = _repl(mesh_device, mask_l.reshape(1, 1, l, l), ttnn.bfloat16)

        cmax = self.max_chunks + 1
        triu_c = torch.triu(torch.ones(cmax, cmax))
        self.triu_c = _repl(mesh_device, triu_c.reshape(1, 1, cmax, cmax), ttnn.float32)
        mask_c = torch.where(torch.tril(torch.ones(cmax, cmax)).bool(), 0.0, NEG_INF)
        self.mask_c = _repl(mesh_device, mask_c.reshape(1, 1, cmax, cmax), ttnn.float32)
        place_u = torch.zeros(cmax - 1, cmax)
        place_u[torch.arange(cmax - 1), torch.arange(1, cmax)] = 1.0
        self.place_u = _repl(mesh_device, place_u.reshape(1, 1, cmax - 1, cmax), ttnn.float32)
        pad_front = torch.zeros(cmax, cmax - 1)
        pad_front[torch.arange(1, cmax), torch.arange(cmax - 1)] = 1.0
        self.pad_front_h = _repl(
            mesh_device, pad_front.reshape(1, 1, cmax, cmax - 1).repeat(1, self.heads, 1, 1), ttnn.float32
        )

        placers = {}
        for k in (1, 2, 3):
            p = torch.zeros(TILE, k)
            for i in range(k):
                p[TILE - k + i, i] = 1.0
            placers[k] = _repl(mesh_device, p.reshape(1, 1, TILE, k), dtype)
        self.tail_placers = placers
        sel3 = torch.zeros(3, TILE)
        for i in range(3):
            sel3[i, TILE - 3 + i] = 1.0
        self.sel_top3 = _repl(mesh_device, sel3.reshape(1, 1, 3, TILE), dtype)
        shift = torch.zeros(TILE, TILE)
        shift[torch.arange(TILE - 1), torch.arange(1, TILE)] = 1.0
        self.shift_up = _repl(mesh_device, shift.reshape(1, 1, TILE, TILE), dtype)
        self.shift_up_b = _repl(mesh_device, shift.reshape(1, 1, TILE, TILE).repeat(max_batch_size, 1, 1, 1), dtype)
        e31 = torch.zeros(TILE, 1)
        e31[TILE - 1, 0] = 1.0
        self.e31_col_b = _repl(mesh_device, e31.reshape(1, 1, TILE, 1).repeat(max_batch_size, 1, 1, 1), dtype)

        # Per-user persistent state, local slices (updated independently per device).
        # L1 placement (policy) keeps the per-step decayed-mul/add/typecast
        # traffic off DRAM; sized for small batches only (fp32 state is
        # 512 KB/user/device).
        state_mem = ttnn.L1_MEMORY_CONFIG if (self.pol.mamba_state_l1 and max_batch_size <= 8) else None
        self.conv_state = _repl(
            mesh_device, torch.zeros(max_batch_size, 1, TILE, self.conv_dim), dtype, memory_config=state_mem
        )
        self.ssm_state = _repl(
            mesh_device,
            torch.zeros(max_batch_size, self.groups, self.gw, self.state),
            ttnn.float32,
            memory_config=state_mem,
        )


class _AttentionMixerTP(_AttentionMixer):
    def __init__(self, sd, cfg, mesh_device, max_batch_size, paged_config, dtype, parent):
        self.mesh = mesh_device
        self.pol = parent.policy
        self.hifi4 = parent.hifi4
        self.hifi2 = parent.hifi2
        self.lofi = _ck(mesh_device, ttnn.MathFidelity.LoFi, False)
        self.proj_ck = self.lofi if self.pol.attn_lofi else self.hifi2
        self.dtype = dtype
        self.hidden = cfg.hidden_size

        heads_g = cfg.num_attention_heads  # 32
        kv_g = cfg.num_key_value_heads  # 2
        assert heads_g % TP == 0 and TP % kv_g == 0
        self.n_heads = heads_g // TP  # 8 local Q heads
        self.n_kv = 1  # 1 local KV head (each global KV head duplicated on TP/kv_g devices)
        self.head_dim = cfg.head_dim
        self.scale = self.head_dim**-0.5
        self.max_batch = max_batch_size
        self.paged = paged_config

        # Per-device packed [Q_local | K_local | V_local]; GQA order: KV head
        # (d * kv_g) // TP serves Q heads d*n_heads .. (d+1)*n_heads-1.
        wq = sd["q_proj.weight"].T.contiguous()  # (2688, 4096)
        wk = sd["k_proj.weight"].T.contiguous()  # (2688, 256)
        wv = sd["v_proj.weight"].T.contiguous()  # (2688, 256)
        hd = self.head_dim
        parts = []
        for d in range(TP):
            kv = (d * kv_g) // TP
            parts += [
                wq[:, d * self.n_heads * hd : (d + 1) * self.n_heads * hd],
                wk[:, kv * hd : (kv + 1) * hd],
                wv[:, kv * hd : (kv + 1) * hd],
            ]
        wqkv_cols = torch.cat(parts, dim=-1)
        self.qkv_dim = wqkv_cols.shape[1] // TP  # 1280
        wd = self.pol.attn_w_dtype
        self.wqkv, self.wqkv_ds = _dual_weight_tp(mesh_device, wqkv_cols, wd)
        # wo rows are ordered by Q head; local heads contiguous -> plain row shard.
        self.wo, self.wo_ds = _dual_weight_rows(mesh_device, sd["o_proj.weight"].T.contiguous(), wd)

        # Local paged KV cache: 1 KV head per device (half the global bytes).
        cache_shape = (paged_config.max_num_blocks, self.n_kv, paged_config.block_size, self.head_dim)
        self.kv_dtype = self.pol.kv_cache_dtype
        self.k_cache = _repl(mesh_device, torch.zeros(cache_shape), self.kv_dtype)
        self.v_cache = _repl(mesh_device, torch.zeros(cache_shape), self.kv_dtype)

        grid = mesh_device.compute_with_storage_grid_size()
        full_grid = ttnn.CoreCoord(8, 8)
        batch_grid = ttnn.num_cores_to_corerangeset(max_batch_size, full_grid, row_wise=True)
        self.kv_mem_cfg = ttnn.create_sharded_memory_config(
            shape=(((self.n_kv + TILE - 1) // TILE) * TILE, self.head_dim),
            core_grid=batch_grid,
            strategy=ttnn.ShardStrategy.HEIGHT,
            orientation=ttnn.ShardOrientation.ROW_MAJOR,
            use_height_and_width_as_shard_shape=True,
        )
        padded_heads = ((self.n_heads + TILE - 1) // TILE) * TILE
        self.sdpa_out_mem_cfg = ttnn.create_sharded_memory_config(
            shape=(padded_heads, self.head_dim),
            core_grid=batch_grid,
            strategy=ttnn.ShardStrategy.HEIGHT,
            orientation=ttnn.ShardOrientation.ROW_MAJOR,
            use_height_and_width_as_shard_shape=True,
        )
        self.sdpa_grid = self.pol.sdpa_grid or (grid.x, grid.y)

        rc = self.pol.resid_cores
        self.xqkv_pc = _dram_mm_cfg(TILE, self.hidden, self.qkv_dim, rc)
        self.xqkv_out_cfg = _width_shard(mesh_device, TILE, self.xqkv_pc.per_core_N * TILE * rc, rc)
        wc = min(self.pol.attn_wo_cores, self.n_heads * hd // TILE)
        self.wo_pc = _dram_mm_cfg(TILE, self.n_heads * hd, self.hidden, wc)
        self.wo_out_cfg = _width_shard(mesh_device, TILE, self.wo_pc.per_core_N * TILE * wc, wc)
        self.xqkv_pc_1d = _mcast1d_cfg(mesh_device, TILE, self.hidden, self.qkv_dim)
        self.wo_pc_1d = _mcast1d_cfg(mesh_device, TILE, self.n_heads * hd, self.hidden)
        self._prefill_pc_cache = {}


class _MoEMixerTP(_MoEMixer):
    def __init__(self, sd, cfg, mesh_device, max_batch_size, dtype, parent):
        if cfg.n_group != 1 or cfg.topk_group != 1:
            raise ValueError("group-limited routing (n_group>1) is not supported; target config uses n_group=1")
        if cfg.moe_latent_size is not None:
            raise ValueError("moe_latent_size is not supported; target config uses None")
        self.mesh = mesh_device
        self.pol = parent.policy
        self.hifi4 = parent.hifi4
        self.hifi2 = parent.hifi2
        self.lofi = _ck(mesh_device, ttnn.MathFidelity.LoFi, False)
        self.expert_ck = self.lofi if self.pol.moe_lofi else self.hifi2
        self.dtype = dtype
        self.hidden = cfg.hidden_size
        self.E = cfg.n_routed_experts
        self.top_k = cfg.num_experts_per_tok
        self.inter = cfg.moe_intermediate_size  # global 1856 (documentation)
        # Stage-02 pads 1856 -> 1920 for clean sparse grids; 1920 divides by
        # TP=4 exactly -> 480/device (15-tile grid), no extra padding added.
        inter_pad_g = -(-(self.inter // TILE) // 4) * 4 * TILE  # 1920
        assert inter_pad_g % TP == 0
        self.inter_pad = inter_pad_g // TP  # 480 per device (used by _experts)
        self.shared_inter = cfg.moe_shared_expert_intermediate_size  # 3712
        sc = parent.policy.shared_down_cores
        shared_pad_g = -(-(self.shared_inter // TILE) // sc) * sc * TILE  # 3840
        assert shared_pad_g % TP == 0
        self.shared_pad = shared_pad_g // TP  # 960 per device
        self.norm_topk = cfg.norm_topk_prob
        self.route_scale = cfg.routed_scaling_factor

        # Router: replicated. Identical replicated input + identical weights
        # -> bitwise-identical top-k / sel masks on every device, preserving
        # the exact static nnz=top_k batch-1 sparse contract per device.
        self.router_dtype = ttnn.bfloat16 if parent.policy.router_bf16 else ttnn.float32
        self.gate_w = _repl(mesh_device, sd["gate.weight"].float().T.contiguous(), self.router_dtype)
        self.gate_bias = _repl(
            mesh_device, sd["gate.e_score_correction_bias"].float().reshape(1, 1, 1, self.E), ttnn.float32
        )
        self.gate_pc = _mcast1d_cfg(mesh_device, TILE, self.hidden, self.E, cores=4, in0_block_w=12)

        def pad_last(t, size):
            out = torch.zeros(*t.shape[:-1], size, dtype=t.dtype)
            out[..., : t.shape[-1]] = t
            return out

        def pad_mid(t, size):
            out = torch.zeros(*t.shape[:-2], size, t.shape[-1], dtype=t.dtype)
            out[..., : t.shape[-2], :] = t
            return out

        ed = self.pol.moe_expert_dtype
        self.hidden_pad = self.pol.moe_down_npad * TILE if self.pol.moe_down_npad else self.hidden
        up = pad_last(sd["experts.up_proj"].transpose(-1, -2).contiguous(), inter_pad_g)
        down = pad_mid((sd["experts.down_proj"] * self.route_scale).transpose(-1, -2).contiguous(), inter_pad_g)
        down = pad_last(down, self.hidden_pad)

        def fp(t):
            return f"{float(t.float().flatten()[::65537].sum()):+.5e}".replace("+", "p").replace("-", "m")

        # up: column-parallel on the padded intermediate; down: row-parallel.
        self.up_w = _shard(
            mesh_device,
            up.unsqueeze(0),
            dim=-1,
            dtype=ed,
            cache=_weight_cache_path(f"tp4_moe_up{inter_pad_g}_{fp(up)}", ed),
        )
        self.down_w = _shard(
            mesh_device,
            down.unsqueeze(0),
            dim=-2,
            dtype=ed,
            cache=_weight_cache_path(f"tp4_moe_down{inter_pad_g}_{self.hidden_pad}s_{fp(down)}", ed),
        )

        sh = self.pol.moe_shared_dtype
        shared_up = pad_last(sd["shared_experts.up_proj.weight"].T.contiguous(), shared_pad_g)
        shared_down = pad_mid(sd["shared_experts.down_proj.weight"].T.contiguous(), shared_pad_g)
        self.shared_up, self.shared_up_ds = _dual_weight_tp(mesh_device, shared_up, sh)
        self.shared_down, self.shared_down_ds = _dual_weight_rows(mesh_device, shared_down, sh)

        rc = self.pol.resid_cores
        self.shared_up_pc = _dram_mm_cfg(TILE, self.hidden, self.shared_pad, rc)
        self.shared_up_out_cfg = _width_shard(mesh_device, TILE, self.shared_up_pc.per_core_N * TILE * rc, rc)
        sc = self.pol.shared_down_cores
        self.shared_down_pc = _dram_mm_cfg(TILE, self.shared_pad, self.hidden, sc)
        self.shared_mid_cfg = _width_shard(mesh_device, TILE, self.shared_pad, sc)
        self.shared_down_out_cfg = _width_shard(mesh_device, TILE, self.shared_down_pc.per_core_N * TILE * sc, sc)
        self.shared_up_pc_1d = _mcast1d_cfg(mesh_device, TILE, self.hidden, self.shared_pad)
        self.shared_down_pc_1d = _mcast1d_cfg(mesh_device, TILE, self.shared_pad, self.hidden)
        self.grid = mesh_device.compute_with_storage_grid_size()
        self._prefill_pc_cache = {}

        self.max_batch = max_batch_size
        if max_batch_size < TILE:
            mask = torch.zeros(1, 1, TILE, 1)
            mask[0, 0, :max_batch_size, 0] = 1.0
            self.batch_mask = _repl(mesh_device, mask, ttnn.float32)
        else:
            self.batch_mask = None
        if self.pol.moe_combine_matmul:
            self._init_combine_consts()  # replicated (constants are identical per device)

        if self.pol.moe_ep_prefill:
            # Prefill-only expert-parallel weight copies: experts sharded
            # across devices, full (padded) intermediate per expert. The
            # replicated router output is projected to the device's local
            # expert columns with a sharded identity selector, so the same
            # SPMD program computes each device's local-expert partial.
            self.E_local = self.E // TP
            self.inter_pad_g = self.inter_pad * TP  # 1920 (full padded inter)
            self.ep_up_w = _shard(
                mesh_device,
                up.unsqueeze(0),
                dim=1,
                dtype=ed,
                cache=_weight_cache_path(f"ep4_moe_up{inter_pad_g}_{fp(up)}", ed),
            )
            self.ep_down_w = _shard(
                mesh_device,
                down.unsqueeze(0),
                dim=1,
                dtype=ed,
                cache=_weight_cache_path(f"ep4_moe_down{inter_pad_g}_{self.hidden_pad}s_{fp(down)}", ed),
            )
            self.ep_sel = _shard(
                mesh_device, torch.eye(self.E).reshape(1, 1, self.E, self.E), dim=-1, dtype=ttnn.float32
            )
            # Sentinel: a 32-token group can route zero tokens to a device's
            # 32 local experts (short/padded prompts). Bias local expert 0
            # into every group's union so the sparse ops always see >=1
            # active expert; its combine weight stays 0 for tokens that did
            # not select it, so the contribution is exactly zero (BFP8/BFP4
            # encode no NaN/Inf — the same argument the combine relies on).
            one0 = torch.zeros(1, 1, 1, self.E_local)
            one0[..., 0] = 1.0
            self.ep_bias0 = _repl(mesh_device, one0, ttnn.float32)
            self._init_ep_combine_consts()

    def _init_ep_combine_consts(self):
        """Local-expert (E_local) version of _init_combine_consts: the routed
        combine over the device's 32 local experts is one matmul
        `A @ view(down, (1,1,E_local*32,hidden_pad))` with
        `A = (w_local @ R) * IdMask` (see the parent's docstring)."""
        El, T = self.E_local, TILE
        R = torch.zeros(El, El * T)
        for e in range(El):
            R[e, e * T : (e + 1) * T] = 1.0
        ident = torch.eye(T).repeat(1, El)
        rep = ttnn.ReplicateTensorToMesh(self.mesh)
        self.ep_combine_R = ttnn.as_tensor(
            R.reshape(1, 1, El, El * T),
            dtype=self.dtype,
            layout=ttnn.TILE_LAYOUT,
            device=self.mesh,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            mesh_mapper=rep,
        )
        self.ep_combine_mask = ttnn.as_tensor(
            ident.reshape(1, 1, T, El * T),
            dtype=self.dtype,
            layout=ttnn.TILE_LAYOUT,
            device=self.mesh,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            mesh_mapper=rep,
        )
        self.ep_combine_wrep_pc = _mcast1d_cfg(self.mesh, TILE, El, El * T)
        ibw = min(self.pol.moe_combine_ibw, El)  # K = E_local tiles
        self.ep_combine_pc = _mcast1d_cfg(self.mesh, TILE, El * T, self.hidden_pad, in0_block_w=ibw)

    def _experts(self, x_rows, weights, sel, T, nnz=None, decode=False):
        """Prefill dispatches to the expert-parallel weights when enabled;
        decode always uses the inherited TP path (static-nnz contract)."""
        if decode or not self.pol.moe_ep_prefill:
            return super()._experts(x_rows, weights, sel, T, nnz=nnz, decode=decode)
        return self._experts_ep(x_rows, weights, sel, T)

    def _experts_ep(self, x_rows, weights, sel, T):
        G = T // TILE
        ad = self.pol.moe_act_dtype
        # Emitted-partial floor: mixer contract pins the routed output to
        # >= BFP8 even with BFP4 internal intermediates (see _experts in
        # optimized_decoder.py and AUTODEBUG_c04.md).
        out_d = ttnn.bfloat8_b if ad == ttnn.bfloat4_b else ad
        x4 = ttnn.reshape(x_rows, (1, G, TILE, self.hidden))

        # Project the replicated dense-E router outputs onto the device's
        # local expert columns (exact 0/1 selection; fp32 + fp32-acc).
        sel_l = ttnn.matmul(sel, self.ep_sel, compute_kernel_config=self.hifi4, dtype=ttnn.float32)
        sel_l = ttnn.add(sel_l, self.ep_bias0)  # sentinel: >=1 active local expert per group
        w_l = ttnn.matmul(weights, self.ep_sel, compute_kernel_config=self.hifi4, dtype=ttnn.float32)

        sg = ttnn.reshape(sel_l, (1, G, TILE, self.E_local))
        union = ttnn.max(sg, dim=2, keepdim=True)  # (1,G,1,E_local) exact 0/1
        sparsity = ttnn.typecast(
            ttnn.to_layout(ttnn.permute(union, (0, 2, 1, 3)), ttnn.ROW_MAJOR_LAYOUT), ttnn.bfloat16
        )
        if G > 1:
            expert_union = ttnn.max(union, dim=1, keepdim=True)
            expert_union = ttnn.typecast(ttnn.to_layout(expert_union, ttnn.ROW_MAJOR_LAYOUT), ttnn.bfloat16)
        else:
            expert_union = sparsity

        up = ttnn.sparse_matmul(
            x4,
            self.ep_up_w,
            sparsity=sparsity,
            nnz=None,  # local nonzero count varies per device
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            output_tile=ttnn.Tile([TILE, TILE]),
            program_config=self._sparse_pc(TILE, self.inter_pad_g, self.pol.moe_ep_up, self.hidden),
            dtype=ad,
        )  # (1,G,1,E_local,32,inter_pad_g)
        act = ttnn.unary_chain(
            up, [ttnn.UnaryWithParam(ttnn.UnaryOpType.RELU), ttnn.UnaryWithParam(ttnn.UnaryOpType.SQUARE)]
        )
        if G == 1:
            act = ttnn.reshape(act, (1, self.E_local, T, self.inter_pad_g))
        else:
            act = ttnn.reshape(act, (G, self.E_local, TILE, self.inter_pad_g))
            act = ttnn.permute(act, (1, 0, 2, 3))
            act = ttnn.reshape(act, (1, self.E_local, T, self.inter_pad_g))

        down = ttnn.sparse_matmul(
            act,
            self.ep_down_w,
            sparsity=expert_union,
            nnz=None,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            output_tile=ttnn.Tile([TILE, TILE]),
            is_input_a_sparse=True,
            program_config=self._sparse_pc(
                T, self.hidden_pad, self.pol.moe_ep_down, self.inter_pad_g, allow_wide_ob=False
            ),
            dtype=ad,
        )
        down = ttnn.reshape(down, (1, self.E_local, T, self.hidden_pad))

        if self.pol.moe_combine_matmul and G == 1 and T == TILE:
            wt = ttnn.typecast(w_l, self.dtype)
            wrep = ttnn.matmul(
                wt,
                self.ep_combine_R,
                compute_kernel_config=self.hifi2,
                dtype=self.dtype,
                program_config=self.ep_combine_wrep_pc,
                memory_config=ttnn.L1_MEMORY_CONFIG,
            )
            A = ttnn.multiply(wrep, self.ep_combine_mask, memory_config=ttnn.L1_MEMORY_CONFIG)
            downv = ttnn.reshape(down, (1, 1, self.E_local * T, self.hidden_pad))
            routed = ttnn.matmul(
                A,
                downv,
                compute_kernel_config=self.combine_ck if self.pol.moe_combine_matmul else self.hifi2,
                dtype=out_d,
                program_config=self.ep_combine_pc,
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
            )
        else:
            w_e = ttnn.permute(ttnn.reshape(ttnn.typecast(w_l, self.dtype), (1, T, self.E_local, 1)), (0, 2, 1, 3))
            routed = ttnn.multiply(down, w_e)  # (1,E_local,T,hidden_pad)
            routed = ttnn.sum(routed, dim=1, keepdim=True)
            if routed.dtype != out_d:
                routed = ttnn.typecast(routed, out_d)
        if self.hidden_pad != self.hidden:
            routed = ttnn.slice(routed, (0, 0, 0, 0), (1, 1, T, self.hidden))
        return routed


# ---------------------------------------------------------------------------
# Decoder
# ---------------------------------------------------------------------------


class MultichipDecoder(LightweightModule):
    """TP=4 decoder layer on the 1x4 ring; same public prefill/decode/paged-KV
    contract as OptimizedDecoder, with replicated mesh activations."""

    @classmethod
    def from_state_dict(
        cls,
        state_dict,
        *,
        hf_config,
        layer_idx,
        mesh_device,
        max_batch_size=1,
        max_seq_len=4096,
        paged_config=None,
        dtype=ttnn.bfloat16,
        policy=None,
        ccl=None,
        **kwargs,
    ):
        return cls(
            state_dict,
            hf_config=hf_config,
            layer_idx=layer_idx,
            mesh_device=mesh_device,
            max_batch_size=max_batch_size,
            max_seq_len=max_seq_len,
            paged_config=paged_config or PagedCacheConfig(),
            dtype=dtype,
            policy=policy or MultichipPolicy(),
            ccl=ccl,
        )

    def __init__(
        self,
        state_dict,
        *,
        hf_config,
        layer_idx,
        mesh_device,
        max_batch_size,
        max_seq_len,
        paged_config,
        dtype,
        policy,
        ccl=None,
    ):
        assert (
            tuple(mesh_device.shape) == MESH_SHAPE
        ), f"MultichipDecoder targets the {MESH_SHAPE} QuietBox2 ring, got {tuple(mesh_device.shape)}"
        self.mesh_device = mesh_device
        self.hidden_size = hf_config.hidden_size
        self.layer_idx = layer_idx
        self.kind = hf_config.layers_block_type[layer_idx]
        self.eps = hf_config.layer_norm_epsilon
        self.policy = policy
        self.hifi4 = _ck(mesh_device, ttnn.MathFidelity.HiFi4, True)
        self.hifi2 = _ck(mesh_device, ttnn.MathFidelity.HiFi2, False)
        self.ccl = ccl or get_ccl_manager(mesh_device)
        self.decode_ar_links = 1
        # Prefill links come from the policy (default 1/1): num_links=2
        # reduce_scatter->all_gather composites intermittently corrupt (or
        # NaN) devices 1/3 on this BH ring on every other call; num_links=1
        # measured stable over 32 repeated calls across shapes
        # (doc/multichip_decoder/work_log.md step 6, stage 03). Do not raise
        # either link count without tests/repro_rs_ag_links2_corruption.py
        # passing at that setting.
        self._ar_bufs = {}

        self.resid_mem_cfg = _width_shard(mesh_device, TILE, self.hidden_size, policy.resid_cores)
        self.norm_pc = _sharded_norm_pc(mesh_device, self.hidden_size, policy.resid_cores)
        w_norm = state_dict["norm.weight"]
        self.norm_weight_rm = _repl(
            mesh_device, w_norm.reshape(1, 1, -1, TILE), ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT
        )
        self.norm_weight = _repl(mesh_device, w_norm.reshape(1, 1, 1, -1), ttnn.bfloat16)

        mixer_sd = {k[len("mixer.") :]: v for k, v in state_dict.items() if k.startswith("mixer.")}
        if self.kind == "mamba":
            self.mixer = _MambaMixerTP(mixer_sd, hf_config, mesh_device, max_batch_size, max_seq_len, dtype, self)
        elif self.kind == "attention":
            self.mixer = _AttentionMixerTP(mixer_sd, hf_config, mesh_device, max_batch_size, paged_config, dtype, self)
        elif self.kind == "moe":
            self.mixer = _MoEMixerTP(mixer_sd, hf_config, mesh_device, max_batch_size, dtype, self)
        else:
            raise ValueError(f"Unsupported layer kind {self.kind!r} at layer {layer_idx}")

        if policy.ar_persistent:
            # The MoE mixer emits BFP8 partials regardless of the CCL policy;
            # attention/mamba emit the payload dtype selected by the policy.
            pay = ttnn.bfloat8_b if self.kind == "moe" else (ttnn.bfloat8_b if policy.ccl_bfp8_decode else dtype)
            self._alloc_ar_buf(max_batch_size, pay)

    # -- collectives --------------------------------------------------------

    def _alloc_ar_buf(self, rows, dtype):
        """Preallocate the persistent decode all-gather output at init time
        (allocating lazily would put a host `ttnn.as_tensor` inside the
        runtime pass — caught by the no-host-fallback audit)."""
        buf = ttnn.as_tensor(
            torch.zeros(TP, 1, rows, self.hidden_size),
            dtype=dtype,
            layout=ttnn.TILE_LAYOUT,
            device=self.mesh_device,
            memory_config=ttnn.L1_MEMORY_CONFIG,
            mesh_mapper=ttnn.ReplicateTensorToMesh(self.mesh_device),
        )
        self._ar_bufs[((1, 1, rows, self.hidden_size), dtype)] = buf

    def _ar_out_buf(self, t):
        """Preallocated persistent AG output for this payload, or None."""
        return self._ar_bufs.get((tuple(t.shape), t.dtype))

    def _all_reduce_decode(self, t):
        """Latency path: stack the 4 K-partials on dim 0, reduce locally."""
        pay = ttnn.bfloat8_b if self.policy.ccl_bfp8_decode else None
        if t.is_sharded():
            t = ttnn.to_memory_config(t, ttnn.L1_MEMORY_CONFIG, dtype=pay)
        elif pay is not None and t.dtype != pay:
            t = ttnn.typecast(t, pay)
        rows = t.shape[2]
        buf = self._ar_out_buf(t) if self.policy.ar_persistent else None
        kw = {"persistent_output_tensor": buf} if buf is not None else {}
        g = ttnn.experimental.all_gather_async(
            t,
            dim=0,
            cluster_axis=1,
            mesh_device=self.mesh_device,
            topology=ttnn.Topology.Ring,
            multi_device_global_semaphore=self.ccl.get_ag_ping_pong_semaphore(),
            num_links=self.decode_ar_links,
            memory_config=ttnn.L1_MEMORY_CONFIG,
            barrier_semaphore=self.ccl.get_barrier_semaphore(),
            **kw,
        )
        r = ttnn.experimental.fast_reduce_nc(g, dims=[0], output=None, memory_config=ttnn.L1_MEMORY_CONFIG)
        if r.shape[2] != rows:
            # fast_reduce_nc returns the tile-padded row count; restore Bt.
            r = ttnn.slice(r, (0, 0, 0, 0), (1, 1, rows, r.shape[3]))
        return r

    def _all_reduce_prefill(self, t):
        """Bandwidth path: reduce-scatter + all-gather on the hidden dim."""
        if self.policy.ccl_bfp8_prefill and t.dtype != ttnn.bfloat8_b:
            t = ttnn.typecast(t, ttnn.bfloat8_b)
        rows = t.shape[2]
        rows_pad = ((rows + TILE - 1) // TILE) * TILE
        padded = rows_pad != rows
        if padded:
            t = ttnn.pad(t, [(0, 0), (0, 0), (0, rows_pad - rows), (0, 0)], value=0.0)
        s = ttnn.experimental.reduce_scatter_minimal_async(
            t,
            dim=3,
            multi_device_global_semaphore=self.ccl.get_rs_ping_pong_semaphore(),
            num_links=self.policy.prefill_rs_links,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            topology=ttnn.Topology.Ring,
            cluster_axis=1,
            barrier_semaphore=self.ccl.get_barrier_semaphore(),
        )
        out = ttnn.experimental.all_gather_async(
            s,
            dim=3,
            cluster_axis=1,
            mesh_device=self.mesh_device,
            topology=ttnn.Topology.Ring,
            multi_device_global_semaphore=self.ccl.get_ag_ping_pong_semaphore(),
            num_links=self.policy.prefill_ag_links,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            barrier_semaphore=self.ccl.get_barrier_semaphore(),
        )
        if padded:
            out = ttnn.slice(out, (0, 0, 0, 0), (out.shape[0], out.shape[1], rows, out.shape[3]))
        return out

    # -- forward -------------------------------------------------------------

    def prefill_forward(self, hidden_states, *, user_id=0, page_table=None, chunk_start_idx=0, user_ids=None):
        residual = hidden_states
        normed = ttnn.rms_norm(
            hidden_states, weight=self.norm_weight, epsilon=self.eps, compute_kernel_config=self.hifi4
        )
        out = self.mixer.prefill(
            normed, user_id=user_id, page_table=page_table, chunk_start_idx=chunk_start_idx, user_ids=user_ids
        )
        out = self._all_reduce_prefill(out)
        return ttnn.add(residual, out)

    def decode_forward(self, hidden_states, *, cur_pos_tensor=None, page_table=None):
        xs = (
            hidden_states
            if hidden_states.memory_config() == self.resid_mem_cfg
            else ttnn.to_memory_config(hidden_states, self.resid_mem_cfg)
        )
        normed = ttnn.rms_norm(
            xs,
            weight=self.norm_weight_rm,
            epsilon=self.eps,
            program_config=self.norm_pc,
            memory_config=self.resid_mem_cfg,
            compute_kernel_config=self.hifi4,
        )
        out = self.mixer.decode(normed, cur_pos_tensor=cur_pos_tensor, page_table=page_table)
        out = self._all_reduce_decode(out)
        out = ttnn.to_memory_config(out, self.resid_mem_cfg)
        res = ttnn.add(xs, out)
        if self.policy.resid_sharded_io:
            # Inter-layer residual contract: replicated width-sharded L1
            # (resid_cores grid) — stacked layers skip both boundary
            # conversions; entry accepts either layout.
            return res
        return ttnn.to_memory_config(res, ttnn.DRAM_MEMORY_CONFIG)

    def forward(self, *args, mode="decode", **kwargs):
        if mode == "prefill":
            return self.prefill_forward(*args, **kwargs)
        return self.decode_forward(*args, **kwargs)
