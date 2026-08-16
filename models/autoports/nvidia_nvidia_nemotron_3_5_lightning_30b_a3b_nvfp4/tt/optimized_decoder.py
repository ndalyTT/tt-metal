# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""Optimized TTNN decoder layer for nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-NVFP4.

Same public contract as ``functional_decoder.FunctionalDecoder`` (see that module
for the full prefill/decode/paged-cache documentation), optimized for warmed
traced decode and prefill on a 1x1 Blackhole mesh:

- decode residual stream width-sharded in L1 with a sharded RMSNorm;
- decode projection matmuls per measured winner: DRAM-sharded (12 bank cores)
  for the mamba projections, 1D mcast for the BFP4 attention projections and
  the MoE shared expert;
- named precision policy (``OptPolicy``): BFP4+LoFi attention and mamba
  projection weights and MoE expert/shared weights, BFP8 KV cache, BFP8 MoE
  expert intermediates, fp32 kept for the router and the Mamba dt/decay paths;
- Mamba2 SSM state stored in a transposed group-width layout ``(B, G, hpg*P, N)``
  so decode runs group-level matmuls with no per-head repeat_interleave /
  tiny-tile reshapes and the decay is a fast column broadcast; the
  depthwise-conv window slice is replaced by zero-padded taps;
- MoE sparse expert path (ttnn.sparse_matmul): exact static nnz=top_k for
  batch-1 decode via the scatter-sel sparsity mask, nnz=None otherwise;
  device-grid-aware program configs, expert width padded 1856->1920 and down
  output 2688->2816 for clean core grids (mathematically inert), decode skips
  the G=1 permute;
- prefill: explicit batched-matmul program configs for the SSD matmuls, 2D
  mcast configs for large projections (M sliced to <=2048 rows), HiFi2 SDPA.

Weight-layout notes vs functional:
- ssm_state is (B, G, hpg*P, N) fp32 (transposed group-width); prefill converts
  its final per-head chunk state with one rank-4 permute per user.
- MoE expert weights are zero-padded on the intermediate dim (1856->1920);
  padded columns produce exact zeros through relu^2 and padded down rows are
  zero, so outputs are unchanged.
"""

import math
import os
from dataclasses import dataclass

from loguru import logger

import ttnn
from models.autoports.nvidia_nvidia_nemotron_3_5_lightning_30b_a3b_nvfp4.tt.functional_decoder import PagedCacheConfig
from models.common.lightweightmodule import LightweightModule

TILE = 32
NEG_INF = -1e9


# ---------------------------------------------------------------------------
# Precision / geometry policy
# ---------------------------------------------------------------------------


@dataclass
class OptPolicy:
    """Named precision & geometry policy for the optimized decoder.

    Defaults are the selected policy; the bench harness sweeps candidates.
    """

    # -- dtypes ------------------------------------------------------------
    attn_w_dtype: object = None  # ttnn.bfloat8_b default (set in __post_init__)
    kv_cache_dtype: object = None  # ttnn.bfloat8_b
    mamba_w_dtype: object = None  # ttnn.bfloat8_b
    moe_expert_dtype: object = None  # ttnn.bfloat4_b
    moe_shared_dtype: object = None  # ttnn.bfloat4_b
    moe_act_dtype: object = None  # ttnn.bfloat8_b (sparse expert intermediates)

    # -- fidelities (True -> LoFi for that matmul group) ---------------------
    attn_lofi: bool = True
    mamba_proj_lofi: bool = True
    moe_lofi: bool = True

    # -- decode geometry -----------------------------------------------------
    resid_cores: int = 28  # width-shard cores over hidden 84 tiles: 12/21/28/42
    attn_wo_cores: int = 32  # concat-heads output grid (one core per Q head)
    mamba_out_cores: int = 16  # out_proj in0 grid over 128 tiles
    shared_down_cores: int = 30  # shared-expert down in0 grid over 120 tiles
    sdpa_grid: tuple = None  # None -> full device grid
    # dense decode matmul style: "ds" (DRAM-sharded, 12 bank cores on BH) or
    # "1d" (1D mcast over many cores with interleaved weights). Measured: ds
    # wins for mamba (BFP8 weights, 81% DRAM util on 12 cores); 1d wins for
    # the BFP4 attention projections (147->138 us) and the MoE shared expert.
    dense_style: str = "ds"
    attn_1d: bool = True
    moe_shared_1d: bool = True
    # sparse matmul geometry: (cores, in0_block_w) per role; cores=0 -> max grid
    moe_up_dec: tuple = (0, 12)
    moe_down_dec: tuple = (0, 12)
    moe_up_pf: tuple = (0, 12)
    moe_down_pf: tuple = (0, 12)
    moe_fused_relu: bool = False  # rejected: relu fused into sparse_matmul is
    # applied before full K accumulation on this path (decode PCC 0.9996->0.9947)
    moe_sparse_osw: int = 0  # 0 = auto (largest divisor of per_core_N <= 4)
    moe_sparse_full_outblock: bool = True
    moe_dec_l1: bool = True  # L1 vs DRAM for decode expert intermediates
    moe_seq_chunk: int = 32  # prefill token rows per sparse-matmul call
    moe_static_nnz: bool = True  # exact nnz=top_k for batch-1 decode traces
    moe_down_npad: int = 88  # pad down output width to this many tiles (0=off):
    # 88 = 11x8 core grid with per_core_N=1 (avoids the buggy wide out_block)
    router_bf16: bool = False
    # -- stage-04 (optimized multichip) knobs; defaults preserve stage-02/03
    # behavior so earlier single-chip evidence stays valid.
    moe_combine_matmul: bool = False  # routed-expert combine as one matmul
    # (A @ view(down)) instead of the dense-over-E multiply + expert-sum pair
    moe_combine_lofi: bool = False  # LoFi vs HiFi2 for the combine matmul
    moe_combine_ibw: int = 16  # in0_block_w for the combine matmul (K=E tiles)
    router_l1: bool = False  # anchor router logits (and the inheriting
    # sigmoid/topk/scatter chain) in L1 instead of DRAM interleaved
    router_hifi2: bool = False  # HiFi2 (no fp32 acc) for the gate matmul
    # instead of HiFi4+fp32acc (tt-perf-report row advice)
    mamba_state_l1: bool = False  # persistent conv/SSM state in L1 (batch<=8)

    def __post_init__(self):
        if self.attn_w_dtype is None:
            # BFP4 attention weights: real-weight PCC 0.99997 prefill /
            # 0.99999 decode, same speed as BFP8 on the 12-core DRAM-sharded
            # matmul, half the weight DRAM traffic/footprint.
            self.attn_w_dtype = ttnn.bfloat4_b
        if self.kv_cache_dtype is None:
            self.kv_cache_dtype = ttnn.bfloat8_b
        if self.mamba_w_dtype is None:
            # BFP4 mamba projections: real-checkpoint PCC 0.99952-0.99986 and
            # 373 vs 381 us/step vs BFP8 in the precision-locked geometry cross
            # (both dense styles measured under both dtypes). Synthetic-weight
            # PCC is ~0.989 (diagnostic; see the kind-specific synthetic bar in
            # the tests) - per OPT-012 the real-weight win selects the policy.
            self.mamba_w_dtype = ttnn.bfloat4_b
        if self.moe_expert_dtype is None:
            self.moe_expert_dtype = ttnn.bfloat4_b
        if self.moe_shared_dtype is None:
            self.moe_shared_dtype = ttnn.bfloat4_b
        if self.moe_act_dtype is None:
            self.moe_act_dtype = ttnn.bfloat8_b


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _ck(mesh_device, fidelity, fp32acc):
    return ttnn.init_device_compute_kernel_config(
        mesh_device.arch(),
        math_fidelity=fidelity,
        math_approx_mode=False,
        fp32_dest_acc_en=fp32acc,
        packer_l1_acc=True,
    )


def _ar_payload_dtype(pol, default):
    """Decode output-projection dtype: BFP8 when the multichip policy carries a
    BFP8 all-reduce payload (the projection writes the payload dtype directly,
    so no extra typecast op sits in front of the collective)."""
    return ttnn.bfloat8_b if getattr(pol, "ccl_bfp8_decode", False) else default


def _to_dev(mesh_device, torch_tensor, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, memory_config=None, cache=None):
    kw = {}
    if cache is not None:
        kw["cache_file_name"] = cache
    return ttnn.as_tensor(
        torch_tensor,
        dtype=dtype,
        layout=layout,
        device=mesh_device,
        memory_config=memory_config or ttnn.DRAM_MEMORY_CONFIG,
        **kw,
    )


def _reshape_big(x, shape):
    """Reshape via a row-major round trip for large tensors.

    ReshapeView on TILE tensors runs at ~40 GB/s effective; untilize +
    row-major view + tilize measured ~2.6x faster for the multi-MB SSD
    reshuffles. All call sites are row-major-view-safe splits/merges of
    tile-aligned dims. Small tensors keep the single-op reshape.
    """
    numel = 1
    for d in x.shape:
        numel *= d
    if numel < (1 << 21):
        return ttnn.reshape(x, shape)
    r = ttnn.to_layout(x, ttnn.ROW_MAJOR_LAYOUT)
    r = ttnn.reshape(r, shape)
    return ttnn.to_layout(r, ttnn.TILE_LAYOUT)


def _pad_seq(x, target_len, dim=2):
    if x.shape[dim] == target_len:
        return x
    spec = [(0, 0)] * 4
    spec[dim] = (0, target_len - x.shape[dim])
    return ttnn.pad(x, spec, value=0.0)


def _find_largest_divisor(n, max_divisor=8):
    for d in range(max_divisor, 0, -1):
        if n % d == 0:
            return d
    return 1


def _grid_for_cores(num_cores, grid):
    """Rectangular CoreGrid with exactly num_cores inside the device grid."""
    for rows in range(grid.y, 0, -1):
        if num_cores % rows == 0 and num_cores // rows <= grid.x:
            return ttnn.CoreGrid(y=rows, x=num_cores // rows)
    raise AssertionError(f"no rectangular grid with {num_cores} cores inside {grid.x}x{grid.y}")


def _width_shard(mesh_device, rows, width, num_cores):
    """L1 width-sharded memory config: `width` split over num_cores (must divide in tiles)."""
    grid = mesh_device.compute_with_storage_grid_size()
    wt = width // TILE
    assert wt % num_cores == 0, f"{wt} tiles not divisible by {num_cores} cores"
    return ttnn.create_sharded_memory_config(
        shape=(rows, width // num_cores),
        core_grid=_grid_for_cores(num_cores, grid),
        strategy=ttnn.ShardStrategy.WIDTH,
        orientation=ttnn.ShardOrientation.ROW_MAJOR,
        use_height_and_width_as_shard_shape=True,
    )


def _dram_sharded_weight_cfg(mesh_device, k, n):
    """DRAM width-sharded weight memory config for DRAM-sharded decode matmuls."""
    dram_size = mesh_device.dram_grid_size()
    dram_grid = ttnn.CoreRangeSet(
        {ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(dram_size.x - 1, dram_size.y - 1))}
    )
    padded_n = math.ceil(n / (TILE * dram_size.x)) * (TILE * dram_size.x)
    shard_spec = ttnn.ShardSpec(dram_grid, (k, padded_n // dram_size.x), ttnn.ShardOrientation.ROW_MAJOR)
    return ttnn.MemoryConfig(ttnn.TensorMemoryLayout.WIDTH_SHARDED, ttnn.BufferType.DRAM, shard_spec)


def _dram_mm_cfg(m, k, n, num_cores, in0_block_w=None):
    """DRAM-sharded decode matmul program config (in0 width-sharded on num_cores)."""
    kt_per_core = k // (TILE * num_cores)
    return ttnn.MatmulMultiCoreReuseMultiCastDRAMShardedProgramConfig(
        in0_block_w=in0_block_w or _find_largest_divisor(kt_per_core),
        per_core_M=math.ceil(m / TILE),
        per_core_N=math.ceil(n / (TILE * num_cores)),
        fused_activation=None,
    )


def _bmm_cfg(mesh_device, batches, m, k, n, in0_block_w=None, out_subblock_w=None):
    """Batched-matmul program config.

    per_core_M counts batch-folded output M tiles, so small-batch matmuls can
    still split their M rows across many cores (measured 2x on the decode
    outer product: 8 cores/pm16 35.8us -> 64 cores/pm2 17.7us).
    """
    grid = mesh_device.compute_with_storage_grid_size()
    mt, kt, nt = -(-m // TILE), -(-k // TILE), -(-n // TILE)
    total_m = batches * mt
    max_cores = grid.x * grid.y
    per_core_m = -(-total_m // max_cores)
    if per_core_m <= mt:
        # splitting inside a batch: use a divisor of the per-batch M tiles
        while mt % per_core_m:
            per_core_m += 1
    else:
        # spanning batches: multiple of per-batch M tiles that divides total
        d = -(-per_core_m // mt)
        while batches % d:
            d += 1
        per_core_m = mt * d
    cores = total_m // per_core_m
    best = None
    for cy in range(grid.y, 0, -1):
        for cx in range(grid.x, 0, -1):
            nc = cx * cy
            if nc <= cores and (best is None or nc > best[0]):
                best = (nc, cx, cy)
    nc, gx, gy = best
    ibw = in0_block_w or _find_largest_divisor(kt)
    osw = out_subblock_w or _find_largest_divisor(nt, 4)
    return ttnn.MatmulMultiCoreReuseProgramConfig(
        compute_with_storage_grid_size=(gx, gy),
        in0_block_w=ibw,
        out_subblock_h=1,
        out_subblock_w=osw,
        per_core_M=per_core_m,
        per_core_N=nt,
    )


def _mcast2d_cfg(mesh_device, m, k, n, fuse_batch=True, in0_block_w=None):
    """2D mcast matmul config for large prefill matmuls."""
    grid = mesh_device.compute_with_storage_grid_size()
    gx, gy = grid.x, grid.y
    mt, kt, nt = -(-m // TILE), -(-k // TILE), -(-n // TILE)
    per_core_m = -(-mt // gy)
    per_core_n = -(-nt // gx)
    osw = _find_largest_divisor(per_core_n, 4)
    return ttnn.MatmulMultiCoreReuseMultiCastProgramConfig(
        compute_with_storage_grid_size=(gx, gy),
        in0_block_w=in0_block_w or _find_largest_divisor(kt),
        out_subblock_h=1,
        out_subblock_w=osw,
        per_core_M=per_core_m,
        per_core_N=per_core_n,
        transpose_mcast=False,
        fused_activation=None,
        fuse_batch=fuse_batch,
    )


def _mcast1d_cfg(mesh_device, m, k, n, cores=None, in0_block_w=None):
    """1D mcast matmul config: N split over up to the full grid, in0 mcast."""
    grid = mesh_device.compute_with_storage_grid_size()
    mt, kt, nt = -(-m // TILE), -(-k // TILE), -(-n // TILE)
    max_cores = cores or min(grid.x * grid.y, nt)
    # Largest rectangle <= max_cores whose per-core N is even work.
    best = None
    for cy in range(grid.y, 0, -1):
        for cx in range(grid.x, 0, -1):
            nc = cx * cy
            if nc <= max_cores and (best is None or nc > best[0]):
                best = (nc, cx, cy)
    nc, cx, cy = best
    per_core_n = -(-nt // nc)
    osw = _find_largest_divisor(per_core_n, 4)
    return ttnn.MatmulMultiCoreReuseMultiCast1DProgramConfig(
        compute_with_storage_grid_size=ttnn.CoreCoord(cx, cy),
        in0_block_w=in0_block_w or _find_largest_divisor(kt),
        out_subblock_h=1,
        out_subblock_w=osw,
        out_block_h=mt,
        out_block_w=per_core_n,
        per_core_M=mt,
        per_core_N=per_core_n,
        fuse_batch=True,
        fused_activation=None,
        mcast_in0=True,
    )


def _linear_prefill(mesh_device, x_rows, w, k, n, ck, dtype, pc_cache):
    """Large prefill linear: 2D mcast config, with M sliced into row batches
    when M is large (a fused single-slice config would need per_core_M ~100+
    and its static CBs exceed L1 at 32K rows)."""
    rows = x_rows.shape[2]
    slice_rows = rows
    if rows > 2048:
        for cand in (2048, 1024, 512):
            if rows % cand == 0:
                slice_rows = cand
                break
    key = (rows, slice_rows, k, n)
    if key not in pc_cache:
        pc_cache[key] = _mcast2d_cfg(mesh_device, slice_rows, k, n, fuse_batch=slice_rows == rows)
    if slice_rows == rows:
        return ttnn.linear(x_rows, w, compute_kernel_config=ck, dtype=dtype, program_config=pc_cache[key])
    x3 = ttnn.reshape(x_rows, (1, rows // slice_rows, slice_rows, x_rows.shape[-1]))
    out = ttnn.linear(x3, w, compute_kernel_config=ck, dtype=dtype, program_config=pc_cache[key])
    return ttnn.reshape(out, (1, 1, rows, out.shape[-1]))


def _sharded_norm_pc(mesh_device, width, num_cores):
    block_w = width // num_cores // TILE
    subblock_w = _find_largest_divisor(block_w, 4)
    grid = _grid_for_cores(num_cores, mesh_device.compute_with_storage_grid_size())
    return ttnn.LayerNormShardedMultiCoreProgramConfig(
        compute_with_storage_grid_size=[grid.x, grid.y],
        subblock_w=subblock_w,
        block_h=1,
        block_w=block_w,
        inplace=False,
    )


def _dual_weight(mesh_device, torch_tensor, dtype):
    """(prefill, decode) weight pair: DRAM interleaved + DRAM width-sharded.

    The 2D mcast prefill matmul silently reads garbage from a DRAM
    width-sharded in1 (verified on Blackhole), so the decode DRAM-sharded
    matmul gets its own width-sharded copy.
    """
    k, n = torch_tensor.shape
    interleaved = _to_dev(mesh_device, torch_tensor, dtype)
    sharded = _to_dev(mesh_device, torch_tensor, dtype, memory_config=_dram_sharded_weight_cfg(mesh_device, k, n))
    return interleaved, sharded


def _weight_cache_path(name, dtype):
    root = os.environ.get("NEMOTRON_WEIGHT_CACHE")
    if not root:
        return None
    os.makedirs(root, exist_ok=True)
    return os.path.join(root, f"{name}_{str(dtype).split('.')[-1]}")


# ---------------------------------------------------------------------------
# Decoder
# ---------------------------------------------------------------------------


class OptimizedDecoder(LightweightModule):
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
            policy=policy or OptPolicy(),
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
    ):
        self.mesh_device = mesh_device
        self.hidden_size = hf_config.hidden_size
        self.layer_idx = layer_idx
        self.kind = hf_config.layers_block_type[layer_idx]
        self.eps = hf_config.layer_norm_epsilon
        self.policy = policy
        self.hifi4 = _ck(mesh_device, ttnn.MathFidelity.HiFi4, True)
        self.hifi2 = _ck(mesh_device, ttnn.MathFidelity.HiFi2, False)

        # Decode residual: width-sharded L1 over resid_cores; sharded RMSNorm.
        self.resid_mem_cfg = _width_shard(mesh_device, TILE, self.hidden_size, policy.resid_cores)
        self.norm_pc = _sharded_norm_pc(mesh_device, self.hidden_size, policy.resid_cores)
        w_norm = state_dict["norm.weight"]
        self.norm_weight_rm = _to_dev(
            mesh_device, w_norm.reshape(1, 1, -1, TILE), ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT
        )
        self.norm_weight = _to_dev(mesh_device, w_norm.reshape(1, 1, 1, -1), ttnn.bfloat16)

        mixer_sd = {k[len("mixer.") :]: v for k, v in state_dict.items() if k.startswith("mixer.")}
        if self.kind == "mamba":
            self.mixer = _MambaMixer(mixer_sd, hf_config, mesh_device, max_batch_size, max_seq_len, dtype, self)
        elif self.kind == "attention":
            self.mixer = _AttentionMixer(mixer_sd, hf_config, mesh_device, max_batch_size, paged_config, dtype, self)
        elif self.kind == "moe":
            self.mixer = _MoEMixer(mixer_sd, hf_config, mesh_device, max_batch_size, dtype, self)
        else:
            raise ValueError(f"Unsupported layer kind {self.kind!r} at layer {layer_idx}")

    # -- forward -----------------------------------------------------------

    def prefill_forward(self, hidden_states, *, user_id=0, page_table=None, chunk_start_idx=0, user_ids=None):
        residual = hidden_states
        normed = ttnn.rms_norm(
            hidden_states, weight=self.norm_weight, epsilon=self.eps, compute_kernel_config=self.hifi4
        )
        out = self.mixer.prefill(
            normed, user_id=user_id, page_table=page_table, chunk_start_idx=chunk_start_idx, user_ids=user_ids
        )
        return ttnn.add(residual, out)

    def decode_forward(self, hidden_states, *, cur_pos_tensor=None, page_table=None):
        xs = ttnn.to_memory_config(hidden_states, self.resid_mem_cfg)
        normed = ttnn.rms_norm(
            xs,
            weight=self.norm_weight_rm,
            epsilon=self.eps,
            program_config=self.norm_pc,
            memory_config=self.resid_mem_cfg,
            compute_kernel_config=self.hifi4,
        )
        out = self.mixer.decode(normed, cur_pos_tensor=cur_pos_tensor, page_table=page_table)
        if out.memory_config() != self.resid_mem_cfg:
            out = ttnn.to_memory_config(out, self.resid_mem_cfg)
        res = ttnn.add(xs, out)
        return ttnn.to_memory_config(res, ttnn.DRAM_MEMORY_CONFIG)

    def forward(self, *args, mode="decode", **kwargs):
        if mode == "prefill":
            return self.prefill_forward(*args, **kwargs)
        return self.decode_forward(*args, **kwargs)


# ---------------------------------------------------------------------------
# Mamba2 mixer
# ---------------------------------------------------------------------------


class _MambaMixer:
    CHUNK = 128

    def __init__(self, sd, cfg, mesh_device, max_batch_size, max_seq_len, dtype, parent):
        import torch  # setup-time only

        self.mesh = mesh_device
        self.pol = parent.policy
        self.hifi4 = parent.hifi4
        self.hifi2 = parent.hifi2
        self.lofi = _ck(mesh_device, ttnn.MathFidelity.LoFi, False)
        self.proj_ck = self.lofi if self.pol.mamba_proj_lofi else self.hifi2
        self.dtype = dtype
        self.hidden = cfg.hidden_size
        self.heads = cfg.mamba_num_heads
        self.head_dim = cfg.mamba_head_dim
        self.inter = self.heads * self.head_dim
        self.groups = cfg.n_groups
        self.state = cfg.ssm_state_size
        self.gsize = self.inter // self.groups
        self.kernel = cfg.conv_kernel
        self.conv_dim = self.inter + 2 * self.groups * self.state
        self.dt_min = cfg.time_step_min
        self.eps = cfg.layer_norm_epsilon
        self.max_batch = max_batch_size
        self.max_chunks = -(-max_seq_len // self.CHUNK)
        assert self.kernel == 4, "conv shift constants assume conv_kernel=4"
        self.hpg = self.heads // self.groups
        self.gw = self.hpg * self.head_dim  # group width (heads-in-width)

        wd = self.pol.mamba_w_dtype
        # Projections: interleaved copy for prefill (2D mcast), width-sharded
        # copy for the decode DRAM-sharded matmul.
        self.in_proj, self.in_proj_ds = _dual_weight(mesh_device, sd["in_proj.weight"].T.contiguous(), wd)
        self.out_proj, self.out_proj_ds = _dual_weight(mesh_device, sd["out_proj.weight"].T.contiguous(), wd)
        self.n_proj_out = sd["in_proj.weight"].shape[0]

        # Decode program configs / memory configs (both dense styles built).
        rc = self.pol.resid_cores
        self.in_proj_pc = _dram_mm_cfg(TILE, self.hidden, self.n_proj_out, rc)
        self.in_proj_out_cfg = _width_shard(mesh_device, TILE, self.in_proj_pc.per_core_N * TILE * rc, rc)
        oc = self.pol.mamba_out_cores
        self.out_proj_pc = _dram_mm_cfg(TILE, self.inter, self.hidden, oc)
        self.z_shard_cfg = _width_shard(mesh_device, TILE, self.inter, oc)
        self.out_proj_out_cfg = _width_shard(mesh_device, TILE, self.out_proj_pc.per_core_N * TILE * oc, oc)
        self.in_proj_pc_1d = _mcast1d_cfg(mesh_device, TILE, self.hidden, self.n_proj_out)
        self.out_proj_pc_1d = _mcast1d_cfg(mesh_device, TILE, self.inter, self.hidden)

        # Prefill projection configs (large 2D mcast); built lazily per seq len.
        self._prefill_pc_cache = {}

        # Depthwise conv weights.
        w_conv = sd["conv1d.weight"].float().squeeze(1)  # (conv_dim, 4)
        self.conv_taps = [
            _to_dev(mesh_device, w_conv[:, k].reshape(1, 1, 1, self.conv_dim), dtype) for k in range(self.kernel)
        ]
        # Decode: taps placed in rows 28..31 of a full 32-row block (zero elsewhere)
        # so the conv reduce runs on the whole state tile without a row slice.
        conv_block32 = torch.zeros(1, 1, TILE, self.conv_dim)
        conv_block32[0, 0, TILE - self.kernel :, :] = w_conv.T
        self.conv_block32 = _to_dev(mesh_device, conv_block32, dtype)
        self.conv_bias = _to_dev(mesh_device, sd["conv1d.bias"].float().reshape(1, 1, 1, self.conv_dim), dtype)

        # SSM parameters (fp32 dt/decay path).
        A = -torch.exp(sd["A_log"].float())
        self.A_row = _to_dev(mesh_device, A.reshape(1, 1, 1, self.heads), ttnn.float32)
        self.dt_bias_row = _to_dev(mesh_device, sd["dt_bias"].float().reshape(1, 1, 1, self.heads), ttnn.float32)
        D = sd["D"].float()
        self.D_row = _to_dev(mesh_device, D.repeat_interleave(self.head_dim).reshape(1, 1, 1, self.inter), dtype)
        self.gated_norm_weight = _to_dev(mesh_device, sd["norm.weight"].float().reshape(1, 1, 1, self.inter), dtype)

        # Head -> head*P expansion selector (for decode dt/dA broadcast rows).
        E = torch.zeros(self.heads, self.inter)
        for h in range(self.heads):
            E[h, h * self.head_dim : (h + 1) * self.head_dim] = 1.0
        self.expand_hp = _to_dev(mesh_device, E.reshape(1, 1, self.heads, self.inter), ttnn.float32)

        # Constant masks / helper matrices (prefill SSD).
        l = self.CHUNK
        triu_l = torch.triu(torch.ones(l, l))
        self.triu_l = _to_dev(mesh_device, triu_l.reshape(1, 1, l, l), ttnn.float32)
        mask_l = torch.where(torch.tril(torch.ones(l, l)).bool(), 0.0, NEG_INF)
        self.mask_l_b = _to_dev(mesh_device, mask_l.reshape(1, 1, l, l), ttnn.bfloat16)

        cmax = self.max_chunks + 1
        triu_c = torch.triu(torch.ones(cmax, cmax))
        self.triu_c = _to_dev(mesh_device, triu_c.reshape(1, 1, cmax, cmax), ttnn.float32)
        mask_c = torch.where(torch.tril(torch.ones(cmax, cmax)).bool(), 0.0, NEG_INF)
        self.mask_c = _to_dev(mesh_device, mask_c.reshape(1, 1, cmax, cmax), ttnn.float32)
        place_u = torch.zeros(cmax - 1, cmax)
        place_u[torch.arange(cmax - 1), torch.arange(1, cmax)] = 1.0
        self.place_u = _to_dev(mesh_device, place_u.reshape(1, 1, cmax - 1, cmax), ttnn.float32)
        # Front-pad selector for the chunk-state sequence: (C+1, C) matrix whose
        # row 0 is zero, row i selects chunk i-1 (replaces the RM pad round trip).
        # Repeated per head because matmul cannot broadcast a batch-1 in0
        # against a batched in1.
        pad_front = torch.zeros(cmax, cmax - 1)
        pad_front[torch.arange(1, cmax), torch.arange(cmax - 1)] = 1.0
        self.pad_front_h = _to_dev(
            mesh_device, pad_front.reshape(1, 1, cmax, cmax - 1).repeat(1, self.heads, 1, 1), ttnn.float32
        )

        # Conv-state helpers (same layout as functional: rows 29..31 raw inputs).
        placers = {}
        for k in (1, 2, 3):
            p = torch.zeros(TILE, k)
            for i in range(k):
                p[TILE - k + i, i] = 1.0
            placers[k] = _to_dev(mesh_device, p.reshape(1, 1, TILE, k), dtype)
        self.tail_placers = placers
        sel3 = torch.zeros(3, TILE)
        for i in range(3):
            sel3[i, TILE - 3 + i] = 1.0
        self.sel_top3 = _to_dev(mesh_device, sel3.reshape(1, 1, 3, TILE), dtype)
        shift = torch.zeros(TILE, TILE)
        shift[torch.arange(TILE - 1), torch.arange(1, TILE)] = 1.0
        self.shift_up = _to_dev(mesh_device, shift.reshape(1, 1, TILE, TILE), dtype)
        self.shift_up_b = _to_dev(mesh_device, shift.reshape(1, 1, TILE, TILE).repeat(max_batch_size, 1, 1, 1), dtype)
        e31 = torch.zeros(TILE, 1)
        e31[TILE - 1, 0] = 1.0
        self.e31_col_b = _to_dev(mesh_device, e31.reshape(1, 1, TILE, 1).repeat(max_batch_size, 1, 1, 1), dtype)

        # Persistent per-user states. ssm_state uses a transposed group-width
        # layout (B, G, hpg*P, N): decode updates it with group-level matmuls,
        # and the per-(head,pos) decay becomes a fast column broadcast
        # (row-broadcast fp32 multiplies are ~2.7x slower on Blackhole).
        self.conv_state = _to_dev(mesh_device, torch.zeros(max_batch_size, 1, TILE, self.conv_dim), dtype)
        self.ssm_state = _to_dev(
            mesh_device, torch.zeros(max_batch_size, self.groups, self.gw, self.state), ttnn.float32
        )

    # -- shared helpers ---------------------------------------------------

    def _dt_activation(self, dt_raw):
        dt = ttnn.typecast(dt_raw, ttnn.float32)
        dt = ttnn.add(dt, self.dt_bias_row)
        dt = ttnn.softplus(dt, beta=1.0, threshold=20.0)
        return ttnn.maximum(dt, self.dt_min)

    def _gated_norm(self, y, gate, out_rows_shape):
        """y, gate: (..., T, inter) -> gated group RMSNorm (weight applied)."""
        z = ttnn.multiply(y, ttnn.silu(gate))
        b, _, t, _ = out_rows_shape
        zg = _reshape_big(z, (b, t, self.groups, self.gsize))
        zg = ttnn.rms_norm(zg, epsilon=self.eps, compute_kernel_config=self.hifi4)
        z = _reshape_big(zg, out_rows_shape)
        return ttnn.multiply(z, self.gated_norm_weight)

    def _bmm(self, a, b, dtype, batches, m, k, n, ck=None, in0_block_w=None):
        pc = _bmm_cfg(self.mesh, batches, m, k, n, in0_block_w=in0_block_w)
        # Very large batch counts (32K-token chunks) force per_core_M so big
        # that the static CBs exceed L1; fall back to the default heuristic.
        kw = {"program_config": pc} if pc.per_core_M <= 64 else {}
        return ttnn.matmul(
            a,
            b,
            compute_kernel_config=ck or self.hifi2,
            dtype=dtype,
            **kw,
        )

    # -- prefill ----------------------------------------------------------

    def prefill(self, x, *, user_id=0, page_table=None, chunk_start_idx=0, user_ids=None):
        B, S = x.shape[1], x.shape[2]
        if user_ids is None:
            user_ids = [user_id] if B == 1 else list(range(B))
        if chunk_start_idx and B != 1:
            raise ValueError("chunked mamba prefill supports batch 1 only")
        l = self.CHUNK
        C = -(-S // l)
        S_pad = C * l
        H, P, N, G = self.heads, self.head_dim, self.state, self.groups

        proj = _linear_prefill(
            self.mesh,
            ttnn.reshape(x, (1, 1, B * S, self.hidden)),
            self.in_proj,
            self.hidden,
            self.n_proj_out,
            self.proj_ck,
            self.dtype,
            self._prefill_pc_cache,
        )
        proj = ttnn.reshape(proj, (B, 1, S, proj.shape[-1]))
        gate = ttnn.slice(proj, (0, 0, 0, 0), (B, 1, S, self.inter))
        xBC = ttnn.slice(proj, (0, 0, 0, self.inter), (B, 1, S, self.inter + self.conv_dim))
        dt_raw = ttnn.slice(proj, (0, 0, 0, self.inter + self.conv_dim), (B, 1, S, proj.shape[-1]))

        # Causal depthwise conv (kernel 4).
        if chunk_start_idx:
            prev_state = ttnn.slice(self.conv_state, (user_id, 0, 0, 0), (user_id + 1, 1, TILE, self.conv_dim))
            front = ttnn.matmul(self.sel_top3, prev_state, compute_kernel_config=self.hifi4)
            xBC_ext = ttnn.concat(
                [ttnn.to_layout(front, ttnn.ROW_MAJOR_LAYOUT), ttnn.to_layout(xBC, ttnn.ROW_MAJOR_LAYOUT)], dim=2
            )
            xBC_ext = ttnn.to_layout(xBC_ext, ttnn.TILE_LAYOUT)
        else:
            xBC_ext = ttnn.pad(
                ttnn.to_layout(xBC, ttnn.ROW_MAJOR_LAYOUT), [(0, 0), (0, 0), (self.kernel - 1, 0), (0, 0)], value=0.0
            )
            xBC_ext = ttnn.to_layout(xBC_ext, ttnn.TILE_LAYOUT)

        conv = None
        for k in range(self.kernel):
            tap = ttnn.slice(xBC_ext, (0, 0, k, 0), (B, 1, k + S, self.conv_dim))
            term = ttnn.multiply(tap, self.conv_taps[k])
            conv = term if conv is None else ttnn.add(conv, term)
        conv = ttnn.add(conv, self.conv_bias)
        conv = ttnn.silu(conv)

        # Save conv state.
        k_tail = min(3, S if not chunk_start_idx else 3)
        if chunk_start_idx and S < 3:
            merged = ttnn.matmul(self.shift_up, prev_state, compute_kernel_config=self.hifi4)
            if S == 2:
                merged = ttnn.matmul(self.shift_up, merged, compute_kernel_config=self.hifi4)
            add_new = ttnn.matmul(
                self.tail_placers[S],
                ttnn.slice(xBC, (0, 0, 0, 0), (1, 1, S, self.conv_dim)),
                compute_kernel_config=self.hifi4,
            )
            new_conv_state = ttnn.add(merged, add_new)
        else:
            tail = ttnn.slice(xBC, (0, 0, S - k_tail, 0), (B, 1, S, self.conv_dim))
            if B == 1:
                new_conv_state = ttnn.matmul(self.tail_placers[k_tail], tail, compute_kernel_config=self.hifi4)
            else:
                new_conv_state = None
        for bi, uid in enumerate(user_ids):
            if B == 1:
                ttnn.fill_cache(self.conv_state, ttnn.typecast(new_conv_state, self.dtype), batch_idx=uid)
            else:
                tail_b = ttnn.slice(xBC, (bi, 0, S - k_tail, 0), (bi + 1, 1, S, self.conv_dim))
                st = ttnn.matmul(self.tail_placers[k_tail], tail_b, compute_kernel_config=self.hifi4)
                ttnn.fill_cache(self.conv_state, ttnn.typecast(st, self.dtype), batch_idx=uid)

        xs = ttnn.slice(conv, (0, 0, 0, 0), (B, 1, S, self.inter))
        Bg = ttnn.slice(conv, (0, 0, 0, self.inter), (B, 1, S, self.inter + G * N))
        Cg = ttnn.slice(conv, (0, 0, 0, self.inter + G * N), (B, 1, S, self.conv_dim))

        dt = self._dt_activation(dt_raw)  # (B,1,S,H) fp32
        A_dt = ttnn.multiply(dt, self.A_row)

        x_h = _reshape_big(xs, (B, S, H, P))
        dt_b = ttnn.typecast(dt, self.dtype)
        dt_col = ttnn.reshape(dt_b, (B, S, H, 1))
        x_dt = ttnn.multiply(x_h, dt_col)

        d_res = ttnn.multiply(xs, self.D_row)

        x_dt = _pad_seq(_reshape_big(x_dt, (B, 1, S, self.inter)), S_pad)
        x_dt = ttnn.permute(_reshape_big(x_dt, (B * C, l, H, P)), (0, 2, 1, 3))  # (BC,H,l,P)
        A_dt = _pad_seq(A_dt, S_pad)
        A_c = ttnn.permute(ttnn.reshape(A_dt, (B * C, l, H, 1)), (0, 2, 3, 1))  # (BC,H,1,l)

        def to_heads(t):  # (B,1,S,G*N) -> (BC,H,l,N)
            t = _pad_seq(t, S_pad)
            t = ttnn.permute(_reshape_big(t, (B * C, l, G, N)), (0, 2, 1, 3))
            return ttnn.repeat_interleave(t, self.hpg, dim=1)

        B_h = to_heads(Bg)
        C_h = to_heads(Cg)

        # Intra-chunk decay L = exp(segsum(A)). The row-wise cumsum matmul is
        # done with all (bc, h) rows merged into M (a broadcast-in1 batched
        # matmul only gets 4 cores; the merged 2D matmul uses the full grid).
        cs = ttnn.matmul(
            ttnn.reshape(A_c, (1, 1, B * C * H, l)),
            self.triu_l,
            compute_kernel_config=self.hifi4,
            dtype=ttnn.float32,
            program_config=_mcast2d_cfg(self.mesh, B * C * H, l, l),
        )
        cs = ttnn.reshape(cs, (B * C, H, 1, l))
        cs_col = ttnn.permute(cs, (0, 1, 3, 2))
        # bf16 output directly: halves the write of the (BC,H,l,l) tensors and
        # drops the typecast (exp argument is <= 0; bf16 arg error ~0.4%).
        diff = ttnn.subtract(cs_col, cs, dtype=self.dtype)
        L = ttnn.exp(ttnn.add(diff, self.mask_l_b))

        Gmat = self._bmm(C_h, ttnn.permute(B_h, (0, 1, 3, 2)), self.dtype, B * C * H, l, N, l)
        M = ttnn.multiply(Gmat, L)
        Y_diag = self._bmm(M, x_dt, self.dtype, B * C * H, l, l, P)  # (BC,H,l,P)

        cs_last = ttnn.slice(cs, (0, 0, 0, l - 1), (B * C, H, 1, l))
        ds = ttnn.exp(ttnn.subtract(cs_last, cs))
        ds_col = ttnn.typecast(ttnn.permute(ds, (0, 1, 3, 2)), self.dtype)
        B_decay = ttnn.multiply(B_h, ds_col)
        states = self._bmm(
            ttnn.permute(B_decay, (0, 1, 3, 2)), x_dt, ttnn.float32, B * C * H, N, l, P, ck=self.hifi2
        )  # (BC,H,N,P)

        # Inter-chunk recurrence (per-head; decay differs per head).
        c1 = C + 1
        A_last = ttnn.reshape(cs_last, (B, C, H, 1))
        A_last = ttnn.permute(A_last, (0, 2, 3, 1))  # (B,H,1,C)
        place_u = ttnn.slice(self.place_u, (0, 0, 0, 0), (1, 1, C, c1))
        u = ttnn.matmul(A_last, place_u, compute_kernel_config=self.hifi4, dtype=ttnn.float32)
        triu_c = ttnn.slice(self.triu_c, (0, 0, 0, 0), (1, 1, c1, c1))
        cs2 = ttnn.matmul(u, triu_c, compute_kernel_config=self.hifi4, dtype=ttnn.float32)
        mask_c = ttnn.slice(self.mask_c, (0, 0, 0, 0), (1, 1, c1, c1))
        decay_chunk = ttnn.exp(ttnn.add(ttnn.subtract(ttnn.permute(cs2, (0, 1, 3, 2)), cs2), mask_c))

        states_seq = ttnn.permute(_reshape_big(states, (B, C, H, N * P)), (0, 2, 1, 3))  # (B,H,C,NP)
        if B == 1 and not chunk_start_idx:
            # Fold the zero-row front pad into the decay matmul via
            # associativity: decay @ (pad_front @ states) == (decay @ pad_front) @ states.
            pad_front = ttnn.slice(self.pad_front_h, (0, 0, 0, 0), (1, H, c1, C))
            decay_pad = ttnn.matmul(decay_chunk, pad_front, compute_kernel_config=self.hifi4, dtype=ttnn.float32)
            new_states = ttnn.matmul(decay_pad, states_seq, compute_kernel_config=self.hifi4, dtype=ttnn.float32)
        else:
            if B == 1:
                pad_front = ttnn.slice(self.pad_front_h, (0, 0, 0, 0), (1, H, c1, C))
                states_padded = ttnn.matmul(pad_front, states_seq, compute_kernel_config=self.hifi4, dtype=ttnn.float32)
            else:
                states_padded = ttnn.to_layout(states_seq, ttnn.ROW_MAJOR_LAYOUT)
                states_padded = ttnn.pad(states_padded, [(0, 0), (0, 0), (1, 0), (0, 0)], value=0.0)
                states_padded = ttnn.to_layout(states_padded, ttnn.TILE_LAYOUT)
            if chunk_start_idx:
                # Carried state: transposed group-width slot -> per-head (1,H,1,NP) row.
                init = ttnn.slice(self.ssm_state, (user_id, 0, 0, 0), (user_id + 1, G, self.gw, N))
                init = ttnn.reshape(init, (G, self.hpg, P, N))
                init = ttnn.permute(init, (0, 1, 3, 2))  # (G,hpg,N,P)
                init = ttnn.reshape(init, (1, H, 1, N * P))
                init_pad = ttnn.pad(init, [(0, 0), (0, 0), (0, C), (0, 0)], value=0.0)
                states_padded = ttnn.add(states_padded, init_pad)
            new_states = ttnn.matmul(decay_chunk, states_padded, compute_kernel_config=self.hifi4, dtype=ttnn.float32)

        prev = ttnn.slice(new_states, (0, 0, 0, 0), (B, H, C, N * P))
        prev = _reshape_big(ttnn.permute(prev, (0, 2, 1, 3)), (B * C, H, N, P))
        prev_b = ttnn.typecast(prev, self.dtype)

        final = ttnn.slice(new_states, (0, 0, C, 0), (B, H, c1, N * P))  # (B,H,1,NP)
        for bi, uid in enumerate(user_ids):
            fin_b = ttnn.slice(final, (bi, 0, 0, 0), (bi + 1, H, 1, N * P))
            fin_b = ttnn.reshape(fin_b, (G, self.hpg, N, P))
            fin_b = ttnn.permute(fin_b, (0, 1, 3, 2))  # (G,hpg,P,N)
            fin_b = ttnn.reshape(fin_b, (1, G, self.gw, N))
            ttnn.fill_cache(self.ssm_state, fin_b, batch_idx=uid)

        sdo = ttnn.typecast(ttnn.permute(ttnn.exp(cs), (0, 1, 3, 2)), self.dtype)  # (BC,H,l,1)
        Y_off = self._bmm(C_h, prev_b, self.dtype, B * C * H, l, N, P)
        Y_off = ttnn.multiply(Y_off, sdo)

        y = ttnn.add(Y_diag, Y_off)  # (BC,H,l,P)
        y = _reshape_big(ttnn.permute(y, (0, 2, 1, 3)), (B, 1, S_pad, self.inter))
        if S_pad != S:
            y = ttnn.slice(y, (0, 0, 0, 0), (B, 1, S, self.inter))
        y = ttnn.add(y, d_res)

        z = self._gated_norm(y, gate, (B, 1, S, self.inter))
        out = _linear_prefill(
            self.mesh,
            ttnn.reshape(z, (1, 1, B * S, self.inter)),
            self.out_proj,
            self.inter,
            self.hidden,
            self.proj_ck,
            self.dtype,
            self._prefill_pc_cache,
        )
        return ttnn.reshape(out, (1, B, S, self.hidden))

    # -- decode -----------------------------------------------------------

    def decode(self, x, *, cur_pos_tensor=None, page_table=None):
        """x: width-sharded L1 (1,1,B,hidden). Group-width SSM decode."""
        Bt = x.shape[2]
        H, P, N, G = self.heads, self.head_dim, self.state, self.groups

        if self.pol.dense_style == "1d":
            xin = ttnn.to_memory_config(x, ttnn.L1_MEMORY_CONFIG)
            proj = ttnn.linear(
                xin,
                self.in_proj,
                compute_kernel_config=self.proj_ck,
                dtype=self.dtype,
                program_config=self.in_proj_pc_1d,
                memory_config=ttnn.L1_MEMORY_CONFIG,
            )
        else:
            proj = ttnn.linear(
                x,
                self.in_proj_ds,
                compute_kernel_config=self.proj_ck,
                dtype=self.dtype,
                program_config=self.in_proj_pc,
                memory_config=self.in_proj_out_cfg,
            )
            proj = ttnn.to_memory_config(proj, ttnn.L1_MEMORY_CONFIG)
        gate = ttnn.slice(proj, (0, 0, 0, 0), (1, 1, Bt, self.inter))
        xBC_new = ttnn.slice(proj, (0, 0, 0, self.inter), (1, 1, Bt, self.inter + self.conv_dim))
        dt_raw = ttnn.slice(proj, (0, 0, 0, self.inter + self.conv_dim), (1, 1, Bt, self.inter + self.conv_dim + H))

        # Conv state: shift up one row, place new raw input at row 31.
        # Conv-state tensors live in L1 for small batches only: at batch 32
        # three (B,1,32,conv_dim) L1 tensors collide with static CB regions.
        conv_mem = ttnn.L1_MEMORY_CONFIG if self.max_batch <= 8 else ttnn.DRAM_MEMORY_CONFIG
        xBC_rows = ttnn.reshape(xBC_new, (Bt, 1, 1, self.conv_dim))
        shifted = ttnn.matmul(
            self.shift_up_b,
            self.conv_state,
            compute_kernel_config=self.hifi2,
            dtype=self.dtype,
            memory_config=conv_mem,
        )
        placed = ttnn.matmul(
            self.e31_col_b,
            xBC_rows,
            compute_kernel_config=self.hifi2,
            dtype=self.dtype,
            memory_config=conv_mem,
        )
        new_conv_state = ttnn.add(shifted, placed)
        ttnn.copy(new_conv_state, self.conv_state)

        # Conv output: taps live in rows 28..31 of conv_block32 (zeros elsewhere),
        # so reduce over the whole 32-row state block (no row slice).
        conv = ttnn.multiply(new_conv_state, self.conv_block32)
        conv = ttnn.sum(conv, dim=2, keepdim=True)  # (B,1,1,conv_dim)
        conv = ttnn.add(conv, self.conv_bias)
        conv = ttnn.silu(conv)

        xs = ttnn.slice(conv, (0, 0, 0, 0), (Bt, 1, 1, self.inter))
        Bg = ttnn.slice(conv, (0, 0, 0, self.inter), (Bt, 1, 1, self.inter + G * N))
        Cg = ttnn.slice(conv, (0, 0, 0, self.inter + G * N), (Bt, 1, 1, self.conv_dim))

        # dt path in fp32 (kept small: (1,1,Bt,H) row tensors).
        dt = self._dt_activation(ttnn.reshape(dt_raw, (1, 1, Bt, H)))  # fp32
        dtA = ttnn.multiply(dt, self.A_row)
        dA = ttnn.exp(dtA)  # (1,1,Bt,H) fp32
        # Expand per-head scalars to per-column rows via the selector matmul,
        # then to column vectors matching the transposed state layout.
        dt_row = ttnn.matmul(dt, self.expand_hp, compute_kernel_config=self.hifi4, dtype=ttnn.float32)
        dA_row = ttnn.matmul(dA, self.expand_hp, compute_kernel_config=self.hifi4, dtype=ttnn.float32)
        dA_col = ttnn.permute(ttnn.reshape(dA_row, (Bt, G, 1, self.gw)), (0, 1, 3, 2))  # (B,G,gw,1)

        # Fold dt into x up front (avoids a slow broadcast on the state-sized
        # tensor), then the outer product yields dBx directly.
        xs_row = ttnn.reshape(xs, (1, 1, Bt, self.inter))
        x_dt = ttnn.multiply(ttnn.typecast(xs_row, ttnn.float32), dt_row)  # (1,1,Bt,inter) fp32
        x_dt_col = ttnn.permute(ttnn.reshape(x_dt, (Bt, G, 1, self.gw)), (0, 1, 3, 2))  # (B,G,gw,1)
        Bg_row32 = ttnn.typecast(ttnn.reshape(Bg, (Bt, G, 1, N)), ttnn.float32)
        dBx = ttnn.matmul(
            x_dt_col,
            Bg_row32,
            compute_kernel_config=self.hifi2,
            dtype=ttnn.float32,
            program_config=_bmm_cfg(self.mesh, Bt * G, self.gw, 1, N),
        )  # (B,G,gw,N)
        decayed = ttnn.multiply(self.ssm_state, dA_col)  # fast column broadcast
        new_state = ttnn.add(decayed, dBx, output_tensor=self.ssm_state)

        state_b = ttnn.typecast(new_state, self.dtype)
        Cg_col = ttnn.permute(ttnn.reshape(Cg, (Bt, G, 1, N)), (0, 1, 3, 2))  # (B,G,N,1)
        y = ttnn.matmul(
            state_b,
            Cg_col,
            compute_kernel_config=self.hifi2,
            dtype=self.dtype,
            program_config=_bmm_cfg(self.mesh, Bt * G, self.gw, N, TILE),
        )  # (B,G,gw,1)
        y = ttnn.reshape(ttnn.permute(y, (0, 1, 3, 2)), (1, 1, Bt, self.inter))
        y = ttnn.add(y, ttnn.multiply(xs_row, self.D_row))

        z = self._gated_norm(y, ttnn.reshape(gate, (1, 1, Bt, self.inter)), (1, 1, Bt, self.inter))
        out_dtype = _ar_payload_dtype(self.pol, self.dtype)
        if self.pol.dense_style == "1d":
            out = ttnn.linear(
                z,
                self.out_proj,
                compute_kernel_config=self.proj_ck,
                dtype=out_dtype,
                program_config=self.out_proj_pc_1d,
                memory_config=ttnn.L1_MEMORY_CONFIG,
            )
            return out
        z = ttnn.to_memory_config(z, self.z_shard_cfg)
        out = ttnn.linear(
            z,
            self.out_proj_ds,
            compute_kernel_config=self.proj_ck,
            dtype=out_dtype,
            program_config=self.out_proj_pc,
            memory_config=self.out_proj_out_cfg,
        )
        if out.shape[-1] != self.hidden:
            out = ttnn.to_memory_config(out, ttnn.L1_MEMORY_CONFIG)
            out = ttnn.slice(out, (0, 0, 0, 0), (1, 1, Bt, self.hidden))
        return out


# ---------------------------------------------------------------------------
# Attention mixer (NoPE, GQA, paged KV cache)
# ---------------------------------------------------------------------------


class _AttentionMixer:
    def __init__(self, sd, cfg, mesh_device, max_batch_size, paged_config, dtype, parent):
        import torch  # setup-time only

        self.mesh = mesh_device
        self.pol = parent.policy
        self.hifi4 = parent.hifi4
        self.hifi2 = parent.hifi2
        self.lofi = _ck(mesh_device, ttnn.MathFidelity.LoFi, False)
        self.proj_ck = self.lofi if self.pol.attn_lofi else self.hifi2
        self.dtype = dtype
        self.hidden = cfg.hidden_size
        self.n_heads = cfg.num_attention_heads
        self.n_kv = cfg.num_key_value_heads
        self.head_dim = cfg.head_dim
        self.scale = self.head_dim**-0.5
        self.max_batch = max_batch_size
        self.paged = paged_config

        wq, wk, wv = sd["q_proj.weight"], sd["k_proj.weight"], sd["v_proj.weight"]
        wqkv = torch.cat([wq, wk, wv], dim=0).T.contiguous()
        self.qkv_dim = wqkv.shape[1]
        wd = self.pol.attn_w_dtype
        self.wqkv, self.wqkv_ds = _dual_weight(mesh_device, wqkv, wd)
        self.wo, self.wo_ds = _dual_weight(mesh_device, sd["o_proj.weight"].T.contiguous(), wd)

        cache_shape = (paged_config.max_num_blocks, self.n_kv, paged_config.block_size, self.head_dim)
        self.kv_dtype = self.pol.kv_cache_dtype
        self.k_cache = _to_dev(mesh_device, torch.zeros(cache_shape), self.kv_dtype)
        self.v_cache = _to_dev(mesh_device, torch.zeros(cache_shape), self.kv_dtype)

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

        # Decode program configs.
        rc = self.pol.resid_cores
        self.xqkv_pc = _dram_mm_cfg(TILE, self.hidden, self.qkv_dim, rc)
        self.xqkv_out_cfg = _width_shard(mesh_device, TILE, self.xqkv_pc.per_core_N * TILE * rc, rc)
        wc = self.pol.attn_wo_cores
        self.wo_pc = _dram_mm_cfg(TILE, self.n_heads * self.head_dim, self.hidden, wc)
        self.wo_out_cfg = _width_shard(mesh_device, TILE, self.wo_pc.per_core_N * TILE * wc, wc)
        self.xqkv_pc_1d = _mcast1d_cfg(mesh_device, TILE, self.hidden, self.qkv_dim)
        self.wo_pc_1d = _mcast1d_cfg(mesh_device, TILE, self.n_heads * self.head_dim, self.hidden)
        self._prefill_pc_cache = {}

    def prefill(self, x, *, user_id=0, page_table=None, chunk_start_idx=0, user_ids=None):
        if page_table is None:
            raise ValueError("attention prefill requires a page_table (paged KV cache is the only supported path)")
        B, S = x.shape[1], x.shape[2]
        if user_ids is None:
            user_ids = [user_id] if B == 1 else list(range(B))
        if chunk_start_idx:
            if B != 1:
                raise ValueError("chunked attention prefill supports batch 1 only")
            if chunk_start_idx % self.paged.block_size:
                raise ValueError("chunk_start_idx must be a multiple of the page block size")

        S_pad = ((S + TILE - 1) // TILE) * TILE
        xqkv = _linear_prefill(
            self.mesh,
            ttnn.reshape(x, (1, 1, B * S, self.hidden)),
            self.wqkv,
            self.hidden,
            self.qkv_dim,
            self.proj_ck,
            self.dtype,
            self._prefill_pc_cache,
        )
        xqkv = _pad_seq(ttnn.reshape(xqkv, (B, 1, S, xqkv.shape[-1])), S_pad)
        q, k, v = ttnn.experimental.nlp_create_qkv_heads(
            xqkv, num_heads=self.n_heads, num_kv_heads=self.n_kv, transpose_k_heads=False
        )

        block = self.paged.block_size
        fill_len = -(-S // block) * block
        fill_pad = max(fill_len, S_pad)
        for bi, uid in enumerate(user_ids):
            k_b = ttnn.slice(k, (bi, 0, 0, 0), (bi + 1, self.n_kv, S_pad, self.head_dim))
            v_b = ttnn.slice(v, (bi, 0, 0, 0), (bi + 1, self.n_kv, S_pad, self.head_dim))
            k_b = _pad_seq(k_b, fill_pad)
            v_b = _pad_seq(v_b, fill_pad)
            if fill_len < fill_pad:
                k_b = ttnn.slice(k_b, (0, 0, 0, 0), (1, self.n_kv, fill_len, self.head_dim))
                v_b = ttnn.slice(v_b, (0, 0, 0, 0), (1, self.n_kv, fill_len, self.head_dim))
            if self.kv_dtype != self.dtype:
                # paged_fill_cache requires the fill tensor in the cache dtype.
                k_b = ttnn.typecast(k_b, self.kv_dtype)
                v_b = ttnn.typecast(v_b, self.kv_dtype)
            if chunk_start_idx:
                start_block = chunk_start_idx // block
                n_blocks = -(-S // block)
                pt_b = ttnn.slice(page_table, (bi, start_block), (bi + 1, start_block + n_blocks))
            else:
                pt_b = ttnn.slice(page_table, (bi, 0), (bi + 1, page_table.shape[1]))
            ttnn.experimental.paged_fill_cache(self.k_cache, k_b, pt_b, batch_idx=0)
            ttnn.experimental.paged_fill_cache(self.v_cache, v_b, pt_b, batch_idx=0)

        if chunk_start_idx:
            # See functional_decoder: k_chunk as large as the op allows (max 512).
            k_chunk = min(512, chunk_start_idx & -chunk_start_idx)
            sdpa_pc = ttnn.SDPAProgramConfig(
                compute_with_storage_grid_size=self.sdpa_grid,
                exp_approx_mode=False,
                q_chunk_size=128,
                k_chunk_size=k_chunk,
            )
            attn = ttnn.transformer.chunked_scaled_dot_product_attention(
                q,
                self.k_cache,
                self.v_cache,
                page_table,
                chunk_start_idx,
                program_config=sdpa_pc,
            )
        else:
            sdpa_kw = {}
            if S_pad >= 512:
                sdpa_kw["program_config"] = ttnn.SDPAProgramConfig(
                    compute_with_storage_grid_size=self.sdpa_grid,
                    exp_approx_mode=False,
                    q_chunk_size=256,
                    k_chunk_size=256,
                )
            attn = ttnn.transformer.scaled_dot_product_attention(
                q,
                k,
                v,
                is_causal=True,
                scale=self.scale,
                compute_kernel_config=self.hifi2,
                **sdpa_kw,
            )
        attn = ttnn.experimental.nlp_concat_heads(attn)  # (B,1,S_pad,nq*dh)
        out = _linear_prefill(
            self.mesh,
            ttnn.reshape(attn, (1, 1, B * S_pad, self.n_heads * self.head_dim)),
            self.wo,
            self.n_heads * self.head_dim,
            self.hidden,
            self.proj_ck,
            self.dtype,
            self._prefill_pc_cache,
        )
        out = ttnn.reshape(out, (1, B, S_pad, self.hidden))
        if S_pad != S:
            out = ttnn.slice(out, (0, 0, 0, 0), (1, B, S, self.hidden))
        return out

    def decode(self, x, *, cur_pos_tensor=None, page_table=None):
        if cur_pos_tensor is None or page_table is None:
            raise ValueError("attention decode requires cur_pos_tensor and page_table")
        Bt = x.shape[2]
        if self.pol.attn_1d or self.pol.dense_style == "1d":
            xin = ttnn.to_memory_config(x, ttnn.L1_MEMORY_CONFIG)
            xqkv = ttnn.linear(
                xin,
                self.wqkv,
                compute_kernel_config=self.proj_ck,
                dtype=ttnn.bfloat16,
                program_config=self.xqkv_pc_1d,
                memory_config=ttnn.L1_MEMORY_CONFIG,
            )
        else:
            xqkv = ttnn.linear(
                x,
                self.wqkv_ds,
                compute_kernel_config=self.proj_ck,
                dtype=ttnn.bfloat16,
                program_config=self.xqkv_pc,
                memory_config=self.xqkv_out_cfg,
            )
            xqkv = ttnn.to_memory_config(xqkv, ttnn.L1_MEMORY_CONFIG)
        if xqkv.shape[-1] != self.qkv_dim:
            xqkv = ttnn.slice(xqkv, (0, 0, 0, 0), (1, 1, Bt, self.qkv_dim))
        q, k, v = ttnn.experimental.nlp_create_qkv_heads_decode(
            xqkv,
            num_heads=self.n_heads,
            num_kv_heads=self.n_kv,
            memory_config=ttnn.L1_HEIGHT_SHARDED_MEMORY_CONFIG,
        )
        k = ttnn.to_memory_config(k, self.kv_mem_cfg)
        v = ttnn.to_memory_config(v, self.kv_mem_cfg)
        ttnn.experimental.paged_update_cache(self.k_cache, k, update_idxs_tensor=cur_pos_tensor, page_table=page_table)
        ttnn.experimental.paged_update_cache(self.v_cache, v, update_idxs_tensor=cur_pos_tensor, page_table=page_table)

        # k_chunk pinned large (see functional_decoder work_log step 12).
        virtual_len = page_table.shape[1] * self.paged.block_size
        k_chunk = min(512, virtual_len & -virtual_len)
        if k_chunk < 512 and virtual_len > 128 * k_chunk and not getattr(self, "_warned_k_chunk", False):
            logger.warning(
                f"paged SDPA decode: k_chunk {k_chunk} over virtual length {virtual_len} "
                f"({virtual_len // k_chunk} chunks) risks long-context accuracy; "
                "prefer page tables whose cols*block_size is divisible by 512"
            )
            self._warned_k_chunk = True
        sdpa_pc = ttnn.SDPAProgramConfig(
            compute_with_storage_grid_size=self.sdpa_grid,
            exp_approx_mode=False,
            q_chunk_size=0,
            k_chunk_size=k_chunk,
        )
        attn = ttnn.transformer.paged_scaled_dot_product_attention_decode(
            q,
            self.k_cache,
            self.v_cache,
            cur_pos_tensor=cur_pos_tensor,
            page_table_tensor=page_table,
            scale=self.scale,
            program_config=sdpa_pc,
            compute_kernel_config=self.hifi2,
            memory_config=ttnn.L1_MEMORY_CONFIG if self.max_batch <= 8 else ttnn.DRAM_MEMORY_CONFIG,
        )
        attn = ttnn.to_memory_config(attn, self.sdpa_out_mem_cfg)
        attn = ttnn.experimental.nlp_concat_heads_decode(attn, num_heads=self.n_heads)  # width-sharded, 32 cores
        out_dtype = _ar_payload_dtype(self.pol, self.dtype)
        if self.pol.attn_1d or self.pol.dense_style == "1d":
            attn = ttnn.to_memory_config(attn, ttnn.L1_MEMORY_CONFIG)
            out = ttnn.linear(
                attn,
                self.wo,
                compute_kernel_config=self.proj_ck,
                dtype=out_dtype,
                program_config=self.wo_pc_1d,
                memory_config=ttnn.L1_MEMORY_CONFIG,
            )
        else:
            out = ttnn.linear(
                attn,
                self.wo_ds,
                compute_kernel_config=self.proj_ck,
                dtype=out_dtype,
                program_config=self.wo_pc,
                memory_config=self.wo_out_cfg,
            )
        if out.shape[-1] != self.hidden or out.shape[2] != Bt:
            out = ttnn.to_memory_config(out, ttnn.L1_MEMORY_CONFIG)
            out = ttnn.slice(out, (0, 0, 0, 0), (1, 1, Bt, self.hidden))
        return out


# ---------------------------------------------------------------------------
# MoE mixer (sigmoid router, top-6 of 128, non-gated relu^2 experts + shared)
# ---------------------------------------------------------------------------


class _MoEMixer:
    SEQ_CHUNK = 256

    def __init__(self, sd, cfg, mesh_device, max_batch_size, dtype, parent):
        import torch  # setup-time only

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
        self.inter = cfg.moe_intermediate_size
        # Pad the expert intermediate dim for clean sparse-matmul core grids
        # (1856 = 58 tiles -> 1920 = 60 tiles: rectangular 60-core grid, and 60
        # has many legal in0_block_w divisors for the down matmul). Padded up
        # columns are zero -> relu^2 keeps them zero; padded down rows are zero.
        self.inter_pad = -(-(self.inter // TILE) // 4) * 4 * TILE
        self.shared_inter = cfg.moe_shared_expert_intermediate_size
        # Pad so the shared-expert mid tensor width-shards evenly (3712 -> 3840).
        sc = parent.policy.shared_down_cores
        self.shared_pad = -(-(self.shared_inter // TILE) // sc) * sc * TILE
        self.norm_topk = cfg.norm_topk_prob
        self.route_scale = cfg.routed_scaling_factor

        self.router_dtype = ttnn.bfloat16 if parent.policy.router_bf16 else ttnn.float32
        self.gate_w = _to_dev(mesh_device, sd["gate.weight"].float().T.contiguous(), self.router_dtype)
        self.gate_bias = _to_dev(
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
        up = pad_last(sd["experts.up_proj"].transpose(-1, -2).contiguous(), self.inter_pad)
        # routed_scaling_factor is folded into the down weights (exact: the
        # final output is linear in down), removing one per-step multiply.
        down = pad_mid((sd["experts.down_proj"] * self.route_scale).transpose(-1, -2).contiguous(), self.inter_pad)
        down = pad_last(down, self.hidden_pad)

        # Cache keys carry a content fingerprint so synthetic- and real-weight
        # runs can never pick up each other's converted tensors.
        def fp(t):
            return f"{float(t.float().flatten()[::65537].sum()):+.5e}".replace("+", "p").replace("-", "m")

        self.up_w = _to_dev(
            mesh_device, up.unsqueeze(0), ed, cache=_weight_cache_path(f"moe_up{self.inter_pad}_{fp(up)}", ed)
        )
        self.down_w = _to_dev(
            mesh_device,
            down.unsqueeze(0),
            ed,
            cache=_weight_cache_path(f"moe_down{self.inter_pad}_{self.hidden_pad}s_{fp(down)}", ed),
        )

        sh = self.pol.moe_shared_dtype
        shared_up = pad_last(sd["shared_experts.up_proj.weight"].T.contiguous(), self.shared_pad)
        shared_down = pad_mid(sd["shared_experts.down_proj.weight"].T.contiguous(), self.shared_pad)
        self.shared_up, self.shared_up_ds = _dual_weight(mesh_device, shared_up, sh)
        self.shared_down, self.shared_down_ds = _dual_weight(mesh_device, shared_down, sh)

        # Decode program/memory configs.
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

        # Decode: mask routing weights of tile-padding rows (rows >= max_batch)
        # so they cannot inflate the active-expert union.
        self.max_batch = max_batch_size
        if max_batch_size < TILE:
            mask = torch.zeros(1, 1, TILE, 1)
            mask[0, 0, :max_batch_size, 0] = 1.0
            self.batch_mask = _to_dev(mesh_device, mask, ttnn.float32)
        else:
            self.batch_mask = None
        if self.pol.moe_combine_matmul:
            self._init_combine_consts()

    def _init_combine_consts(self):
        """Constants for the combine-as-matmul path (`moe_combine_matmul`).

        The routed combine `sum_e w[t,e] * down[e,t,:]` is one matmul
        `A @ view(down, (1, 1, E*32, hidden_pad))` with
        `A[t, e*32+s] = w[t,e] * (s == t)`: a single pass over the dense-E
        `down` tensor instead of the broadcast-multiply + expert-sum pair.
        `A` is built per step as `(w @ R) * IdMask` from two constants.
        Inactive-expert `down` blocks hold garbage, but BFP8/BFP4 encode no
        NaN/Inf, so `w == 0` rows contribute exactly zero (the same argument
        the previous multiply-by-zero combine relied on).
        """
        import torch

        E, T = self.E, TILE
        R = torch.zeros(E, E * T)
        for e in range(E):
            R[e, e * T : (e + 1) * T] = 1.0
        ident = torch.eye(T).repeat(1, E)  # (T, E*T): 1 at [t, e*T + t]
        rep = ttnn.ReplicateTensorToMesh(self.mesh)
        self.combine_R = ttnn.as_tensor(
            R.reshape(1, 1, E, E * T),
            dtype=self.dtype,
            layout=ttnn.TILE_LAYOUT,
            device=self.mesh,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            mesh_mapper=rep,
        )
        self.combine_mask = ttnn.as_tensor(
            ident.reshape(1, 1, T, E * T),
            dtype=self.dtype,
            layout=ttnn.TILE_LAYOUT,
            device=self.mesh,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            mesh_mapper=rep,
        )
        self.combine_wrep_pc = _mcast1d_cfg(self.mesh, TILE, E, E * T)
        self.combine_pc = _mcast1d_cfg(self.mesh, TILE, E * T, self.hidden_pad, in0_block_w=self.pol.moe_combine_ibw)
        self.combine_ck = self.lofi if self.pol.moe_combine_lofi else self.hifi2

    # -- program configs -----------------------------------------------------

    def _sparse_pc(self, m, n, geometry, k, fused_relu=False, allow_wide_ob=True):
        """1D mcast sparse-matmul config; cores_with_work must equal grid size."""
        target_cores, in0_block_w = geometry
        nt = -(-n // TILE)
        best = None
        for cx in range(1, self.grid.x + 1):
            for cy in range(1, self.grid.y + 1):
                nc = cx * cy
                if target_cores and nc > target_cores:
                    continue
                per = -(-nt // nc)
                if -(-nt // per) == nc and (best is None or nc > best[2]):
                    best = (cx, cy, nc)
        cx, cy, ncores = best
        per_core_n = -(-nt // ncores)
        kt = -(-k // TILE)
        if kt % in0_block_w != 0:
            divisors = [d for d in range(2, in0_block_w + 1) if kt % d == 0]
            in0_block_w = max(divisors) if divisors else kt
        per_core_m = max(TILE, m) // TILE
        # sparse_matmul silently mis-computes with out_block != (1,1) on the
        # is_input_a_sparse (down) path, data-dependently with many active
        # experts (single-op repro: M=8 tiles, 100/128 active, ob=(1,2)+osw2
        # -> PCC 0.84, ob=(1,2)+osw1 -> PCC 0.0002, ob=(8,2) -> PCC 0.001;
        # ob=(1,1) -> quantization baseline). Wide out_block is therefore only
        # allowed on the dense-input up path with a single M tile.
        full_ob = self.pol.moe_sparse_full_outblock and per_core_m == 1 and allow_wide_ob
        ob_h, ob_w = (1, per_core_n) if full_ob else (1, 1)
        osw = self.pol.moe_sparse_osw or _find_largest_divisor(per_core_n, 4)
        osw = _find_largest_divisor(ob_w, osw)  # subblock must divide out_block
        return ttnn.MatmulMultiCoreReuseMultiCast1DProgramConfig(
            compute_with_storage_grid_size=ttnn.CoreCoord(cx, cy),
            in0_block_w=in0_block_w,
            out_subblock_h=1,
            out_subblock_w=osw,
            out_block_h=ob_h,
            out_block_w=ob_w,
            per_core_M=per_core_m,
            per_core_N=per_core_n,
            fuse_batch=False,
            fused_activation=ttnn.UnaryWithParam(ttnn.UnaryOpType.RELU) if fused_relu else None,
            mcast_in0=True,
        )

    def _route(self, x_rows, T):
        """x_rows: (1,1,T,hidden) -> dense per-token routed weights (1,1,T,E) fp32."""
        gate_in = x_rows if self.router_dtype == ttnn.bfloat16 else ttnn.typecast(x_rows, ttnn.float32)
        logits = ttnn.matmul(
            gate_in,
            self.gate_w,
            compute_kernel_config=self.hifi2 if self.pol.router_hifi2 else self.hifi4,
            dtype=ttnn.float32,
            program_config=self.gate_pc if T == TILE else None,
            # Anchor the decode router chain in L1: downstream sigmoid/add/
            # topk/scatter small ops inherit this placement (tt-perf-report
            # advice; DRAM-interleaved through stage 03). Decode-size routes
            # only: at prefill T the L1-resident chain measured +1.9 ms
            # (91.5 vs 89.6 ms, S=2048, 2 runs each).
            memory_config=ttnn.L1_MEMORY_CONFIG if (self.pol.router_l1 and T == TILE) else None,
        )
        scores = ttnn.sigmoid(logits)
        choice = ttnn.add(scores, self.gate_bias)
        choice2 = ttnn.reshape(choice, (T, self.E))
        # Bias (~40) dominates bf16 resolution; subtract fp32 per-row max first.
        choice2 = ttnn.subtract(choice2, ttnn.max(choice2, dim=1, keepdim=True))
        vals, idx = ttnn.topk(ttnn.typecast(choice2, ttnn.bfloat16), k=self.top_k, dim=-1, sorted=True)
        ones = ttnn.ones_like(vals)
        sel = ttnn.scatter(
            ttnn.zeros_like(ttnn.reshape(ttnn.typecast(scores, ttnn.bfloat16), (T, self.E))),
            dim=1,
            index=idx,
            src=ones,
        )
        sel = ttnn.typecast(sel, ttnn.float32)
        weights = ttnn.multiply(ttnn.reshape(scores, (T, self.E)), sel)
        if self.norm_topk:
            denom = ttnn.add(ttnn.sum(weights, dim=1, keepdim=True), 1e-20)
            weights = ttnn.divide(weights, denom)
        # routed_scaling_factor is pre-folded into the down weights.
        # sel is the exact top-k one-hot mask (exactly top_k ones per row):
        # used for sparsity so nonzero counts never depend on weight magnitudes.
        return ttnn.reshape(weights, (1, 1, T, self.E)), ttnn.reshape(sel, (1, 1, T, self.E))

    def _experts(self, x_rows, weights, sel, T, nnz=None, decode=False):
        """Routed experts on (1,1,T,hidden) with dense (1,1,T,E) weights; T % 32 == 0."""
        G = T // TILE
        ad = self.pol.moe_act_dtype
        # The routed-combine output is the mixer's emitted partial (the AR
        # payload precursor); the mixer contract pins it to >= BFP8 even when
        # the internal expert intermediates run at BFP4 (a BFP4 emission also
        # bypasses the preallocated BFP8 persistent AG buffer and compiled a
        # new program inside trace capture — datatype_sweep AUTODEBUG_c04.md).
        out_d = ttnn.bfloat8_b if ad == ttnn.bfloat4_b else ad
        x4 = ttnn.reshape(x_rows, (1, G, TILE, self.hidden))

        sg = ttnn.reshape(sel, (1, G, TILE, self.E))
        union = ttnn.max(sg, dim=2, keepdim=True)  # (1,G,1,E) exact 0/1 mask
        sparsity = ttnn.typecast(
            ttnn.to_layout(ttnn.permute(union, (0, 2, 1, 3)), ttnn.ROW_MAJOR_LAYOUT), ttnn.bfloat16
        )  # (1,1,G,E) nonzero -> active
        if G > 1:
            expert_union = ttnn.max(union, dim=1, keepdim=True)  # (1,1,1,E)
            expert_union = ttnn.typecast(ttnn.to_layout(expert_union, ttnn.ROW_MAJOR_LAYOUT), ttnn.bfloat16)
        else:
            expert_union = sparsity

        mem = ttnn.L1_MEMORY_CONFIG if (G == 1 and self.pol.moe_dec_l1) else ttnn.DRAM_MEMORY_CONFIG
        up_geo = self.pol.moe_up_dec if decode else self.pol.moe_up_pf
        down_geo = self.pol.moe_down_dec if decode else self.pol.moe_down_pf
        fused_relu = self.pol.moe_fused_relu
        up = ttnn.sparse_matmul(
            x4,
            self.up_w,
            sparsity=sparsity,
            nnz=nnz,  # None unless the caller can guarantee the exact count
            memory_config=mem,
            output_tile=ttnn.Tile([TILE, TILE]),
            program_config=self._sparse_pc(TILE, self.inter_pad, up_geo, self.hidden, fused_relu=fused_relu),
            dtype=ad,
        )  # (1,G,1,E,32,inter_pad)
        if fused_relu:
            act = ttnn.multiply(up, up)  # relu(x)^2, relu fused into the matmul
        else:
            # Single-pass relu(x)^2 (unary_chain is ~2x faster than relu+mul).
            act = ttnn.unary_chain(
                up, [ttnn.UnaryWithParam(ttnn.UnaryOpType.RELU), ttnn.UnaryWithParam(ttnn.UnaryOpType.SQUARE)]
            )
        if G == 1:
            act = ttnn.reshape(act, (1, self.E, T, self.inter_pad))
        else:
            act = ttnn.reshape(act, (G, self.E, TILE, self.inter_pad))
            act = ttnn.permute(act, (1, 0, 2, 3))  # (E,G,32,inter_pad)
            act = ttnn.reshape(act, (1, self.E, T, self.inter_pad))

        down = ttnn.sparse_matmul(
            act,
            self.down_w,
            sparsity=expert_union,
            nnz=nnz if G == 1 else None,
            memory_config=mem,
            output_tile=ttnn.Tile([TILE, TILE]),
            is_input_a_sparse=True,
            program_config=self._sparse_pc(T, self.hidden_pad, down_geo, self.inter_pad, allow_wide_ob=False),
            dtype=ad,
        )
        down = ttnn.reshape(down, (1, self.E, T, self.hidden_pad))

        if self.pol.moe_combine_matmul and G == 1 and T == TILE:
            # Combine as one matmul (see _init_combine_consts): one pass over
            # the dense-E down tensor instead of multiply + expert-sum.
            wt = ttnn.typecast(weights, self.dtype)  # (1,1,T,E)
            wrep = ttnn.matmul(
                wt,
                self.combine_R,
                compute_kernel_config=self.hifi2,
                dtype=self.dtype,
                program_config=self.combine_wrep_pc,
                memory_config=ttnn.L1_MEMORY_CONFIG,
            )  # (1,1,T,E*T): wrep[t, e*T+s] = w[t,e]
            A = ttnn.multiply(wrep, self.combine_mask, memory_config=ttnn.L1_MEMORY_CONFIG)
            downv = ttnn.reshape(down, (1, 1, self.E * T, self.hidden_pad))
            routed = ttnn.matmul(
                A,
                downv,
                compute_kernel_config=self.combine_ck,
                dtype=out_d,
                program_config=self.combine_pc,
                memory_config=mem,
            )  # (1,1,T,hidden_pad)
        else:
            w_e = ttnn.permute(ttnn.reshape(ttnn.typecast(weights, self.dtype), (1, T, self.E, 1)), (0, 2, 1, 3))
            routed = ttnn.multiply(down, w_e)  # (1,E,T,hidden_pad)
            routed = ttnn.sum(routed, dim=1, keepdim=True)  # (1,1,T,hidden_pad)
            if routed.dtype != out_d:
                routed = ttnn.typecast(routed, out_d)
        if self.hidden_pad != self.hidden:
            routed = ttnn.slice(routed, (0, 0, 0, 0), (1, 1, T, self.hidden))
        return routed

    def _shared_decode_1d(self, x_rows, Bt):
        h = ttnn.linear(
            x_rows,
            self.shared_up,
            compute_kernel_config=self.expert_ck,
            dtype=self.dtype,
            program_config=self.shared_up_pc_1d,
            memory_config=ttnn.L1_MEMORY_CONFIG,
        )
        h = ttnn.unary_chain(
            h, [ttnn.UnaryWithParam(ttnn.UnaryOpType.RELU), ttnn.UnaryWithParam(ttnn.UnaryOpType.SQUARE)]
        )
        return ttnn.linear(
            h,
            self.shared_down,
            compute_kernel_config=self.expert_ck,
            dtype=self.dtype,
            program_config=self.shared_down_pc_1d,
            memory_config=ttnn.L1_MEMORY_CONFIG,
        )

    def _shared_decode(self, x_sharded, Bt):
        h = ttnn.linear(
            x_sharded,
            self.shared_up_ds,
            compute_kernel_config=self.expert_ck,
            dtype=self.dtype,
            program_config=self.shared_up_pc,
            memory_config=self.shared_up_out_cfg,
        )
        h = ttnn.to_memory_config(h, self.shared_mid_cfg)
        h = ttnn.unary_chain(
            h, [ttnn.UnaryWithParam(ttnn.UnaryOpType.RELU), ttnn.UnaryWithParam(ttnn.UnaryOpType.SQUARE)]
        )
        out = ttnn.linear(
            h,
            self.shared_down_ds,
            compute_kernel_config=self.expert_ck,
            dtype=self.dtype,
            program_config=self.shared_down_pc,
            memory_config=self.shared_down_out_cfg,
        )
        if out.shape[-1] != self.hidden:
            out = ttnn.to_memory_config(out, ttnn.L1_MEMORY_CONFIG)
            out = ttnn.slice(out, (0, 0, 0, 0), (1, 1, Bt, self.hidden))
        return out

    def _shared_prefill(self, x_rows):
        h = _linear_prefill(
            self.mesh,
            x_rows,
            self.shared_up,
            self.hidden,
            self.shared_pad,
            self.expert_ck,
            self.dtype,
            self._prefill_pc_cache,
        )
        h = ttnn.unary_chain(
            h, [ttnn.UnaryWithParam(ttnn.UnaryOpType.RELU), ttnn.UnaryWithParam(ttnn.UnaryOpType.SQUARE)]
        )
        return _linear_prefill(
            self.mesh,
            h,
            self.shared_down,
            self.shared_pad,
            self.hidden,
            self.expert_ck,
            self.dtype,
            self._prefill_pc_cache,
        )

    def _forward_rows(self, x_rows, T_logical):
        T = x_rows.shape[2]
        chunk = self.pol.moe_seq_chunk
        weights, sel = self._route(x_rows, T)
        if T <= chunk:
            routed = self._experts(x_rows, weights, sel, T)
        else:
            parts = []
            for s in range(0, T, chunk):
                e = min(s + chunk, T)
                xs = ttnn.slice(x_rows, (0, 0, s, 0), (1, 1, e, self.hidden))
                ws = ttnn.slice(weights, (0, 0, s, 0), (1, 1, e, self.E))
                ss = ttnn.slice(sel, (0, 0, s, 0), (1, 1, e, self.E))
                parts.append(self._experts(xs, ws, ss, e - s))
            routed = ttnn.concat(parts, dim=2)
        shared = self._shared_prefill(x_rows)
        return ttnn.add(routed, shared)

    def prefill(self, x, *, user_id=0, page_table=None, chunk_start_idx=0, user_ids=None):
        B, S = x.shape[1], x.shape[2]
        S_pad = ((S + TILE - 1) // TILE) * TILE
        rows = _pad_seq(x, S_pad)
        rows = ttnn.reshape(rows, (1, 1, B * S_pad, self.hidden))
        out = self._forward_rows(rows, B * S_pad)
        out = ttnn.reshape(out, (1, B, S_pad, self.hidden))
        if S_pad != S:
            out = ttnn.slice(out, (0, 0, 0, 0), (1, B, S, self.hidden))
        return out

    def decode(self, x, *, cur_pos_tensor=None, page_table=None):
        """x: width-sharded L1 (1,1,B,hidden)."""
        Bt = x.shape[2]
        assert Bt <= TILE, "decode supports up to 32 users (one tile row)"
        if self.pol.moe_shared_1d or self.pol.dense_style == "1d":
            x_rows = ttnn.to_memory_config(x, ttnn.L1_MEMORY_CONFIG)
            shared = self._shared_decode_1d(x_rows, Bt)
        else:
            shared = self._shared_decode(x, Bt)
            x_rows = ttnn.to_memory_config(x, ttnn.L1_MEMORY_CONFIG)
        x_rows = _pad_seq(x_rows, TILE)
        weights, sel = self._route(x_rows, TILE)
        if self.batch_mask is not None:
            weights = ttnn.multiply(weights, self.batch_mask)
            sel = ttnn.multiply(sel, self.batch_mask)
        # With batch 1 the union of the sel mask has exactly top_k nonzeros, so
        # the fast static-nnz sparse path is safe (mismatch would deadlock).
        nnz = self.top_k if (self.pol.moe_static_nnz and self.max_batch == 1) else None
        routed = self._experts(x_rows, weights, sel, TILE, nnz=nnz, decode=True)
        if Bt < TILE:
            routed = ttnn.slice(routed, (0, 0, 0, 0), (1, 1, Bt, self.hidden))
        out = ttnn.add(routed, ttnn.to_memory_config(shared, ttnn.L1_MEMORY_CONFIG))
        return out
