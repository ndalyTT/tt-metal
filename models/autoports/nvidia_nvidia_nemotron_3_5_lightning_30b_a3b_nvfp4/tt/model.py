# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""Full TTNN autoregressive model for nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-NVFP4.

Stage 05 of the autoport pipeline: wraps the stage-04 optimized multichip
decoder (``tt/multichip_decoder.py``, TP=4 on the 1x4 QuietBox2 Blackhole
ring) into a complete token-in/logits-out model:

- token embeddings (replicated BF16 row-major table; ``ttnn.embedding`` on
  device for both prefill and decode);
- the 52-layer hybrid stack (23 mamba2 / 23 MoE / 6 NoPE attention) built
  from ``MultichipDecoder`` with the stage-04 ``MultichipPolicy`` defaults —
  weight/activation/KV/CCL dtype policy, static-nnz MoE contract, BFP8
  paged KV cache, BFP8 all-reduce payloads, persistent AG buffers and the
  width-sharded-L1 decode inter-layer residual contract are all inherited
  unchanged;
- final RMSNorm (``backbone.norm_f``) — sharded on the residual grid for
  decode, interleaved for prefill;
- vocab-sharded LM head (column-parallel over the mesh: 32768 of the
  131072-column vocab per device) producing sampler-ready vocab-sharded
  logits with **no** full-vocab gather in the decode path;
- ``Sampling1D`` (models/common/modules/sampling/sampling_1d.py) as the
  canonical split-sampling stage: per-device top-``max_top_k`` candidates,
  candidate all-gather, ``ttnn.sampling`` with per-call k/p/temp tensors
  and ``tt_out_tok`` writing straight into the persistent decode token
  input.

Decode residual layout: the token embedding is converted once to the
width-sharded L1 residual config; every layer consumes and produces that
layout (``resid_sharded_io``), and only the terminal norm/LM-head path
leaves it. Prefill keeps the replicated DRAM-interleaved layer I/O.

The checkpoint also carries an ``mtp.*`` (multi-token-prediction) auxiliary
head. The HF reference model (``NemotronHForCausalLM``) does not load or use
it for standard autoregressive generation, so this port ignores it.

Position state: the model is NoPE (no rotary embeddings); the only position
state is the attention ``cur_pos_tensor`` (int32, one entry per user slot),
which is advanced **on device** with ``ttnn.plus_one`` at the end of each
decode forward so traced decode needs no host position refresh.

Prompt lengths are logical API inputs: prefill chunks internally at
``prefill_chunk`` (16384 — 512-aligned for the pinned SDPA k_chunk and
64-block-aligned for the paged cache; see FullModelPolicy for why not
32768), pads the tail chunk to tiles inside the mixers, and slices logits
back to the logical length.
"""

from dataclasses import dataclass

import torch
from loguru import logger

import ttnn
from models.autoports.nvidia_nvidia_nemotron_3_5_lightning_30b_a3b_nvfp4.tt import hf_weights as hw
from models.autoports.nvidia_nvidia_nemotron_3_5_lightning_30b_a3b_nvfp4.tt.functional_decoder import PagedCacheConfig
from models.autoports.nvidia_nvidia_nemotron_3_5_lightning_30b_a3b_nvfp4.tt.multichip_decoder import (
    MESH_SHAPE,
    TP,
    MultichipDecoder,
    MultichipPolicy,
    get_ccl_manager,
)
from models.autoports.nvidia_nvidia_nemotron_3_5_lightning_30b_a3b_nvfp4.tt.optimized_decoder import (
    TILE,
    _ck,
    _mcast1d_cfg,
    _sharded_norm_pc,
    _weight_cache_path,
    _width_shard,
)
from models.common.lightweightmodule import LightweightModule
from models.common.modules.sampling.sampling_1d import Sampling1D, Sampling1DConfig
from models.common.modules.tt_ccl import get_tt_ccl

DEFAULT_TRACE_REGION = 512 * 1024 * 1024


def open_full_model_mesh(trace_region_size=DEFAULT_TRACE_REGION):
    """Open the 1x4 ring mesh with fabric + a trace region sized for the
    full 52-layer decode trace (a single layer needs ~1 MiB; 512 MiB leaves
    headroom for model + sampling traces in both sampling modes)."""
    ttnn.set_fabric_config(ttnn.FabricConfig.FABRIC_1D_RING)
    return ttnn.open_mesh_device(ttnn.MeshShape(*MESH_SHAPE), trace_region_size=trace_region_size)


@dataclass
class FullModelPolicy:
    """Full-model-only knobs layered on top of the stage-04 MultichipPolicy.

    Defaults are the measured winners recorded in
    doc/full_model/work_log.md; the decoder-stack policy itself is NOT
    duplicated here — it stays MultichipPolicy() so the stage-04 contract
    is carried forward verbatim.
    """

    # LM head weight dtype. The NVFP4 checkpoint quantizes lm_head to NVFP4
    # (group-16 e2m1 + fp8 scales). BFP4 selected: teacher-forcing gate
    # identical to BFP8 (top1 95% / top5 100% / top100 100%,
    # doc/full_model/tf_lmhead_bfp4.log), e2e 15.40 vs 15.48 ms/tok, half
    # the LM-head weight traffic (~253 -> ~127 us/step device time).
    lm_head_dtype: object = None  # ttnn.bfloat4_b (set in __post_init__)
    # Decode LM-head matmul style: "1d" = 1D mcast over the full grid with
    # interleaved weights (the BFP4-attention-projection winner from stage
    # 02/04); "ds" = DRAM-sharded (12 bank cores on Blackhole).
    lm_head_style: str = "1d"
    # K=84 tiles; swept 2/3/4/6/7/12/14 on the terminal-path bench
    # (doc/full_model/lmhead_ibw_sweep.log): 491.5/494.7/495.6/498.4/
    # 502.8/504.1/511.7 us/step -> 2 selected (spread is 20 us = 0.13% of
    # token-out decode).
    lm_head_in0_block_w: int = 2
    # LM-head matmul compute fidelity (LoFi selected with the BFP4 weights;
    # policy field so the precision config can construct HiFi2 candidates).
    lm_head_lofi: bool = True
    # LM-head output / sampler input dtype (the Sampling1D split sampler reads
    # this tensor directly, so it is also the sampling dtype assumption).
    logits_dtype: object = None  # ttnn.bfloat16 (set in __post_init__)
    embed_dtype: object = None  # ttnn.bfloat16 (row-major lookup table)
    # Internal prefill chunk: 512-aligned (SDPA k_chunk) + 64-block-aligned.
    # 16384 (not the single-layer stages' 32768): with all 52 layers' resident
    # L1 (persistent decode AG buffers etc.) the 32K-chunk mamba prefill's
    # static CBs clash with allocated L1 buffers (program.cpp CB-clash throw,
    # doc/full_model/work_log.md step 10); 16K restores the stage-tested
    # headroom. Public prompt lengths are unaffected (chunking is internal).
    prefill_chunk: int = 16384
    # Rows per LM-head slice when materializing all-position prefill logits
    # (bounds the 1D-mcast CBs and the per-device logits activation).
    logits_row_chunk: int = 256
    max_top_k: int = 32  # per-device top-k candidates for split sampling

    def __post_init__(self):
        if self.lm_head_dtype is None:
            self.lm_head_dtype = ttnn.bfloat4_b
        if self.logits_dtype is None:
            self.logits_dtype = ttnn.bfloat16
        if self.embed_dtype is None:
            self.embed_dtype = ttnn.bfloat16
        assert self.prefill_chunk % 512 == 0, "chunk starts must stay 512-aligned for the pinned SDPA k_chunk"


def _fp(t):
    """Cheap content fingerprint for weight-cache keys (same scheme as the
    decoder stages)."""
    return f"{float(t.float().flatten()[::65537].sum()):+.5e}".replace("+", "p").replace("-", "m")


class NemotronLightningModel(LightweightModule):
    """Embeddings + 52-layer optimized multichip decoder stack + final norm +
    vocab-sharded LM head + split-sampling stage.

    Cache ownership: the paged KV caches and mamba states live inside the
    layer mixers (allocated at construction, sized by ``paged_config`` /
    ``max_batch_size``); ``kv_cache_handles()`` exposes them for external
    callers and ``reset_states()`` zeroes them between prompts.
    """

    def __init__(
        self,
        mesh_device,
        *,
        hf_config=None,
        max_batch_size=1,
        max_seq_len=1048576,
        prefill_chunk=None,
        policy=None,
        full_policy=None,
        paged_config=None,
        dtype=ttnn.bfloat16,
        layer_indices=None,
        reader=None,
    ):
        assert tuple(mesh_device.shape) == MESH_SHAPE, f"expected {MESH_SHAPE} mesh, got {tuple(mesh_device.shape)}"
        self.mesh = mesh_device
        self.cfg = hf_config or hw.load_hf_config()
        # Default precision policy: the datatype-sweep selected config
        # (doc/datatype_sweep/selected_precision_config.json, overridable via
        # NEMOTRON_PRECISION_CONFIG / NEMOTRON_PRECISION_BASELINE=1). Explicit
        # policy/full_policy arguments always win.
        self._layer_policies = {}
        if policy is None or full_policy is None:
            from models.autoports.nvidia_nvidia_nemotron_3_5_lightning_30b_a3b_nvfp4.tt import precision

            r_pol, r_fpol, extras = precision.resolve_policies()
            if policy is None:
                policy = r_pol
                self._layer_policies = extras["layer_exceptions"]
            if full_policy is None:
                full_policy = r_fpol
            if extras["residual_dtype"] is not None:
                dtype = extras["residual_dtype"]
            logger.info(f"precision config: {extras['config_id']}")
        self.policy = policy or MultichipPolicy()
        self.fpol = full_policy or FullModelPolicy()
        if prefill_chunk is not None:
            self.fpol.prefill_chunk = prefill_chunk
        self.dtype = dtype
        self.hidden = self.cfg.hidden_size
        self.vocab = self.cfg.vocab_size
        assert self.vocab % TP == 0
        self.vocab_local = self.vocab // TP
        self.max_batch = max_batch_size
        self.max_seq_len = max_seq_len
        self.eps = self.cfg.layer_norm_epsilon
        self.hifi4 = _ck(mesh_device, ttnn.MathFidelity.HiFi4, True)
        self.hifi2 = _ck(mesh_device, ttnn.MathFidelity.HiFi2, False)
        self.ccl = get_ccl_manager(mesh_device)

        block = (paged_config or PagedCacheConfig()).block_size
        if paged_config is None:
            # One user at full context by default; the pool is shared across
            # user slots via the page table (vLLM-style).
            blocks = -(-max_seq_len // block)
            # Keep virtual length divisible by 512 for the accurate SDPA k_chunk.
            blocks = -(-blocks // 8) * 8
            paged_config = PagedCacheConfig(block_size=block, max_num_blocks=blocks)
        self.paged = paged_config

        self.reader = reader or hw._ShardReader()
        self.layer_indices = (
            list(layer_indices) if layer_indices is not None else list(range(self.cfg.num_hidden_layers))
        )

        # -- decoder stack (stage-04 optimized multichip layers) -----------
        self.layers = []
        for lyr in self.layer_indices:
            sd = hw.load_block_state_dict(lyr, reader=self.reader, config=self.cfg)
            self.layers.append(
                MultichipDecoder(
                    sd,
                    hf_config=self.cfg,
                    layer_idx=lyr,
                    mesh_device=mesh_device,
                    max_batch_size=max_batch_size,
                    max_seq_len=self.fpol.prefill_chunk,
                    paged_config=self.paged,
                    dtype=dtype,
                    # per-layer precision exceptions from the selected config
                    policy=self._layer_policies.get(lyr, self.policy),
                    ccl=self.ccl,
                )
            )
            if lyr % 10 == 0:
                logger.info(f"layer {lyr} ({self.layers[-1].kind}) built")
        self.attn_layers = [l for l in self.layers if l.kind == "attention"]
        self.mamba_layers = [l for l in self.layers if l.kind == "mamba"]

        # -- embeddings -----------------------------------------------------
        emb = self.reader.get("backbone.embeddings.weight").to(torch.bfloat16)
        self.embed_w = ttnn.as_tensor(
            emb.reshape(1, 1, self.vocab, self.hidden),
            dtype=self.fpol.embed_dtype,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            device=mesh_device,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            mesh_mapper=ttnn.ReplicateTensorToMesh(mesh_device),
            cache_file_name=_weight_cache_path(f"embed_{_fp(emb)}", self.fpol.embed_dtype),
        )

        # -- final norm ------------------------------------------------------
        w_norm = self.reader.get("backbone.norm_f.weight").float()
        self.norm_f_rm = ttnn.as_tensor(
            w_norm.reshape(1, 1, -1, TILE),
            dtype=ttnn.bfloat16,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            device=mesh_device,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            mesh_mapper=ttnn.ReplicateTensorToMesh(mesh_device),
        )
        self.norm_f = ttnn.as_tensor(
            w_norm.reshape(1, 1, 1, -1),
            dtype=ttnn.bfloat16,
            layout=ttnn.TILE_LAYOUT,
            device=mesh_device,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            mesh_mapper=ttnn.ReplicateTensorToMesh(mesh_device),
        )
        self.resid_mem_cfg = _width_shard(mesh_device, TILE, self.hidden, self.policy.resid_cores)
        self.norm_pc = _sharded_norm_pc(mesh_device, self.hidden, self.policy.resid_cores)

        # -- LM head (vocab-sharded, column-parallel) -------------------------
        lm = hw._dequant_linear(self.reader, "lm_head").T.contiguous()  # (hidden, vocab)
        ld = self.fpol.lm_head_dtype
        self.lm_head = ttnn.as_tensor(
            lm,
            dtype=ld,
            layout=ttnn.TILE_LAYOUT,
            device=mesh_device,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            mesh_mapper=ttnn.ShardTensorToMesh(mesh_device, dim=-1),
            cache_file_name=_weight_cache_path(f"tp4_lm_head_{_fp(lm)}", ld),
        )
        self.lm_head_ds = None
        if self.fpol.lm_head_style == "ds":
            from models.autoports.nvidia_nvidia_nemotron_3_5_lightning_30b_a3b_nvfp4.tt.optimized_decoder import (
                _dram_mm_cfg,
                _dram_sharded_weight_cfg,
            )

            self.lm_head_ds = ttnn.as_tensor(
                lm,
                dtype=ld,
                layout=ttnn.TILE_LAYOUT,
                device=mesh_device,
                memory_config=_dram_sharded_weight_cfg(mesh_device, self.hidden, self.vocab_local),
                mesh_mapper=ttnn.ShardTensorToMesh(mesh_device, dim=-1),
                cache_file_name=_weight_cache_path(f"tp4_lm_head_ds_{_fp(lm)}", ld),
            )
            # DRAM-sharded matmul contract: in0 width-sharded and a
            # width-sharded output; N pads to a per-core multiple and is
            # sliced back after the interleave. The resid 28-core grid's
            # per_core_N=37 CBs exceed L1 (1.64 MB > 1.57 MB, measured); 42
            # cores is the next K-divisor grid (per_core_N=25) and needs one
            # input reshard from the 28-core resid grid.
            dsc = 42
            self.lm_pc_ds = _dram_mm_cfg(TILE, self.hidden, self.vocab_local, dsc)
            self.lm_ds_in_cfg = _width_shard(mesh_device, TILE, self.hidden, dsc)
            n_pad = self.lm_pc_ds.per_core_N * TILE * dsc
            self.lm_ds_out_cfg = _width_shard(mesh_device, TILE, n_pad, dsc)
        del lm
        self.lm_pc_1d = _mcast1d_cfg(
            mesh_device, TILE, self.hidden, self.vocab_local, in0_block_w=self.fpol.lm_head_in0_block_w
        )
        self.lofi = _ck(mesh_device, ttnn.MathFidelity.LoFi, False)
        # LM-head fidelity is a precision-policy field (LoFi default, HiFi2
        # candidate); consumed by all three LM-head matmul sites below.
        self.lm_ck = self.lofi if self.fpol.lm_head_lofi else self.hifi2
        self._prefill_pc_cache = {}
        self._lm_prefill_pcs = {}

        # -- split sampling ----------------------------------------------------
        self.sampling = Sampling1D.from_config(
            Sampling1DConfig(
                vocab_size=self.vocab,
                mesh_device=mesh_device,
                tt_ccl=get_tt_ccl(mesh_device),
                max_batch_size=max_batch_size,
                max_top_k=self.fpol.max_top_k,
                num_gather_links=1,  # 2-link CCLs are corruption-pinned on this ring
                allow_force_argmax=True,
                ag_topology=ttnn.Topology.Linear,
            )
        )
        self.sampling.load_device_buffers()
        logger.info("full model built")

    # ------------------------------------------------------------------
    # embeddings
    # ------------------------------------------------------------------

    def embed_device(self, tok_dev):
        """tok_dev: uint32 row-major (1, 1, 1, N) replicated -> (1, 1, N, hidden)
        tile-layout replicated activations."""
        e = ttnn.embedding(tok_dev, self.embed_w, layout=ttnn.TILE_LAYOUT, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        return ttnn.reshape(e, (1, 1, e.shape[-2], self.hidden))

    def embed_tokens(self, tokens):
        """Host token ids (any shape) -> device tile activations (1,1,N,hidden)."""
        flat = tokens.reshape(1, 1, 1, -1).to(torch.int32)
        tok_dev = ttnn.from_torch(
            flat,
            dtype=ttnn.uint32,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            device=self.mesh,
            mesh_mapper=ttnn.ReplicateTensorToMesh(self.mesh),
        )
        return self.embed_device(tok_dev)

    # ------------------------------------------------------------------
    # terminal path (final norm + LM head)
    # ------------------------------------------------------------------

    def lm_head_decode(self, x):
        """x: decode residual (width-sharded L1 or interleaved, (1,1,B,hidden)).
        Returns vocab-sharded sampler-ready logits (1,1,B,vocab_local) bf16."""
        xs = x if x.memory_config() == self.resid_mem_cfg else ttnn.to_memory_config(x, self.resid_mem_cfg)
        normed = ttnn.rms_norm(
            xs,
            weight=self.norm_f_rm,
            epsilon=self.eps,
            program_config=self.norm_pc,
            memory_config=self.resid_mem_cfg,
            compute_kernel_config=self.hifi4,
        )
        if self.fpol.lm_head_style == "ds":
            normed = ttnn.to_memory_config(normed, self.lm_ds_in_cfg)
            logits = ttnn.linear(
                normed,
                self.lm_head_ds,
                compute_kernel_config=self.lm_ck,
                dtype=self.fpol.logits_dtype,
                program_config=self.lm_pc_ds,
                memory_config=self.lm_ds_out_cfg,
            )
            logits = ttnn.to_memory_config(logits, ttnn.DRAM_MEMORY_CONFIG)
            if logits.shape[-1] != self.vocab_local:
                logits = ttnn.slice(logits, (0, 0, 0, 0), (1, 1, logits.shape[2], self.vocab_local))
        else:
            xin = ttnn.to_memory_config(normed, ttnn.L1_MEMORY_CONFIG)
            logits = ttnn.linear(
                xin,
                self.lm_head,
                compute_kernel_config=self.lm_ck,
                dtype=self.fpol.logits_dtype,
                program_config=self.lm_pc_1d,
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
            )
        return logits

    def lm_head_prefill_rows(self, rows):
        """rows: (1,1,R,hidden) interleaved, R <= logits_row_chunk ->
        vocab-sharded logits (1,1,R,vocab_local).

        The vocab-wide N (1024 tiles/device) blows the generic 2D-mcast
        prefill config's CBs past L1, so this path uses the same 1D-mcast
        family as decode with per-call M; callers keep R small
        (``logits_row_chunk``) so the in0/out CBs stay bounded."""
        normed = ttnn.rms_norm(rows, weight=self.norm_f, epsilon=self.eps, compute_kernel_config=self.hifi4)
        mt = -(-rows.shape[2] // TILE)
        pc = self._lm_prefill_pcs.get(mt)
        if pc is None:
            pc = _mcast1d_cfg(
                self.mesh, mt * TILE, self.hidden, self.vocab_local, in0_block_w=self.fpol.lm_head_in0_block_w
            )
            self._lm_prefill_pcs[mt] = pc
        return ttnn.linear(
            normed,
            self.lm_head,
            compute_kernel_config=self.lm_ck,
            dtype=self.fpol.logits_dtype,
            program_config=pc,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )

    def logits_to_host(self, logits_dev):
        """Gather vocab-sharded logits (1,1,R,vocab_local) to a host tensor
        (R, vocab) float32. This is the explicit host-logit boundary — only
        the compatibility/prefill paths use it; traced token-out decode never
        does."""
        parts = [ttnn.to_torch(t).float() for t in ttnn.get_device_tensors(logits_dev)]
        return torch.cat(parts, dim=-1).reshape(-1, self.vocab)

    # ------------------------------------------------------------------
    # decode
    # ------------------------------------------------------------------

    def ttnn_decode_forward(self, tok_dev, cur_pos_dev, page_table_dev):
        """Device-only decode step: token ids -> sampler-ready vocab-sharded
        logits. Advances ``cur_pos_dev`` on device (ttnn.plus_one) after the
        stack so trace replay needs no host position refresh.

        tok_dev: uint32 RM (1,1,1,B) replicated (persistent trace input)
        cur_pos_dev: int32 RM (B,) replicated (persistent trace input)
        page_table_dev: int32 RM (B, blocks) replicated (persistent trace input)
        """
        x = self.embed_device(tok_dev)  # (1,1,B,hidden)
        x = ttnn.to_memory_config(x, self.resid_mem_cfg)
        for layer in self.layers:
            x = layer.decode_forward(x, cur_pos_tensor=cur_pos_dev, page_table=page_table_dev)
        logits = self.lm_head_decode(x)
        ttnn.plus_one(cur_pos_dev)
        return logits

    def ttnn_prefill_forward(self, tok_dev, page_table_dev, S):
        """Device-only single-user single-chunk prefill: persistent token ids
        (uint32 RM (1,1,1,S) replicated) -> last-position vocab-sharded
        sampler-ready logits (1,1,1,vocab_local). Trace-capturable: no host
        tensors, S and chunk_start=0 are compile-time constants of the trace.

        Runs against user slot 0 (`page_table_dev` is that user's page-table
        row) — the same contract generate() uses.
        """
        assert S <= self.fpol.prefill_chunk
        x = self.embed_device(tok_dev)  # (1,1,S,hidden)
        x = ttnn.reshape(x, (1, 1, S, self.hidden))
        for layer in self.layers:
            x = layer.prefill_forward(x, user_id=0, user_ids=[0], page_table=page_table_dev, chunk_start_idx=0)
        rows = ttnn.reshape(x, (1, 1, S, self.hidden))
        last = ttnn.slice(rows, (0, 0, S - 1, 0), (1, 1, S, self.hidden))
        return self.lm_head_decode(last)

    def sample_device(self, logits_dev, *, k=None, p=None, temp=None, seeds=None, tt_out_tok=None):
        """Split-sampling stage over vocab-sharded logits. Greedy is the
        semantically greedy path through the same sampler: k=1, p=0, temp=1."""
        tok, _ = self.sampling.decode_forward(logits_dev, k=k, p=p, temp=temp, seeds=seeds, tt_out_tok=tt_out_tok)
        return tok

    # ------------------------------------------------------------------
    # prefill
    # ------------------------------------------------------------------

    def prefill_tokens(
        self,
        tokens,
        *,
        page_table_dev,
        user_ids=None,
        return_all_logits=False,
        return_device_last=False,
    ):
        """Run prefill for tokens (torch [B, S], real logical length S — any
        S >= 1, no alignment requirement) against the paged cache/user slots.

        Chunks internally at ``prefill_chunk``; the caller owns nothing but
        logical token ids. Returns host logits:
        - default: (B, 1, vocab) at the last prompt position
        - return_all_logits: (B, S, vocab) at every position
        - return_device_last: instead returns the device tensor
          (1,1,B,vocab_local) of last-position vocab-sharded logits
          (single-chunk batches only), for on-device first-token sampling.
        """
        B, S = tokens.shape
        if user_ids is None:
            user_ids = list(range(B))
        assert B <= self.max_batch
        chunk = self.fpol.prefill_chunk
        if B > 1:
            assert S <= chunk, "batched single-call prefill supports S <= prefill_chunk; longer prompts run per-user"

        all_logits = [] if return_all_logits else None
        last_rows = None  # (1,1,B,hidden) device rows at the last position
        n_chunks = -(-S // chunk)
        for ci in range(n_chunks):
            s0, s1 = ci * chunk, min((ci + 1) * chunk, S)
            x = self.embed_tokens(tokens[:, s0:s1])  # (1,1,B*(s1-s0),hidden)
            x = ttnn.reshape(x, (1, B, s1 - s0, self.hidden))
            for layer in self.layers:
                x = layer.prefill_forward(
                    x,
                    user_id=user_ids[0],
                    user_ids=user_ids,
                    page_table=page_table_dev,
                    chunk_start_idx=s0,
                )
            rows = ttnn.reshape(x, (1, 1, B * (s1 - s0), self.hidden))
            if return_all_logits:
                rc = self.fpol.logits_row_chunk
                n_rows = B * (s1 - s0)
                for r0 in range(0, n_rows, rc):
                    r1 = min(r0 + rc, n_rows)
                    sl = ttnn.slice(rows, (0, 0, r0, 0), (1, 1, r1, self.hidden))
                    lg = self.lm_head_prefill_rows(sl)
                    all_logits.append(self.logits_to_host(lg))
                    ttnn.deallocate(lg)
            if ci == n_chunks - 1:
                # last-position row per user: position (s1-s0-1) within this chunk
                last = ttnn.slice(
                    ttnn.reshape(rows, (1, B, s1 - s0, self.hidden)),
                    (0, 0, s1 - s0 - 1, 0),
                    (1, B, s1 - s0, self.hidden),
                )
                last_rows = ttnn.reshape(last, (1, 1, B, self.hidden))

        if return_all_logits:
            full = torch.cat(all_logits, dim=0).reshape(B, S, self.vocab)
            return full
        logits_dev = self.lm_head_decode(last_rows)
        if return_device_last:
            return logits_dev
        host = self.logits_to_host(logits_dev)  # (B*pad, vocab) — slice B rows
        return host[:B].reshape(B, 1, self.vocab)

    # ------------------------------------------------------------------
    # state management
    # ------------------------------------------------------------------

    def kv_cache_handles(self):
        """[[k_cache, v_cache], ...] per attention layer (device tensors)."""
        return [[l.mixer.k_cache, l.mixer.v_cache] for l in self.attn_layers]

    def reset_states(self):
        """Zero the paged KV caches and mamba recurrent states in place
        (device-side; no reallocation, traces stay valid)."""
        for l in self.attn_layers:
            ttnn.multiply_(l.mixer.k_cache, 0.0)
            ttnn.multiply_(l.mixer.v_cache, 0.0)
        for l in self.mamba_layers:
            ttnn.multiply_(l.mixer.conv_state, 0.0)
            ttnn.multiply_(l.mixer.ssm_state, 0.0)

    # ------------------------------------------------------------------
    # capacity accounting (context contract evidence)
    # ------------------------------------------------------------------

    def device_dram_usage(self):
        """Per-device DRAM memory view (post-construction), for the
        context-contract capacity recomputation. Returns the ttnn memory
        view object (total/allocated bytes per device)."""
        return ttnn.get_memory_view(self.mesh, ttnn.BufferType.DRAM)
