# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""Functional TTNN decoder layer for nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-NVFP4.

NemotronH hybrid decoder: every block is ``residual + mixer(rms_norm(x))`` where
the mixer is one of three kinds (``config.layers_block_type[layer_idx]``):

- ``mamba``: Mamba2 mixer (in_proj -> causal depthwise conv(k=4) -> SSD selective
  scan -> gated group RMSNorm -> out_proj). Prefill uses the chunked SSD
  algorithm (chunk 128) built from matmuls/exp/masks; decode is the recurrent
  state update. Conv and SSM states live in persistent per-user device tensors.
- ``attention``: NoPE GQA attention (32 Q heads / 2 KV heads, head_dim 128, no
  rotary embedding) with a paged KV cache. Prefill uses causal flash SDPA (or
  chunked SDPA against the paged cache for continuation chunks); decode uses
  paged flash-decode with a current-position tensor.
- ``moe``: sigmoid router + bias-corrected top-6 of 128 non-gated experts
  (up -> relu^2 -> down) via ttnn.sparse_matmul, plus an always-on shared
  expert, ``routed_scaling_factor`` 2.5 and top-k weight normalization.

Prefill/decode contract
-----------------------

``FunctionalDecoder.from_state_dict(state_dict, *, hf_config, layer_idx,
mesh_device, max_batch_size, max_seq_len, paged_config, dtype)`` builds the
layer from a module-local dequantized state dict (see ``hf_weights.py``).

``prefill_forward(hidden_states, *, user_id=0, page_table=None,
chunk_start_idx=0, user_ids=None)``:
  - ``hidden_states``: ttnn bf16 TILE tensor, shape ``(1, B, S, hidden)`` with
    the *logical* S (any ``1 <= S <= max_seq_len``; padding to tile/chunk
    boundaries is handled internally and outputs are sliced back).
  - ``page_table``: int32 device tensor ``(B, blocks_per_user)`` mapping virtual
    to physical KV blocks (attention kind only).
  - ``chunk_start_idx``: python int; nonzero continues a chunked prefill for
    ``user_id`` (B must be 1): attention attends to cached tokens
    ``[0, chunk_start_idx)`` via chunked SDPA, mamba carries conv/SSM state.
  - Fills the paged KV cache (attention) / writes conv+SSM state slots (mamba).
  - Returns ``(1, B, S, hidden)``.

``decode_forward(hidden_states, *, cur_pos_tensor=None, page_table=None)``:
  - ``hidden_states``: ``(1, 1, B, hidden)`` with ``B == max_batch_size``.
  - ``cur_pos_tensor``: int32 ``(B,)`` current positions (attention kind).
  - Entirely device-side ops (trace-capturable); persistent states are updated
    in place with ``ttnn.copy``.
  - Returns ``(1, 1, B, hidden)``.
"""

from dataclasses import dataclass

from loguru import logger

import ttnn
from models.common.lightweightmodule import LightweightModule

TILE = 32
NEG_INF = -1e9


@dataclass
class PagedCacheConfig:
    block_size: int = 64
    max_num_blocks: int = 2048


def _hifi4_fp32acc(mesh_device):
    return ttnn.init_device_compute_kernel_config(
        mesh_device.arch(),
        math_fidelity=ttnn.MathFidelity.HiFi4,
        math_approx_mode=False,
        fp32_dest_acc_en=True,
        packer_l1_acc=True,
    )


def _to_dev(mesh_device, torch_tensor, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT):
    return ttnn.as_tensor(
        torch_tensor,
        dtype=dtype,
        layout=layout,
        device=mesh_device,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )


def _pad_seq(x, target_len, dim=2):
    """Zero-pad tensor along `dim` (logical) up to target_len."""
    if x.shape[dim] == target_len:
        return x
    spec = [(0, 0)] * 4
    spec[dim] = (0, target_len - x.shape[dim])
    return ttnn.pad(x, spec, value=0.0)


class FunctionalDecoder(LightweightModule):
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
        )

    def __init__(
        self, state_dict, *, hf_config, layer_idx, mesh_device, max_batch_size, max_seq_len, paged_config, dtype
    ):
        self.mesh_device = mesh_device
        self.hidden_size = hf_config.hidden_size
        self.layer_idx = layer_idx
        self.kind = hf_config.layers_block_type[layer_idx]
        self.eps = hf_config.layer_norm_epsilon
        self.compute_config = _hifi4_fp32acc(mesh_device)
        self.norm_weight = _to_dev(mesh_device, state_dict["norm.weight"].reshape(1, 1, 1, -1), dtype)

        mixer_sd = {k[len("mixer.") :]: v for k, v in state_dict.items() if k.startswith("mixer.")}
        if self.kind == "mamba":
            self.mixer = _MambaMixer(
                mixer_sd, hf_config, mesh_device, max_batch_size, max_seq_len, dtype, self.compute_config
            )
        elif self.kind == "attention":
            self.mixer = _AttentionMixer(
                mixer_sd, hf_config, mesh_device, max_batch_size, paged_config, dtype, self.compute_config
            )
        elif self.kind == "moe":
            self.mixer = _MoEMixer(mixer_sd, hf_config, mesh_device, dtype, self.compute_config)
        else:
            raise ValueError(f"Unsupported layer kind {self.kind!r} at layer {layer_idx}")

    def _norm(self, x):
        return ttnn.rms_norm(x, weight=self.norm_weight, epsilon=self.eps, compute_kernel_config=self.compute_config)

    def prefill_forward(self, hidden_states, *, user_id=0, page_table=None, chunk_start_idx=0, user_ids=None):
        residual = hidden_states
        normed = self._norm(hidden_states)
        out = self.mixer.prefill(
            normed, user_id=user_id, page_table=page_table, chunk_start_idx=chunk_start_idx, user_ids=user_ids
        )
        return ttnn.add(residual, out)

    def decode_forward(self, hidden_states, *, cur_pos_tensor=None, page_table=None):
        residual = hidden_states
        normed = self._norm(hidden_states)
        out = self.mixer.decode(normed, cur_pos_tensor=cur_pos_tensor, page_table=page_table)
        return ttnn.add(residual, out)

    def forward(self, *args, mode="decode", **kwargs):
        if mode == "prefill":
            return self.prefill_forward(*args, **kwargs)
        return self.decode_forward(*args, **kwargs)


# ---------------------------------------------------------------------------
# Mamba2 mixer
# ---------------------------------------------------------------------------


class _MambaMixer:
    CHUNK = 128

    def __init__(self, sd, cfg, mesh_device, max_batch_size, max_seq_len, dtype, compute_config):
        import torch  # setup-time only

        self.mesh = mesh_device
        self.cc = compute_config
        self.dtype = dtype
        self.hidden = cfg.hidden_size
        self.heads = cfg.mamba_num_heads
        self.head_dim = cfg.mamba_head_dim
        self.inter = self.heads * self.head_dim
        self.groups = cfg.n_groups
        self.state = cfg.ssm_state_size
        self.gsize = self.inter // self.groups  # gated-norm group size
        self.kernel = cfg.conv_kernel
        self.conv_dim = self.inter + 2 * self.groups * self.state
        self.dt_min = cfg.time_step_min
        self.eps = cfg.layer_norm_epsilon
        self.max_batch = max_batch_size
        self.max_chunks = -(-max_seq_len // self.CHUNK)
        assert self.kernel == 4, "conv shift constants assume conv_kernel=4"
        heads_per_group = self.heads // self.groups

        # Projections (transpose torch Linear weights for ttnn.linear).
        self.in_proj = _to_dev(mesh_device, sd["in_proj.weight"].T.contiguous(), dtype)
        self.out_proj = _to_dev(mesh_device, sd["out_proj.weight"].T.contiguous(), dtype)

        # Depthwise conv weights: (conv_dim, 1, 4) -> per-tap rows + decode block.
        w_conv = sd["conv1d.weight"].float().squeeze(1)  # (conv_dim, 4)
        self.conv_taps = [
            _to_dev(mesh_device, w_conv[:, k].reshape(1, 1, 1, self.conv_dim), dtype) for k in range(self.kernel)
        ]
        conv_block = w_conv.T.reshape(1, 1, self.kernel, self.conv_dim)
        self.conv_block = _to_dev(mesh_device, conv_block, dtype)
        self.conv_bias = _to_dev(mesh_device, sd["conv1d.bias"].float().reshape(1, 1, 1, self.conv_dim), dtype)

        # SSM parameters (fp32 for the dt/decay path).
        A = -torch.exp(sd["A_log"].float())  # (heads,) negative
        self.A_row = _to_dev(mesh_device, A.reshape(1, 1, 1, self.heads), ttnn.float32)
        self.dt_bias_row = _to_dev(mesh_device, sd["dt_bias"].float().reshape(1, 1, 1, self.heads), ttnn.float32)
        D = sd["D"].float()
        self.D_row = _to_dev(mesh_device, D.repeat_interleave(self.head_dim).reshape(1, 1, 1, self.inter), dtype)
        self.gated_norm_weight = _to_dev(mesh_device, sd["norm.weight"].float().reshape(1, 1, 1, self.inter), dtype)

        # Constant masks / helper matrices.
        l = self.CHUNK
        triu_l = torch.triu(torch.ones(l, l))  # [k, i] = 1 for k <= i  (cumsum via matmul)
        self.triu_l = _to_dev(mesh_device, triu_l.reshape(1, 1, l, l), ttnn.float32)
        mask_l = torch.where(torch.tril(torch.ones(l, l)).bool(), 0.0, NEG_INF)
        self.mask_l = _to_dev(mesh_device, mask_l.reshape(1, 1, l, l), ttnn.float32)

        cmax = self.max_chunks + 1
        triu_c = torch.triu(torch.ones(cmax, cmax))
        self.triu_c = _to_dev(mesh_device, triu_c.reshape(1, 1, cmax, cmax), ttnn.float32)
        mask_c = torch.where(torch.tril(torch.ones(cmax, cmax)).bool(), 0.0, NEG_INF)
        self.mask_c = _to_dev(mesh_device, mask_c.reshape(1, 1, cmax, cmax), ttnn.float32)
        # u = A_last @ place_u pads a leading zero column: (C,) -> (0, C entries).
        place_u = torch.zeros(cmax - 1, cmax)
        place_u[torch.arange(cmax - 1), torch.arange(1, cmax)] = 1.0
        self.place_u = _to_dev(mesh_device, place_u.reshape(1, 1, cmax - 1, cmax), ttnn.float32)

        # Conv-state helpers: state layout (B, 1, 32, conv_dim); rows 29..31 hold
        # the last three raw (pre-conv) xBC inputs, most recent at row 31.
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
        # Batch-replicated copies for decode: ttnn.matmul does not broadcast a
        # batch-1 in0 against a batched in1.
        self.shift_up_b = _to_dev(mesh_device, shift.reshape(1, 1, TILE, TILE).repeat(max_batch_size, 1, 1, 1), dtype)
        e31 = torch.zeros(TILE, 1)
        e31[TILE - 1, 0] = 1.0
        self.e31_col_b = _to_dev(mesh_device, e31.reshape(1, 1, TILE, 1).repeat(max_batch_size, 1, 1, 1), dtype)

        # Persistent per-user states.
        self.conv_state = _to_dev(mesh_device, torch.zeros(max_batch_size, 1, TILE, self.conv_dim), dtype)
        self.ssm_state = _to_dev(
            mesh_device, torch.zeros(max_batch_size, self.heads, self.state, self.head_dim), ttnn.float32
        )
        self._hpg = heads_per_group

    # -- shared helpers ---------------------------------------------------

    def _dt_activation(self, dt_raw):
        """softplus(dt + dt_bias) clamped to time_step_min, in fp32. (.., T, heads)"""
        dt = ttnn.typecast(dt_raw, ttnn.float32)
        dt = ttnn.add(dt, self.dt_bias_row)
        dt = ttnn.softplus(dt, beta=1.0, threshold=20.0)
        return ttnn.maximum(dt, self.dt_min)

    def _gated_norm_out(self, y, gate, out_rows_shape):
        """y, gate: (..., T, inter) -> gated group RMSNorm -> out_proj."""
        z = ttnn.multiply(y, ttnn.silu(gate))
        b, _, t, _ = out_rows_shape
        zg = ttnn.reshape(z, (b, t, self.groups, self.gsize))
        zg = ttnn.rms_norm(zg, epsilon=self.eps, compute_kernel_config=self.cc)
        z = ttnn.reshape(zg, out_rows_shape)
        z = ttnn.multiply(z, self.gated_norm_weight)
        return ttnn.linear(z, self.out_proj, compute_kernel_config=self.cc, dtype=self.dtype)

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

        proj = ttnn.linear(
            ttnn.reshape(x, (1, 1, B * S, self.hidden)),
            self.in_proj,
            compute_kernel_config=self.cc,
            dtype=self.dtype,
        )
        proj = ttnn.reshape(proj, (B, 1, S, proj.shape[-1]))
        gate = ttnn.slice(proj, (0, 0, 0, 0), (B, 1, S, self.inter))
        xBC = ttnn.slice(proj, (0, 0, 0, self.inter), (B, 1, S, self.inter + self.conv_dim))
        dt_raw = ttnn.slice(proj, (0, 0, 0, self.inter + self.conv_dim), (B, 1, S, proj.shape[-1]))

        # Causal depthwise conv (kernel 4): sum of shifted taps over a
        # front-extended input. Front context: zeros for a fresh prefill, or the
        # last 3 cached raw inputs when continuing a chunked prefill.
        if chunk_start_idx:
            prev_state = ttnn.slice(self.conv_state, (user_id, 0, 0, 0), (user_id + 1, 1, TILE, self.conv_dim))
            front = ttnn.matmul(self.sel_top3, prev_state, compute_kernel_config=self.cc)  # (1,1,3,conv_dim)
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

        # Save conv state (last up-to-3 raw xBC rows -> rows 29..31 of the slot).
        k_tail = min(3, S if not chunk_start_idx else 3)
        if chunk_start_idx and S < 3:
            # Rare: tiny continuation chunk; combine cached rows with new ones.
            merged = ttnn.matmul(self.shift_up, prev_state, compute_kernel_config=self.cc)
            if S == 2:
                merged = ttnn.matmul(self.shift_up, merged, compute_kernel_config=self.cc)
            add_new = ttnn.matmul(
                self.tail_placers[S],
                ttnn.slice(xBC, (0, 0, 0, 0), (1, 1, S, self.conv_dim)),
                compute_kernel_config=self.cc,
            )
            new_conv_state = ttnn.add(merged, add_new)
        else:
            tail = ttnn.slice(xBC, (0, 0, S - k_tail, 0), (B, 1, S, self.conv_dim))
            if B == 1:
                new_conv_state = ttnn.matmul(self.tail_placers[k_tail], tail, compute_kernel_config=self.cc)
            else:
                new_conv_state = None  # handled per-user below
        for bi, uid in enumerate(user_ids):
            if B == 1:
                ttnn.fill_cache(self.conv_state, ttnn.typecast(new_conv_state, self.dtype), batch_idx=uid)
            else:
                tail_b = ttnn.slice(xBC, (bi, 0, S - k_tail, 0), (bi + 1, 1, S, self.conv_dim))
                st = ttnn.matmul(self.tail_placers[k_tail], tail_b, compute_kernel_config=self.cc)
                ttnn.fill_cache(self.conv_state, ttnn.typecast(st, self.dtype), batch_idx=uid)

        xs = ttnn.slice(conv, (0, 0, 0, 0), (B, 1, S, self.inter))
        Bg = ttnn.slice(conv, (0, 0, 0, self.inter), (B, 1, S, self.inter + G * N))
        Cg = ttnn.slice(conv, (0, 0, 0, self.inter + G * N), (B, 1, S, self.conv_dim))

        # dt path in fp32.
        dt = self._dt_activation(dt_raw)  # (B,1,S,H) fp32
        A_dt = ttnn.multiply(dt, self.A_row)  # (B,1,S,H) fp32, negative

        # Scale x by dt per head: (B,S,H,P) * (B,S,H,1).
        x_h = ttnn.reshape(xs, (B, S, H, P))
        dt_b = ttnn.typecast(dt, self.dtype)
        dt_col = ttnn.reshape(dt_b, (B, S, H, 1))
        x_dt = ttnn.multiply(x_h, dt_col)

        # D residual on the raw (un-scaled) x.
        d_res = ttnn.multiply(xs, self.D_row)  # (B,1,S,inter)

        # Pad to chunk multiple and reorganize into (B*C, H, l, ·).
        x_dt = _pad_seq(ttnn.reshape(x_dt, (B, 1, S, self.inter)), S_pad)
        x_dt = ttnn.permute(ttnn.reshape(x_dt, (B * C, l, H, P)), (0, 2, 1, 3))  # (BC,H,l,P)
        A_dt = _pad_seq(A_dt, S_pad)
        A_c = ttnn.permute(ttnn.reshape(A_dt, (B * C, l, H, 1)), (0, 2, 3, 1))  # (BC,H,1,l) fp32

        def to_heads(t):  # (B,1,S,G*N) -> (BC,H,l,N)
            t = _pad_seq(t, S_pad)
            t = ttnn.permute(ttnn.reshape(t, (B * C, l, G, N)), (0, 2, 1, 3))  # (BC,G,l,N)
            return ttnn.repeat_interleave(t, self._hpg, dim=1)

        B_h = to_heads(Bg)
        C_h = to_heads(Cg)

        # Intra-chunk decay L = exp(segsum(A)) (masked below diag in log space).
        cs = ttnn.matmul(A_c, self.triu_l, compute_kernel_config=self.cc, dtype=ttnn.float32)  # (BC,H,1,l)
        cs_col = ttnn.permute(cs, (0, 1, 3, 2))  # (BC,H,l,1)
        diff = ttnn.subtract(cs_col, cs)  # (BC,H,l,l)
        L = ttnn.exp(ttnn.add(diff, self.mask_l))
        L = ttnn.typecast(L, self.dtype)

        Gmat = ttnn.matmul(C_h, ttnn.permute(B_h, (0, 1, 3, 2)), compute_kernel_config=self.cc, dtype=self.dtype)
        M = ttnn.multiply(Gmat, L)
        Y_diag = ttnn.matmul(M, x_dt, compute_kernel_config=self.cc, dtype=self.dtype)  # (BC,H,l,P)

        # Per-chunk states: (B_h * decay)^T @ x_dt.
        cs_last = ttnn.slice(cs, (0, 0, 0, l - 1), (B * C, H, 1, l))  # (BC,H,1,1)
        ds = ttnn.exp(ttnn.subtract(cs_last, cs))  # (BC,H,1,l)
        ds_col = ttnn.typecast(ttnn.permute(ds, (0, 1, 3, 2)), self.dtype)  # (BC,H,l,1)
        B_decay = ttnn.multiply(B_h, ds_col)
        states = ttnn.matmul(
            ttnn.permute(B_decay, (0, 1, 3, 2)), x_dt, compute_kernel_config=self.cc, dtype=ttnn.float32
        )  # (BC,H,N,P)

        # Inter-chunk recurrence.
        c1 = C + 1
        A_last = ttnn.reshape(cs_last, (B, C, H, 1))
        A_last = ttnn.permute(A_last, (0, 2, 3, 1))  # (B,H,1,C)
        place_u = ttnn.slice(self.place_u, (0, 0, 0, 0), (1, 1, C, c1))
        u = ttnn.matmul(A_last, place_u, compute_kernel_config=self.cc, dtype=ttnn.float32)  # (B,H,1,C+1)
        triu_c = ttnn.slice(self.triu_c, (0, 0, 0, 0), (1, 1, c1, c1))
        cs2 = ttnn.matmul(u, triu_c, compute_kernel_config=self.cc, dtype=ttnn.float32)
        mask_c = ttnn.slice(self.mask_c, (0, 0, 0, 0), (1, 1, c1, c1))
        decay_chunk = ttnn.exp(ttnn.add(ttnn.subtract(ttnn.permute(cs2, (0, 1, 3, 2)), cs2), mask_c))

        states_seq = ttnn.permute(ttnn.reshape(states, (B, C, H, N * P)), (0, 2, 1, 3))  # (B,H,C,NP)
        # Prepend a leading zero row (or the carried state) per (B,H): front-pad
        # via a row-major round trip (prefill is not trace-captured).
        states_padded = ttnn.to_layout(states_seq, ttnn.ROW_MAJOR_LAYOUT)
        states_padded = ttnn.pad(states_padded, [(0, 0), (0, 0), (1, 0), (0, 0)], value=0.0)
        states_padded = ttnn.to_layout(states_padded, ttnn.TILE_LAYOUT)
        if chunk_start_idx:
            init = ttnn.slice(self.ssm_state, (user_id, 0, 0, 0), (user_id + 1, H, N, P))
            init = ttnn.reshape(init, (1, H, 1, N * P))
            init_pad = ttnn.pad(init, [(0, 0), (0, 0), (0, C), (0, 0)], value=0.0)
            states_padded = ttnn.add(states_padded, init_pad)
        new_states = ttnn.matmul(decay_chunk, states_padded, compute_kernel_config=self.cc, dtype=ttnn.float32)

        prev = ttnn.slice(new_states, (0, 0, 0, 0), (B, H, C, N * P))
        prev = ttnn.reshape(ttnn.permute(prev, (0, 2, 1, 3)), (B * C, H, N, P))
        prev_b = ttnn.typecast(prev, self.dtype)

        final = ttnn.slice(new_states, (0, 0, C, 0), (B, H, c1, N * P))  # (B,H,1,NP)
        for bi, uid in enumerate(user_ids):
            fin_b = ttnn.slice(final, (bi, 0, 0, 0), (bi + 1, H, 1, N * P))
            fin_b = ttnn.reshape(fin_b, (1, H, N, P))
            ttnn.fill_cache(self.ssm_state, fin_b, batch_idx=uid)

        sdo = ttnn.typecast(ttnn.permute(ttnn.exp(cs), (0, 1, 3, 2)), self.dtype)  # (BC,H,l,1)
        Y_off = ttnn.matmul(C_h, prev_b, compute_kernel_config=self.cc, dtype=self.dtype)
        Y_off = ttnn.multiply(Y_off, sdo)

        y = ttnn.add(Y_diag, Y_off)  # (BC,H,l,P)
        y = ttnn.reshape(ttnn.permute(y, (0, 2, 1, 3)), (B, 1, S_pad, self.inter))
        if S_pad != S:
            y = ttnn.slice(y, (0, 0, 0, 0), (B, 1, S, self.inter))
        y = ttnn.add(y, d_res)

        out = self._gated_norm_out(y, gate, (B, 1, S, self.inter))
        return ttnn.reshape(out, (1, B, S, self.hidden))

    # -- decode -----------------------------------------------------------

    def decode(self, x, *, cur_pos_tensor=None, page_table=None):
        Bt = x.shape[2]  # batch as token rows
        H, P, N, G = self.heads, self.head_dim, self.state, self.groups

        proj = ttnn.linear(x, self.in_proj, compute_kernel_config=self.cc, dtype=self.dtype)  # (1,1,B,10304)
        gate = ttnn.slice(proj, (0, 0, 0, 0), (1, 1, Bt, self.inter))
        xBC_new = ttnn.slice(proj, (0, 0, 0, self.inter), (1, 1, Bt, self.inter + self.conv_dim))
        dt_raw = ttnn.slice(proj, (0, 0, 0, self.inter + self.conv_dim), (1, 1, Bt, proj.shape[-1]))

        # Shift conv state up one row and place the new raw input at row 31.
        xBC_rows = ttnn.reshape(xBC_new, (Bt, 1, 1, self.conv_dim))
        shifted = ttnn.matmul(self.shift_up_b, self.conv_state, compute_kernel_config=self.cc, dtype=self.dtype)
        placed = ttnn.matmul(self.e31_col_b, xBC_rows, compute_kernel_config=self.cc, dtype=self.dtype)
        new_conv_state = ttnn.add(shifted, placed)
        ttnn.copy(new_conv_state, self.conv_state)

        # Conv output at the new position: dot product of the last 4 rows with taps.
        window = ttnn.slice(new_conv_state, (0, 0, TILE - self.kernel, 0), (Bt, 1, TILE, self.conv_dim))
        conv = ttnn.multiply(window, self.conv_block)
        conv = ttnn.sum(conv, dim=2, keepdim=True)  # (B,1,1,conv_dim)
        conv = ttnn.add(conv, self.conv_bias)
        conv = ttnn.silu(conv)

        xs = ttnn.slice(conv, (0, 0, 0, 0), (Bt, 1, 1, self.inter))
        Bg = ttnn.slice(conv, (0, 0, 0, self.inter), (Bt, 1, 1, self.inter + G * N))
        Cg = ttnn.slice(conv, (0, 0, 0, self.inter + G * N), (Bt, 1, 1, self.conv_dim))

        dt = self._dt_activation(dt_raw)  # (1,1,B,H) fp32
        dtA = ttnn.multiply(dt, self.A_row)
        dA = ttnn.exp(ttnn.reshape(dtA, (Bt, H, 1, 1)))  # (B,H,1,1) fp32
        dt_h = ttnn.reshape(dt, (Bt, H, 1, 1))  # fp32

        B_row = ttnn.repeat_interleave(ttnn.reshape(Bg, (Bt, G, 1, N)), self._hpg, dim=1)  # (B,H,1,N)
        C_row = ttnn.repeat_interleave(ttnn.reshape(Cg, (Bt, G, 1, N)), self._hpg, dim=1)
        x_row = ttnn.reshape(xs, (Bt, H, 1, P))

        outer = ttnn.matmul(
            ttnn.permute(B_row, (0, 1, 3, 2)), x_row, compute_kernel_config=self.cc, dtype=ttnn.float32
        )  # (B,H,N,P)
        dBx = ttnn.multiply(outer, dt_h)
        new_state = ttnn.add(ttnn.multiply(self.ssm_state, dA), dBx)
        ttnn.copy(new_state, self.ssm_state)

        state_b = ttnn.typecast(new_state, self.dtype)
        y = ttnn.matmul(C_row, state_b, compute_kernel_config=self.cc, dtype=self.dtype)  # (B,H,1,P)
        y = ttnn.add(y, ttnn.multiply(x_row, ttnn.reshape(self.D_row, (1, H, 1, P))))
        y = ttnn.reshape(y, (1, 1, Bt, self.inter))

        return self._gated_norm_out(y, gate, (1, 1, Bt, self.inter))


# ---------------------------------------------------------------------------
# Attention mixer (NoPE, GQA, paged KV cache)
# ---------------------------------------------------------------------------


class _AttentionMixer:
    def __init__(self, sd, cfg, mesh_device, max_batch_size, paged_config, dtype, compute_config):
        import torch  # setup-time only

        self.mesh = mesh_device
        self.cc = compute_config
        self.dtype = dtype
        self.hidden = cfg.hidden_size
        self.n_heads = cfg.num_attention_heads
        self.n_kv = cfg.num_key_value_heads
        self.head_dim = cfg.head_dim
        self.scale = self.head_dim**-0.5
        self.max_batch = max_batch_size
        self.paged = paged_config

        wq, wk, wv = sd["q_proj.weight"], sd["k_proj.weight"], sd["v_proj.weight"]
        wqkv = torch.cat([wq, wk, wv], dim=0).T.contiguous()  # (hidden, (nq+2nkv)*dh)
        self.wqkv = _to_dev(mesh_device, wqkv, dtype)
        self.wo = _to_dev(mesh_device, sd["o_proj.weight"].T.contiguous(), dtype)

        cache_shape = (paged_config.max_num_blocks, self.n_kv, paged_config.block_size, self.head_dim)
        self.k_cache = _to_dev(mesh_device, torch.zeros(cache_shape), dtype)
        self.v_cache = _to_dev(mesh_device, torch.zeros(cache_shape), dtype)

        grid = ttnn.CoreCoord(8, 8)
        batch_grid = ttnn.num_cores_to_corerangeset(max_batch_size, grid, row_wise=True)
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
        xqkv = ttnn.linear(
            ttnn.reshape(x, (1, 1, B * S, self.hidden)), self.wqkv, compute_kernel_config=self.cc, dtype=self.dtype
        )
        xqkv = _pad_seq(ttnn.reshape(xqkv, (B, 1, S, xqkv.shape[-1])), S_pad)
        q, k, v = ttnn.experimental.nlp_create_qkv_heads(
            xqkv, num_heads=self.n_heads, num_kv_heads=self.n_kv, transpose_k_heads=False
        )

        block = self.paged.block_size
        fill_len = -(-S // block) * block  # cover S with whole blocks
        fill_pad = max(fill_len, S_pad)
        for bi, uid in enumerate(user_ids):
            k_b = ttnn.slice(k, (bi, 0, 0, 0), (bi + 1, self.n_kv, S_pad, self.head_dim))
            v_b = ttnn.slice(v, (bi, 0, 0, 0), (bi + 1, self.n_kv, S_pad, self.head_dim))
            k_b = _pad_seq(k_b, fill_pad)
            v_b = _pad_seq(v_b, fill_pad)
            if fill_len < fill_pad:
                k_b = ttnn.slice(k_b, (0, 0, 0, 0), (1, self.n_kv, fill_len, self.head_dim))
                v_b = ttnn.slice(v_b, (0, 0, 0, 0), (1, self.n_kv, fill_len, self.head_dim))
            if chunk_start_idx:
                # paged_fill_cache always fills from block 0 of the given page
                # table, so pass the slice starting at the chunk's first block.
                start_block = chunk_start_idx // block
                n_blocks = -(-S // block)
                pt_b = ttnn.slice(page_table, (bi, start_block), (bi + 1, start_block + n_blocks))
            else:
                pt_b = ttnn.slice(page_table, (bi, 0), (bi + 1, page_table.shape[1]))
            ttnn.experimental.paged_fill_cache(self.k_cache, k_b, pt_b, batch_idx=0)
            ttnn.experimental.paged_fill_cache(self.v_cache, v_b, pt_b, batch_idx=0)

        if chunk_start_idx:
            # k_chunk_size: as large as the op allows (chunk_start_idx must be
            # divisible by it) — small K chunks accumulate flash-rescale error
            # over very long cached prefixes (measured at a 1M-token prefix:
            # PCC 0.954 default vs 0.995+ with k_chunk 512). NOTE: this pybind
            # rejects the `scale` and Blackhole compute-config kwargs; the op
            # defaults are rsqrt(head_dim) — exactly this model's scale — and
            # the default kernel config.
            k_chunk = min(512, chunk_start_idx & -chunk_start_idx)
            sdpa_pc = ttnn.SDPAProgramConfig(
                compute_with_storage_grid_size=(8, 8),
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
            attn = ttnn.transformer.scaled_dot_product_attention(
                q, k, v, is_causal=True, scale=self.scale, compute_kernel_config=self.cc
            )
        attn = ttnn.experimental.nlp_concat_heads(attn)  # (B,1,S_pad,nq*dh)
        out = ttnn.linear(
            ttnn.reshape(attn, (1, 1, B * S_pad, self.n_heads * self.head_dim)),
            self.wo,
            compute_kernel_config=self.cc,
            dtype=self.dtype,
        )
        out = ttnn.reshape(out, (1, B, S_pad, self.hidden))
        if S_pad != S:
            out = ttnn.slice(out, (0, 0, 0, 0), (1, B, S, self.hidden))
        return out

    def decode(self, x, *, cur_pos_tensor=None, page_table=None):
        if cur_pos_tensor is None or page_table is None:
            raise ValueError("attention decode requires cur_pos_tensor and page_table")
        Bt = x.shape[2]
        xqkv = ttnn.matmul(x, self.wqkv, compute_kernel_config=self.cc, dtype=ttnn.bfloat16)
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

        # Explicit k_chunk_size: the auto-picked K chunk is small, and at long
        # context the flash-decode running-rescale across thousands of chunks
        # accumulates large error (measured: mixer PCC 0.83 at 1M with defaults
        # vs 0.9989 with k_chunk=512; k_chunk=1024 exceeds L1 CBs). The kernel
        # iterates whole K chunks over the page-table-mapped virtual range, so
        # k_chunk must divide page_table_cols * block_size or it reads unmapped
        # blocks (silent garbage on the causal path).
        # k_chunk must be a power of two and divide the virtual length.
        virtual_len = page_table.shape[1] * self.paged.block_size
        k_chunk = min(512, virtual_len & -virtual_len)
        if k_chunk < 512 and virtual_len > 128 * k_chunk and not getattr(self, "_warned_k_chunk", False):
            # Long cached ranges scanned in many small K chunks accumulate
            # flash-rescale error (see work_log step 12). Size page tables so
            # cols * block_size has a 512 power-of-two factor.
            logger.warning(
                f"paged SDPA decode: k_chunk {k_chunk} over virtual length {virtual_len} "
                f"({virtual_len // k_chunk} chunks) risks long-context accuracy; "
                "prefer page tables whose cols*block_size is divisible by 512"
            )
            self._warned_k_chunk = True
        sdpa_pc = ttnn.SDPAProgramConfig(
            compute_with_storage_grid_size=(8, 8),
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
            compute_kernel_config=self.cc,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )
        attn = ttnn.to_memory_config(attn, self.sdpa_out_mem_cfg)
        attn = ttnn.experimental.nlp_concat_heads_decode(attn, num_heads=self.n_heads)  # (1,1,B,nq*dh)
        attn = ttnn.to_memory_config(attn, ttnn.DRAM_MEMORY_CONFIG)
        out = ttnn.matmul(attn, self.wo, compute_kernel_config=self.cc, dtype=self.dtype)
        if out.shape[2] != Bt:  # nlp_concat_heads_decode pads batch rows to a tile
            out = ttnn.slice(out, (0, 0, 0, 0), (1, 1, Bt, self.hidden))
        return out


# ---------------------------------------------------------------------------
# MoE mixer (sigmoid router, top-6 of 128, non-gated relu^2 experts + shared)
# ---------------------------------------------------------------------------


class _MoEMixer:
    # Token rows processed per sparse_matmul call in prefill; bounds the dense
    # (groups, experts, 32, inter) intermediate to a few hundred MB.
    SEQ_CHUNK = 256

    def __init__(self, sd, cfg, mesh_device, dtype, compute_config):
        import torch  # setup-time only

        if cfg.n_group != 1 or cfg.topk_group != 1:
            raise ValueError("group-limited routing (n_group>1) is not supported; target config uses n_group=1")
        if cfg.moe_latent_size is not None:
            raise ValueError("moe_latent_size is not supported; target config uses None")
        self.mesh = mesh_device
        self.cc = compute_config
        self.dtype = dtype
        self.hidden = cfg.hidden_size
        self.E = cfg.n_routed_experts
        self.top_k = cfg.num_experts_per_tok
        self.inter = cfg.moe_intermediate_size
        self.shared_inter = cfg.moe_shared_expert_intermediate_size
        self.norm_topk = cfg.norm_topk_prob
        self.route_scale = cfg.routed_scaling_factor

        self.gate_w = _to_dev(mesh_device, sd["gate.weight"].float().T.contiguous(), ttnn.float32)
        self.gate_bias = _to_dev(
            mesh_device, sd["gate.e_score_correction_bias"].float().reshape(1, 1, 1, self.E), ttnn.float32
        )
        up = sd["experts.up_proj"].transpose(-1, -2).contiguous()  # (E, hidden, inter)
        down = sd["experts.down_proj"].transpose(-1, -2).contiguous()  # (E, inter, hidden)
        self.up_w = _to_dev(mesh_device, up.unsqueeze(0), dtype)
        self.down_w = _to_dev(mesh_device, down.unsqueeze(0), dtype)
        self.shared_up = _to_dev(mesh_device, sd["shared_experts.up_proj.weight"].T.contiguous(), dtype)
        self.shared_down = _to_dev(mesh_device, sd["shared_experts.down_proj.weight"].T.contiguous(), dtype)

    @staticmethod
    def _pc(cores, m, n, in0_block_w, k):
        nt = -(-n // TILE)
        # The sparse matmul factory requires cores_with_work == grid size, i.e.
        # ceil(nt / per_core_n) must equal the (rectangular) core count.
        best = None
        for cx in range(1, 9):
            for cy in range(1, 9):
                nc = cx * cy
                per = -(-nt // nc)
                if -(-nt // per) == nc and (best is None or nc > best[2]):
                    best = (cx, cy, nc)
        cx, cy, ncores = best
        per_core_n = -(-nt // ncores)
        kt = -(-k // TILE)
        if kt % in0_block_w != 0:
            divisors = [d for d in range(2, in0_block_w + 1) if kt % d == 0]
            in0_block_w = max(divisors) if divisors else kt
        return ttnn.MatmulMultiCoreReuseMultiCast1DProgramConfig(
            compute_with_storage_grid_size=ttnn.CoreCoord(cx, cy),
            in0_block_w=in0_block_w,
            out_subblock_h=1,
            out_subblock_w=1,
            out_block_h=1,
            out_block_w=1,
            per_core_M=max(TILE, m) // TILE,
            per_core_N=per_core_n,
            fuse_batch=False,
            fused_activation=None,
            mcast_in0=True,
        )

    def _route(self, x_rows, T):
        """x_rows: (1,1,T,hidden). Returns dense per-token routed weights (1,1,T,E) fp32."""
        logits = ttnn.matmul(
            ttnn.typecast(x_rows, ttnn.float32), self.gate_w, compute_kernel_config=self.cc, dtype=ttnn.float32
        )
        scores = ttnn.sigmoid(logits)
        choice = ttnn.add(scores, self.gate_bias)
        choice2 = ttnn.reshape(choice, (T, self.E))
        # The correction bias is large (~40) while score gaps are ~1e-3, so a
        # direct bf16 topk collapses candidates. Subtract the per-row max in
        # fp32 first (ordering-preserving) so bf16 resolves the near-top gaps.
        choice2 = ttnn.subtract(choice2, ttnn.max(choice2, dim=1, keepdim=True))
        vals, idx = ttnn.topk(ttnn.typecast(choice2, ttnn.bfloat16), k=self.top_k, dim=-1, sorted=True)
        ones = ttnn.ones_like(vals)
        sel = ttnn.scatter(
            ttnn.zeros_like(ttnn.reshape(ttnn.typecast(scores, ttnn.bfloat16), (T, self.E))), dim=1, index=idx, src=ones
        )
        sel = ttnn.typecast(sel, ttnn.float32)
        weights = ttnn.multiply(ttnn.reshape(scores, (T, self.E)), sel)
        if self.norm_topk:
            denom = ttnn.add(ttnn.sum(weights, dim=1, keepdim=True), 1e-20)
            weights = ttnn.divide(weights, denom)
        weights = ttnn.multiply(weights, self.route_scale)
        return ttnn.reshape(weights, (1, 1, T, self.E))

    def _experts(self, x_rows, weights, T):
        """Routed experts on (1,1,T,hidden) with dense (1,1,T,E) weights; T % 32 == 0."""
        G = T // TILE
        x4 = ttnn.reshape(x_rows, (1, G, TILE, self.hidden))

        # Group-level sparsity: an expert is computed for a 32-token group if any
        # token in the group routed to it.
        wg = ttnn.reshape(weights, (1, G, TILE, self.E))
        union = ttnn.max(wg, dim=2, keepdim=True)  # (1,G,1,E)
        sparsity = ttnn.gtz(ttnn.permute(union, (0, 2, 1, 3)))  # (1,1,G,E)
        sparsity = ttnn.typecast(ttnn.to_layout(sparsity, ttnn.ROW_MAJOR_LAYOUT), ttnn.bfloat16)
        expert_union = ttnn.gtz(ttnn.max(union, dim=1, keepdim=True))  # (1,1,1,E)
        expert_union = ttnn.typecast(ttnn.to_layout(expert_union, ttnn.ROW_MAJOR_LAYOUT), ttnn.bfloat16)

        up = ttnn.sparse_matmul(
            x4,
            self.up_w,
            sparsity=sparsity,
            nnz=None,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            output_tile=ttnn.Tile([TILE, TILE]),
            program_config=self._pc((8, 8), TILE, self.inter, 4, self.hidden),
            dtype=self.dtype,
        )  # (1,G,1,E,32,inter)
        act = ttnn.relu(up)
        act = ttnn.multiply(act, act)
        act = ttnn.reshape(act, (G, self.E, TILE, self.inter))
        act = ttnn.permute(act, (1, 0, 2, 3))  # (E,G,32,inter)
        act = ttnn.reshape(act, (1, self.E, T, self.inter))

        down = ttnn.sparse_matmul(
            act,
            self.down_w,
            sparsity=expert_union,
            nnz=None,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            output_tile=ttnn.Tile([TILE, TILE]),
            is_input_a_sparse=True,
            program_config=self._pc((8, 8), T, self.hidden, 4, self.inter),
            dtype=self.dtype,
        )
        down = ttnn.reshape(down, (1, self.E, T, self.hidden))

        w_e = ttnn.permute(ttnn.reshape(ttnn.typecast(weights, self.dtype), (1, T, self.E, 1)), (0, 2, 1, 3))
        routed = ttnn.multiply(down, w_e)  # (1,E,T,hidden)
        routed = ttnn.sum(routed, dim=1, keepdim=True)  # (1,1,T,hidden)
        return routed

    def _shared(self, x_rows):
        h = ttnn.linear(x_rows, self.shared_up, compute_kernel_config=self.cc, dtype=self.dtype)
        h = ttnn.relu(h)
        h = ttnn.multiply(h, h)
        return ttnn.linear(h, self.shared_down, compute_kernel_config=self.cc, dtype=self.dtype)

    def _forward_rows(self, x_rows, T_logical):
        """x_rows: (1,1,T,hidden) with T tile-aligned; only first T_logical rows meaningful."""
        T = x_rows.shape[2]
        weights = self._route(x_rows, T)
        if T <= self.SEQ_CHUNK:
            routed = self._experts(x_rows, weights, T)
        else:
            parts = []
            for s in range(0, T, self.SEQ_CHUNK):
                e = min(s + self.SEQ_CHUNK, T)
                xs = ttnn.slice(x_rows, (0, 0, s, 0), (1, 1, e, self.hidden))
                ws = ttnn.slice(weights, (0, 0, s, 0), (1, 1, e, self.E))
                parts.append(self._experts(xs, ws, e - s))
            routed = ttnn.concat(parts, dim=2)
        shared = self._shared(x_rows)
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
        Bt = x.shape[2]
        B_pad = ((Bt + TILE - 1) // TILE) * TILE
        rows = _pad_seq(x, B_pad)
        out = self._forward_rows(rows, Bt)
        if B_pad != Bt:
            out = ttnn.slice(out, (0, 0, 0, 0), (1, 1, Bt, self.hidden))
        return out
