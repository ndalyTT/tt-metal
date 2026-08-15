# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""Memory-sane CPU references for long-sequence tests.

The installed HF ``torch_forward`` SSD path materializes a
(b, chunks, l, l, heads, state) tensor, which explodes past ~1K tokens on the
host. ``mamba_mixer_chunked`` reproduces the same math chunk-by-chunk in fp32
with O(chunk) memory and supports carried initial states (verified against the
HF block at short lengths by tests). ``attention_rows`` computes exact NoPE
causal attention outputs for sampled query rows so long-prefill PCC can be
checked without an O(S^2) full reference.
"""

import torch
import torch.nn.functional as F


@torch.no_grad()
def mamba_mixer_chunked(sd, cfg, x, initial_ssm=None, conv_tail=None, chunk=128):
    """Mamba2 mixer forward (fp32), sequential chunk scan.

    Args:
        sd: module-local state dict (mixer.* keys, torch tensors).
        x: (1, S, hidden) *normed* mixer input, fp32.
        initial_ssm: (heads, state, head_dim) carried state or None.
        conv_tail: (k-1, conv_dim) last raw xBC rows from the previous chunk call.
    Returns: (out (1,S,hidden), final_ssm (heads, state, head_dim), conv_tail (k-1, conv_dim))
    """
    heads = cfg.mamba_num_heads
    P = cfg.mamba_head_dim
    N = cfg.ssm_state_size
    G = cfg.n_groups
    inter = heads * P
    conv_dim = inter + 2 * G * N
    kernel = cfg.conv_kernel
    S = x.shape[1]

    w = lambda k: sd[f"mixer.{k}"].float()
    proj = x[0].float() @ w("in_proj.weight").T  # (S, 10304)
    gate, xBC, dt = proj.split([inter, conv_dim, heads], dim=-1)

    if conv_tail is None:
        conv_tail = torch.zeros(kernel - 1, conv_dim)
    xBC_ext = torch.cat([conv_tail, xBC], dim=0)  # (S+3, conv_dim)
    wc = w("conv1d.weight").squeeze(1)  # (conv_dim, 4)
    conv = sum(xBC_ext[k : k + S] * wc[:, k] for k in range(kernel)) + w("conv1d.bias")
    conv = F.silu(conv)
    new_tail = xBC[-(kernel - 1) :] if S >= kernel - 1 else torch.cat([conv_tail, xBC], 0)[-(kernel - 1) :]

    xs, Bg, Cg = conv.split([inter, G * N, G * N], dim=-1)
    A = -torch.exp(w("A_log"))  # (heads,)
    dt = F.softplus(dt + w("dt_bias"))
    dt = torch.clamp(dt, min=cfg.time_step_min)  # (S, heads)

    hpg = heads // G
    xs = xs.reshape(S, heads, P)
    Bh = Bg.reshape(S, G, N).repeat_interleave(hpg, dim=1)  # (S, heads, N)
    Ch = Cg.reshape(S, G, N).repeat_interleave(hpg, dim=1)

    state = initial_ssm.clone() if initial_ssm is not None else torch.zeros(heads, N, P)
    outs = []
    for s0 in range(0, S, chunk):
        s1 = min(s0 + chunk, S)
        l = s1 - s0
        x_c = xs[s0:s1]  # (l,h,p)
        B_c, C_c = Bh[s0:s1], Ch[s0:s1]
        dt_c = dt[s0:s1]  # (l,h)
        A_dt = dt_c * A  # (l,h)
        x_dt = x_c * dt_c[..., None]

        cs = A_dt.cumsum(0)  # (l,h)
        tril = torch.tril(torch.ones(l, l, dtype=torch.bool))
        diff = cs[:, None, :] - cs[None, :, :]  # (i, j, h)
        Lm = torch.exp(diff.masked_fill(~tril[:, :, None], float("-inf")))  # decay j -> i
        Gm = torch.einsum("ihn,jhn->ijh", C_c, B_c)
        M = Gm * Lm
        y_diag = torch.einsum("ijh,jhp->ihp", M, x_dt)

        decay_in = torch.exp(cs)  # decay from chunk start to position i (inclusive)
        y_off = torch.einsum("ihn,hnp->ihp", C_c * decay_in[..., None], state)

        # State update: state_new = exp(cs_last) * state + sum_j exp(cs_last - cs_j) B_j x_j^T
        decay_out = torch.exp(cs[-1][None, :] - cs)  # (l,h)
        state = torch.exp(cs[-1])[:, None, None] * state + torch.einsum(
            "jhn,jhp->hnp", B_c * decay_out[..., None], x_dt
        )

        y = y_diag + y_off + w("D")[None, :, None] * x_c
        outs.append(y.reshape(l, inter))

    y = torch.cat(outs, dim=0)  # (S, inter)
    # Gated group RMSNorm.
    z = y * F.silu(gate)
    gsize = inter // G
    zg = z.reshape(S, G, gsize)
    zg = zg * torch.rsqrt(zg.pow(2).mean(-1, keepdim=True) + cfg.layer_norm_epsilon)
    z = zg.reshape(S, inter) * w("norm.weight")
    out = z @ w("out_proj.weight").T
    return out[None], state, new_tail


@torch.no_grad()
def attention_rows(sd, cfg, x_normed, rows, kv_prefix=None):
    """Exact NoPE causal attention output for sampled query rows.

    x_normed: (1, S, hidden) normed input (fp32). rows: list of query indices.
    kv_prefix: optional (k_prefix, v_prefix) each (n_kv, S0, head_dim) preceding
        this chunk (for continuation tests); row indices are relative to the chunk.
    Returns (len(rows), hidden) mixer output rows.
    """
    nh, nkv, dh = cfg.num_attention_heads, cfg.num_key_value_heads, cfg.head_dim
    w = lambda k: sd[f"mixer.{k}.weight"].float()
    xs = x_normed[0].float()
    S = xs.shape[0]
    q = (xs @ w("q_proj").T).reshape(S, nh, dh)
    k = (xs @ w("k_proj").T).reshape(S, nkv, dh)
    v = (xs @ w("v_proj").T).reshape(S, nkv, dh)
    S0 = 0
    if kv_prefix is not None:
        kp, vp = kv_prefix
        S0 = kp.shape[1]
    rep = nh // nkv
    outs = []
    scale = dh**-0.5
    for r in rows:
        kr = k[: r + 1]  # (r+1, nkv, dh)
        vr = v[: r + 1]
        if S0:
            kr = torch.cat([kp.transpose(0, 1), kr], dim=0)
            vr = torch.cat([vp.transpose(0, 1), vr], dim=0)
        # GQA without materializing per-Q-head K/V copies (1M-context friendly).
        qr = q[r].reshape(nkv, rep, dh)
        att = torch.einsum("krd,tkd->krt", qr, kr) * scale
        att = att.softmax(dim=-1)
        o = torch.einsum("krt,tkd->krd", att, vr).reshape(nh * dh)
        outs.append(o)
    o = torch.stack(outs)  # (R, nh*dh)
    return o @ w("o_proj").T
