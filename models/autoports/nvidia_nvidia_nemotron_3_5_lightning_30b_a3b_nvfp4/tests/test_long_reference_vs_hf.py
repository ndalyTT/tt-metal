# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""Direct (device-free) validation of the long-context CPU references against
the installed HF block, closing the shared-formula-error hole: the long tests
compare TTNN vs tt/long_reference.py, and this file proves long_reference
matches the HF NemotronHBlock itself at lengths the HF naive path can handle.
"""

import torch

from models.autoports.nvidia_nvidia_nemotron_3_5_lightning_30b_a3b_nvfp4.tests.utils import load_config, load_state_dict
from models.autoports.nvidia_nvidia_nemotron_3_5_lightning_30b_a3b_nvfp4.tt.long_reference import (
    attention_rows,
    mamba_mixer_chunked,
)
from models.autoports.nvidia_nvidia_nemotron_3_5_lightning_30b_a3b_nvfp4.tt.reference import (
    build_reference_block,
    reference_prefill,
)
from models.common.utility_functions import comp_pcc

BAR = 0.9999  # same weights, fp32 both sides: only algorithmic reassociation differs


def test_mamba_chunked_reference_matches_hf():
    torch.manual_seed(40)
    cfg = load_config()
    sd = load_state_dict("mamba", real_weights=False)
    ref = build_reference_block(cfg, 0, sd)
    for S in (512, 385):
        x = torch.randn(1, S, cfg.hidden_size) * 0.5
        hf_out, _ = reference_prefill(ref, x)
        mix, _, _ = mamba_mixer_chunked(sd, cfg, ref.norm(x))
        passing, pcc = comp_pcc(hf_out, x + mix, BAR)
        print(f"[mamba long_reference S={S}] pcc={pcc}")
        assert passing, pcc
    # carried-state split must match a single full pass
    S = 512
    x = torch.randn(1, S, cfg.hidden_size) * 0.5
    hf_out, _ = reference_prefill(ref, x)
    xn = ref.norm(x)
    o1, st, tail = mamba_mixer_chunked(sd, cfg, xn[:, :200])
    o2, _, _ = mamba_mixer_chunked(sd, cfg, xn[:, 200:], initial_ssm=st, conv_tail=tail)
    passing, pcc = comp_pcc(hf_out, x + torch.cat([o1, o2], dim=1), BAR)
    print(f"[mamba long_reference carried split] pcc={pcc}")
    assert passing, pcc


def test_attention_rows_reference_matches_hf():
    torch.manual_seed(41)
    cfg = load_config()
    sd = load_state_dict("attention", real_weights=False)
    ref = build_reference_block(cfg, 5, sd)
    S = 512
    x = torch.randn(1, S, cfg.hidden_size) * 0.5
    hf_out, _ = reference_prefill(ref, x)
    xn = ref.norm(x)
    rows = [0, 31, 32, 137, 300, 511]
    o = attention_rows(sd, cfg, xn, rows)
    passing, pcc = comp_pcc(hf_out[0, rows], x[0, rows] + o, BAR)
    print(f"[attention rows long_reference] pcc={pcc}")
    assert passing, pcc
    # kv_prefix path: rows of the tail must match the full-sequence HF output
    split = 320
    kp = (xn[0, :split].float() @ sd["mixer.k_proj.weight"].float().T).reshape(split, 2, -1).transpose(0, 1)
    vp = (xn[0, :split].float() @ sd["mixer.v_proj.weight"].float().T).reshape(split, 2, -1).transpose(0, 1)
    tail_rows = [0, 100, 191]
    o2 = attention_rows(sd, cfg, xn[:, split:], tail_rows, kv_prefix=(kp, vp))
    passing, pcc = comp_pcc(hf_out[0, [split + r for r in tail_rows]], x[0, [split + r for r in tail_rows]] + o2, BAR)
    print(f"[attention rows kv_prefix long_reference] pcc={pcc}")
    assert passing, pcc
