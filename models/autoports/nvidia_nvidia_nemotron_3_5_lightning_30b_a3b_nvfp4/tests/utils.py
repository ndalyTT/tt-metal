# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""Shared helpers for the functional-decoder tests."""

import json
import os

import torch

import ttnn

AUTOPORT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
KIND_LAYER = {"mamba": 0, "attention": 5, "moe": 1}
PCC_BAR = 0.995


def load_config():
    from transformers.models.nemotron_h.configuration_nemotron_h import NemotronHConfig

    with open(os.path.join(AUTOPORT_DIR, "reference", "config.json")) as f:
        return NemotronHConfig.from_dict(json.load(f))


def load_state_dict(kind, real_weights):
    from models.autoports.nvidia_nvidia_nemotron_3_5_lightning_30b_a3b_nvfp4.tt import hf_weights as hw

    cfg = load_config()
    if real_weights:
        return hw.load_block_state_dict(KIND_LAYER[kind], config=cfg)
    with open(os.path.join(AUTOPORT_DIR, "reference", f"weight_stats_{kind}.json")) as f:
        stats = json.load(f)["stats"]
    return hw.synthetic_state_dict_from_stats(stats, seed=KIND_LAYER[kind])


def real_weights_available():
    from models.autoports.nvidia_nvidia_nemotron_3_5_lightning_30b_a3b_nvfp4.tt import hf_weights as hw

    try:
        hw.snapshot_dir()
        return True
    except FileNotFoundError:
        return False


def make_page_table(batch, blocks_per_user, max_num_blocks, seed=0):
    g = torch.Generator().manual_seed(seed)
    perm = torch.randperm(max_num_blocks, generator=g)[: batch * blocks_per_user]
    return perm.reshape(batch, blocks_per_user).to(torch.int32)


def to_tt(mesh, x, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT):
    return ttnn.from_torch(x, dtype=dtype, layout=layout, device=mesh)


def from_tt(x):
    return ttnn.to_torch(x).float()


def rand_hidden(*shape, scale=0.5, gen=None):
    return (torch.randn(*shape, generator=gen) * scale).to(torch.bfloat16).float()
