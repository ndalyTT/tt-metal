# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""E1 probe for the c04 (moe_act_dtype=bfp4) trace-capture blocker.

Capture-free experiment: build the reduced 3-layer generator under a given
precision config, run an eager prefill + several EAGER decode steps, and
print the mesh program-cache entry count after each step. If the count keeps
growing between eager decode steps, some op in the bfp4 decode path
recompiles per call (program-hash instability) — the same compile would then
happen inside trace capture and hit `Writes are not supported during trace
capture`. If it is stable after step 1, the divergence is eager-vs-capture
specific.

Run: NEMOTRON_PRECISION_CONFIG=<cfg> python .../tests/probe_c04_cache_growth.py
"""

import os

import torch

import ttnn

os.environ.setdefault("NEMOTRON_WEIGHT_CACHE", "/home/ttuser/nemo35lightning/weight_cache")

from models.autoports.nvidia_nvidia_nemotron_3_5_lightning_30b_a3b_nvfp4.tt.generator import NemotronGenerator
from models.autoports.nvidia_nvidia_nemotron_3_5_lightning_30b_a3b_nvfp4.tt.model import open_full_model_mesh

LAYERS = [0, 1, 5]


def entries(mesh):
    try:
        return mesh.num_program_cache_entries()
    except AttributeError:
        return sum(d.num_program_cache_entries() for d in mesh.get_devices())


def main():
    mesh = open_full_model_mesh()
    try:
        gen = NemotronGenerator(mesh, max_batch_size=1, max_seq_len=8192, layer_indices=LAYERS, warmup=False)
        torch.manual_seed(0)
        prompt = torch.randint(10, 100000, (1, 71))
        print(f"PC_AFTER_BUILD {entries(mesh)}", flush=True)
        gen.model.prefill_tokens(prompt, page_table_dev=gen.pt_dev)
        print(f"PC_AFTER_PREFILL {entries(mesh)}", flush=True)
        gen._write_positions(torch.tensor([71], dtype=torch.int32))
        gen._write_tokens(torch.tensor([123]))
        for i in range(4):
            logits = gen.model.ttnn_decode_forward(gen.tok_dev, gen.pos_dev, gen.pt_dev)
            ttnn.deallocate(logits)
            print(f"PC_AFTER_DECODE_{i} {entries(mesh)}", flush=True)
        print("E1_OK", flush=True)
    finally:
        ttnn.close_mesh_device(mesh)
        ttnn.set_fabric_config(ttnn.FabricConfig.DISABLED)


if __name__ == "__main__":
    main()
