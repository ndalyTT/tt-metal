# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""E2 bisection probe for the c04 trace-capture blocker (test-only).

Runs the reduced-model traced smoke under the c04 (moe_act=bfp4) config with
ttnn.sparse_matmul monkeypatched so exactly one of the two sparse matmuls
keeps its BFP4 output:

  MODE=down_bfp8  -> the is_input_a_sparse (down) matmul forced to bfp8,
                     up stays bfp4
  MODE=up_bfp8    -> the up matmul forced to bfp8, down stays bfp4

Whichever mode still crashes identifies the op whose bfp4 output compiles a
program inside trace capture.

Run: MODE=down_bfp8 NEMOTRON_PRECISION_CONFIG=<c04.json> python probe_c04_bisect.py
"""

import os

import torch

import ttnn

os.environ.setdefault("NEMOTRON_WEIGHT_CACHE", "/home/ttuser/nemo35lightning/weight_cache")

MODE = os.environ["MODE"]
assert MODE in ("down_bfp8", "up_bfp8")

_orig_sparse_matmul = ttnn.sparse_matmul


def _patched(*args, **kwargs):
    is_down = bool(kwargs.get("is_input_a_sparse"))
    if kwargs.get("dtype") == ttnn.bfloat4_b:
        if (MODE == "down_bfp8") == is_down:
            kwargs["dtype"] = ttnn.bfloat8_b
    return _orig_sparse_matmul(*args, **kwargs)


ttnn.sparse_matmul = _patched

from models.autoports.nvidia_nvidia_nemotron_3_5_lightning_30b_a3b_nvfp4.tt.generator import NemotronGenerator
from models.autoports.nvidia_nvidia_nemotron_3_5_lightning_30b_a3b_nvfp4.tt.model import open_full_model_mesh


def main():
    mesh = open_full_model_mesh()
    try:
        gen = NemotronGenerator(mesh, max_batch_size=1, max_seq_len=8192, layer_indices=[0, 1, 5], warmup=False)
        torch.manual_seed(0)
        prompt = torch.randint(10, 100000, (71,)).tolist()
        out = gen.generate(prompt, 9, next_input=None, enable_trace=True, stop_on_eos=False)
        print(f"MODE={MODE} decode_tokens={out}")
        print("BISECT_OK")
    finally:
        ttnn.close_mesh_device(mesh)
        ttnn.set_fabric_config(ttnn.FabricConfig.DISABLED)


if __name__ == "__main__":
    main()
