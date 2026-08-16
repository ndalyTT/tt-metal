# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""Full-model context-contract evidence on the advertised 1,048,576 context.

- The default generator construction allocates the full 1M-token paged KV
  pool (16384 blocks x 64) next to all 52 layers' weights — capacity proof
  plus the per-device DRAM numbers for doc/context_contract.json.
- Chunked prefill through the public generate() path at a long non-aligned
  prompt length (33,001 = 32768-chunk + 233-token tail; not divisible by
  tile/block/page/chunk sizes) — multi-chunk state carry + tail handling.
- Traced decode at positions at the top of the advertised context
  (cur_pos 1,048,570..) over the 1M page table — mechanical capacity/
  position evidence (numerical 1M-decode accuracy is stage-03/04 evidence:
  per-layer PCC 0.99985 at position 1048575 over a fully populated cache).

Run: pytest -svv .../tests/test_full_model_long.py
"""

import json
import os
from pathlib import Path

import pytest
import torch

import ttnn

os.environ.setdefault("NEMOTRON_WEIGHT_CACHE", "/home/ttuser/nemo35lightning/weight_cache")

from models.autoports.nvidia_nvidia_nemotron_3_5_lightning_30b_a3b_nvfp4.tt.generator import NemotronGenerator
from models.autoports.nvidia_nvidia_nemotron_3_5_lightning_30b_a3b_nvfp4.tt.model import open_full_model_mesh

DOC = Path(os.environ.get("LONG_DOC_DIR", Path(__file__).resolve().parents[1] / "doc" / "full_model"))


@pytest.fixture(scope="module")
def mesh():
    m = open_full_model_mesh()
    yield m
    ttnn.close_mesh_device(m)
    ttnn.set_fabric_config(ttnn.FabricConfig.DISABLED)


@pytest.fixture(scope="module")
def gen(mesh):
    g = NemotronGenerator(mesh, max_batch_size=1, max_seq_len=1048576)
    yield g
    g.teardown()


def test_capacity_at_advertised_context(gen):
    assert gen.max_tokens_per_user == 1048576
    assert gen.model.paged.max_num_blocks == 16384
    # Record per-device DRAM occupancy for the context contract.
    try:
        view = gen.model.device_dram_usage()
        nb = view.num_banks
        stats = {
            "num_banks": nb,
            "total_bytes_per_bank": view.total_bytes_per_bank,
            "total_bytes_allocated_per_bank": view.total_bytes_allocated_per_bank,
            "total_bytes_free_per_bank": view.total_bytes_free_per_bank,
            "largest_contiguous_bytes_free_per_bank": view.largest_contiguous_bytes_free_per_bank,
            "total_dram_bytes": nb * view.total_bytes_per_bank,
            "total_allocated_bytes": nb * view.total_bytes_allocated_per_bank,
            "total_free_bytes": nb * view.total_bytes_free_per_bank,
        }
    except Exception as e:  # noqa: BLE001
        stats = {"error": str(e)}
    DOC.mkdir(parents=True, exist_ok=True)
    (DOC / "dram_usage_1m.json").write_text(json.dumps(stats, indent=1))
    print("DRAM stats:", stats)


def test_chunked_prefill_long_nonaligned(gen):
    torch.manual_seed(0)
    plen = 33001  # 2x16384 + 233: crosses internal prefill chunks, non-aligned tail
    prompt = torch.randint(10, 100000, (plen,)).tolist()
    gen.reset()
    out = gen.generate(prompt, 4, next_input=None, enable_trace=True, stop_on_eos=False)
    assert len(out) == 4 and all(0 <= t < gen.model.vocab for t in out)
    # deterministic across repeat
    gen.reset()
    out2 = gen.generate(prompt, 4, next_input=None, enable_trace=True, stop_on_eos=False)
    assert out == out2


def test_decode_at_advertised_context_positions(gen):
    gen.reset()
    for i, pos in enumerate(range(1048570, 1048575)):
        logits = gen.decode_forward(torch.tensor([[100 + i]]), torch.tensor([pos]))
        assert torch.isfinite(logits).all(), f"non-finite logits at position {pos}"
