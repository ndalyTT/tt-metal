# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""Runtime fallback audit: a single prefill or decode pass must not call
torch, ttnn.from_torch, ttnn.to_torch, ttnn.as_tensor, or host<->device copies.

All host conversion is confined to from_state_dict (setup) and the test
harness (input construction / final comparison). This test patches the host
boundary functions to raise, then runs full prefill and decode passes for
every layer kind.
"""

import pytest
import torch

import ttnn
from models.autoports.nvidia_nvidia_nemotron_3_5_lightning_30b_a3b_nvfp4.tests.utils import (
    KIND_LAYER,
    load_config,
    load_state_dict,
    make_page_table,
    rand_hidden,
    to_tt,
)
from models.autoports.nvidia_nvidia_nemotron_3_5_lightning_30b_a3b_nvfp4.tt.functional_decoder import (
    FunctionalDecoder,
    PagedCacheConfig,
)

BLOCK = 64
BOUNDARY_FUNCS = ["from_torch", "to_torch", "as_tensor", "copy_host_to_device_tensor", "to_device", "from_device"]


@pytest.fixture(scope="module")
def mesh():
    device = ttnn.open_mesh_device(ttnn.MeshShape(1, 1), trace_region_size=0)
    yield device
    ttnn.close_mesh_device(device)


class _Forbidden:
    def __init__(self, name):
        self.name = name

    def __call__(self, *a, **k):
        raise AssertionError(f"host boundary {self.name} called inside a runtime pass")


@pytest.mark.parametrize("kind", ["mamba", "attention", "moe"])
def test_no_host_fallback(mesh, kind, monkeypatch):
    cfg = load_config()
    sd = load_state_dict(kind, real_weights=False)
    S = 160
    blocks = -(-(S + 8 + BLOCK) // BLOCK)
    paged = PagedCacheConfig(block_size=BLOCK, max_num_blocks=blocks + 8)
    dec = FunctionalDecoder.from_state_dict(
        sd,
        hf_config=cfg,
        layer_idx=KIND_LAYER[kind],
        mesh_device=mesh,
        max_batch_size=1,
        max_seq_len=S,
        paged_config=paged,
    )
    pt = to_tt(mesh, make_page_table(1, blocks, paged.max_num_blocks), ttnn.int32, ttnn.ROW_MAJOR_LAYOUT)
    xt = to_tt(mesh, rand_hidden(1, S, cfg.hidden_size).reshape(1, 1, S, -1))
    xd = to_tt(mesh, rand_hidden(1, 1, cfg.hidden_size).reshape(1, 1, 1, -1))
    cpt = to_tt(mesh, torch.tensor([S], dtype=torch.int32), ttnn.int32, ttnn.ROW_MAJOR_LAYOUT)

    # Forbid host boundaries and torch compute during the runtime passes.
    for fn in BOUNDARY_FUNCS:
        if hasattr(ttnn, fn):
            monkeypatch.setattr(ttnn, fn, _Forbidden(f"ttnn.{fn}"))
    for fn in ("matmul", "einsum", "softmax", "cumsum", "exp"):
        monkeypatch.setattr(torch, fn, _Forbidden(f"torch.{fn}"))
    monkeypatch.setattr(torch.Tensor, "numpy", _Forbidden("torch.Tensor.numpy"))

    out_p = dec.prefill_forward(xt, page_table=pt)
    out_d = dec.decode_forward(xd, cur_pos_tensor=cpt, page_table=pt)
    assert out_p.shape[2] == S and out_d.shape[2] == 1

    monkeypatch.undo()
    assert torch.isfinite(ttnn.to_torch(out_p).float()).all()
    assert torch.isfinite(ttnn.to_torch(out_d).float()).all()
