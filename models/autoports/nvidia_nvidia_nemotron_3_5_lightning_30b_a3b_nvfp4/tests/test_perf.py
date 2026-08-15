# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""Performance measurement for the functional decoder (per layer kind).

Run under Tracy for the ops CSV (one kind per run to keep profiles clean):

    NEMOTRON_PERF=1 python -m tracy -r -p -v -m pytest \
        models/autoports/<model>/tests/test_perf.py -k mamba -s

Signposted windows:
- PERF_PREFILL .. PERF_PREFILL_END: one warmed prefill (S=2048, batch 1).
- PERF_DECODE .. PERF_DECODE_END: 32 warmed traced decode replays (batch 1).

Wall-clock timings are also printed as a sanity cross-check.
"""

import os
import time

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

pytestmark = pytest.mark.skipif(not os.getenv("NEMOTRON_PERF"), reason="set NEMOTRON_PERF=1 for perf runs")

BLOCK = 64
PREFILL_S = 2048
DECODE_ITERS = 32


@pytest.fixture(scope="module")
def mesh():
    device = ttnn.open_mesh_device(ttnn.MeshShape(1, 1), trace_region_size=0)
    yield device
    ttnn.close_mesh_device(device)


@pytest.mark.parametrize("kind", ["mamba", "attention", "moe"])
def test_perf(mesh, kind):
    from tracy import signpost

    torch.manual_seed(20)
    cfg = load_config()
    sd = load_state_dict(kind, real_weights=False)
    blocks = -(-(PREFILL_S + DECODE_ITERS + BLOCK) // BLOCK)
    paged = PagedCacheConfig(block_size=BLOCK, max_num_blocks=blocks + 8)
    dec = FunctionalDecoder.from_state_dict(
        sd,
        hf_config=cfg,
        layer_idx=KIND_LAYER[kind],
        mesh_device=mesh,
        max_batch_size=1,
        max_seq_len=PREFILL_S,
        paged_config=paged,
    )
    pt = to_tt(mesh, make_page_table(1, blocks, paged.max_num_blocks, seed=20), ttnn.int32, ttnn.ROW_MAJOR_LAYOUT)

    # ---- prefill: compile run, then one measured warmed run ----
    x = rand_hidden(1, PREFILL_S, cfg.hidden_size)
    xt = to_tt(mesh, x.reshape(1, 1, PREFILL_S, -1))
    dec.prefill_forward(xt, page_table=pt)  # compile/warm
    ttnn.synchronize_device(mesh)

    xt2 = to_tt(mesh, x.reshape(1, 1, PREFILL_S, -1))
    signpost("PERF_PREFILL")
    t0 = time.perf_counter()
    out = dec.prefill_forward(xt2, page_table=pt)
    ttnn.synchronize_device(mesh)
    t_prefill = time.perf_counter() - t0
    signpost("PERF_PREFILL_END")
    print(
        f"\n[{kind}] warmed prefill S={PREFILL_S}: {t_prefill * 1e3:.1f} ms wall "
        f"({PREFILL_S / t_prefill:.0f} tok/s/layer)"
    )
    out.deallocate(True)

    # ---- decode: warmup, capture trace, warm replay, measured replays ----
    xd = rand_hidden(1, 1, cfg.hidden_size)
    cur = torch.tensor([PREFILL_S], dtype=torch.int32)
    xdt = to_tt(mesh, xd.reshape(1, 1, 1, -1))
    cpt = to_tt(mesh, cur, ttnn.int32, ttnn.ROW_MAJOR_LAYOUT)
    dec.decode_forward(xdt, cur_pos_tensor=cpt, page_table=pt)  # compile
    ttnn.synchronize_device(mesh)
    tid = ttnn.begin_trace_capture(mesh, cq_id=0)
    out_t = dec.decode_forward(xdt, cur_pos_tensor=cpt, page_table=pt)
    ttnn.end_trace_capture(mesh, tid, cq_id=0)
    ttnn.execute_trace(mesh, tid, cq_id=0, blocking=True)  # warm replay

    signpost("PERF_DECODE")
    t0 = time.perf_counter()
    for _ in range(DECODE_ITERS):
        ttnn.execute_trace(mesh, tid, cq_id=0, blocking=False)
    ttnn.synchronize_device(mesh)
    t_decode = time.perf_counter() - t0
    signpost("PERF_DECODE_END")
    per_step = t_decode / DECODE_ITERS
    print(
        f"[{kind}] traced decode: {per_step * 1e6:.0f} us/step wall over {DECODE_ITERS} replays "
        f"({1 / per_step:.0f} steps/s/layer)"
    )
    ttnn.release_trace(mesh, tid)
    _ = out_t
