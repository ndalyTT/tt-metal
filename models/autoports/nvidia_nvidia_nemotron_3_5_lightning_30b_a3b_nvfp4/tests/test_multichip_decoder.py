# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""Multichip-decoder tests on the QuietBox2 1x4 Blackhole ring.

The functional correctness matrix (same references, PCC bars, and randomly
permuted page tables as the single-chip suites) run against
``tt/multichip_decoder.py``, plus multichip-specific coverage:

- direct PCC of the multichip output against the single-chip TTNN optimized
  baseline (same synthetic weights, inputs, page tables, positions) — the
  baseline runs in a separate process on a 1x1 mesh (interleaving 1x1-submesh
  ops with mesh CCLs deadlocks reduce_scatter_minimal_async on this system;
  see repro_submesh_ccl_hang.py) and its outputs are replayed from disk;
- replication check of every layer output across all 4 devices (the stacked
  decoder input/output contract);
- a stacked mamba -> moe -> attention chain fed device-side, no host hops.
"""

import os
import subprocess
import sys

import pytest
import torch

import ttnn
from models.autoports.nvidia_nvidia_nemotron_3_5_lightning_30b_a3b_nvfp4.tests.utils import (
    KIND_LAYER,
    PCC_BAR,
    load_config,
    load_state_dict,
    make_page_table,
    rand_hidden,
    real_weights_available,
)
from models.autoports.nvidia_nvidia_nemotron_3_5_lightning_30b_a3b_nvfp4.tests.utils_mc import (
    from_mesh,
    host_replicated,
    to_mesh,
)
from models.autoports.nvidia_nvidia_nemotron_3_5_lightning_30b_a3b_nvfp4.tt.functional_decoder import PagedCacheConfig
from models.autoports.nvidia_nvidia_nemotron_3_5_lightning_30b_a3b_nvfp4.tt.multichip_decoder import (
    MultichipDecoder,
    get_ccl_manager,
    open_multichip_mesh,
)
from models.autoports.nvidia_nvidia_nemotron_3_5_lightning_30b_a3b_nvfp4.tt.reference import (
    build_reference_block,
    reference_decode_step,
    reference_prefill,
)
from models.common.utility_functions import comp_pcc

KINDS = ["mamba", "attention", "moe"]
BLOCK = 64

# Synthetic-weight diagnostic bar for mamba (BFP4 projections; see
# test_optimized_decoder.py for the OPT-012 rationale). Real weights use 0.995.
SYNTH_BAR = {"mamba": 0.98}
# Multichip vs single-chip TTNN: same weights/quantization on both sides, so
# only partial-sum rounding and CCL bf16 rounding differ.
VS_SINGLE_BAR = 0.995


def synth_bar(kind):
    return SYNTH_BAR.get(kind, PCC_BAR)


BASELINE_DIR = os.environ.get("NEMOTRON_MC_BASELINE_DIR", "/tmp/nemotron_mc_baseline")
_GEN_SCRIPT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "gen_singlechip_baseline.py")
_REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", ".."))


@pytest.fixture(scope="module")
def baseline_outputs():
    """Single-chip TTNN baseline outputs, generated in a separate process on a
    1x1 mesh BEFORE the 1x4 mesh opens (devices must be free, and 1x1 ops
    cannot be interleaved with mesh CCLs — see module docstring)."""
    os.makedirs(BASELINE_DIR, exist_ok=True)
    for kind in KINDS:
        f = os.path.join(BASELINE_DIR, f"baseline_{kind}.pt")
        if not os.path.exists(f):
            subprocess.run(
                [sys.executable, _GEN_SCRIPT, "--kind", kind, "--out", f],
                check=True,
                cwd=_REPO_ROOT,
                timeout=1200,
            )
    return BASELINE_DIR


@pytest.fixture(scope="module")
def mesh(baseline_outputs):
    device = open_multichip_mesh()
    get_ccl_manager(device)  # create semaphores once up front
    yield device
    ttnn.close_mesh_device(device)


@pytest.fixture(scope="module")
def cfg():
    return load_config()


def build(mesh, cfg, kind, sd, *, max_batch=1, max_seq=4096, max_blocks=None, total_ctx=4096):
    blocks_per_user = -(-total_ctx // BLOCK)
    paged = PagedCacheConfig(block_size=BLOCK, max_num_blocks=max_blocks or (max_batch * blocks_per_user + 8))
    dec = MultichipDecoder.from_state_dict(
        sd,
        hf_config=cfg,
        layer_idx=KIND_LAYER[kind],
        mesh_device=mesh,
        max_batch_size=max_batch,
        max_seq_len=max_seq,
        paged_config=paged,
    )
    return dec, paged, blocks_per_user


def run_prefill_decode(mesh, cfg, kind, sd, S, steps=4, batch=1, seed=0, bar=None):
    bar = bar or PCC_BAR
    torch.manual_seed(seed)
    ref = build_reference_block(cfg, KIND_LAYER[kind], sd)
    dec, paged, bpu = build(mesh, cfg, kind, sd, max_batch=batch, max_seq=max(S, 32), total_ctx=S + steps + BLOCK)
    pt = to_mesh(mesh, make_page_table(batch, bpu, paged.max_num_blocks), ttnn.int32, ttnn.ROW_MAJOR_LAYOUT)

    x = rand_hidden(batch, S, cfg.hidden_size)
    ref_out, cache = reference_prefill(ref, x)
    out = dec.prefill_forward(to_mesh(mesh, x.reshape(1, batch, S, -1)), page_table=pt, user_ids=list(range(batch)))
    tt_out = from_mesh(out, mesh).reshape(batch, S, -1)
    passing, pcc = comp_pcc(ref_out, tt_out, bar)
    results = {"prefill_pcc": pcc, "decode_pcc": []}
    assert passing, f"{kind} prefill S={S} B={batch} pcc={pcc}"

    cur_pos = torch.full((batch,), S, dtype=torch.int32)
    for _ in range(steps):
        xd = rand_hidden(batch, 1, cfg.hidden_size)
        ref_d = reference_decode_step(ref, xd, cache)
        od = dec.decode_forward(
            to_mesh(mesh, xd.reshape(1, 1, batch, -1)),
            cur_pos_tensor=to_mesh(mesh, cur_pos, ttnn.int32, ttnn.ROW_MAJOR_LAYOUT),
            page_table=pt,
        )
        passing, pcc = comp_pcc(ref_d, from_mesh(od, mesh).reshape(batch, 1, -1), bar)
        results["decode_pcc"].append(pcc)
        assert passing, f"{kind} decode pos={cur_pos.tolist()} pcc={pcc}"
        cur_pos += 1
    return results


# ---------------------------------------------------------------------------
# Multichip vs single-chip TTNN baseline (the primary stage gate)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("kind", KINDS)
def test_vs_single_chip_baseline(mesh, baseline_outputs, cfg, kind):
    """Same weights, inputs, page table, positions: multichip output vs the
    stage-02 OptimizedDecoder (run in a separate 1x1 process; outputs replayed
    from disk). Non-aligned S=333 + 3 decode steps."""
    data = torch.load(os.path.join(baseline_outputs, f"baseline_{kind}.pt"), weights_only=False)
    sd = load_state_dict(kind, real_weights=False)
    S, steps, pt_torch = data["S"], data["steps"], data["pt"]
    # Rebuild the exact paged config the generator used.
    total_ctx = S + steps + BLOCK
    bpu = -(-total_ctx // BLOCK)
    paged = PagedCacheConfig(block_size=BLOCK, max_num_blocks=bpu + 8)

    mc = MultichipDecoder.from_state_dict(
        sd,
        hf_config=cfg,
        layer_idx=KIND_LAYER[kind],
        mesh_device=mesh,
        max_batch_size=1,
        max_seq_len=512,
        paged_config=paged,
    )
    pt_m = to_mesh(mesh, pt_torch, ttnn.int32, ttnn.ROW_MAJOR_LAYOUT)

    x = data["x"]
    out_m = mc.prefill_forward(to_mesh(mesh, x.reshape(1, 1, S, -1)), page_table=pt_m)
    tm = from_mesh(out_m, mesh).reshape(1, S, -1)
    passing, pcc = comp_pcc(data["prefill_out"], tm, VS_SINGLE_BAR)
    print(f"[{kind} vs-single prefill S={S}] pcc={pcc}")
    assert passing, f"{kind} multichip-vs-single prefill pcc={pcc}"

    cur = torch.tensor([S], dtype=torch.int32)
    for step in range(steps):
        om = mc.decode_forward(
            to_mesh(mesh, data["xds"][step].reshape(1, 1, 1, -1)),
            cur_pos_tensor=to_mesh(mesh, cur, ttnn.int32, ttnn.ROW_MAJOR_LAYOUT),
            page_table=pt_m,
        )
        tm = from_mesh(om, mesh).reshape(1, 1, -1)
        passing, pcc = comp_pcc(data["decode_outs"][step], tm, VS_SINGLE_BAR)
        print(f"[{kind} vs-single decode step={step}] pcc={pcc}")
        assert passing, f"{kind} multichip-vs-single decode step {step} pcc={pcc}"
        cur += 1


# ---------------------------------------------------------------------------
# Functional matrix vs the fp32 CPU reference (ported from the optimized suite)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("seq", [32, 128, 129, 333, 1000])
def test_prefill_and_decode(mesh, cfg, kind, seq):
    """Aligned + non-aligned logical lengths around tile/chunk/page boundaries."""
    sd = load_state_dict(kind, real_weights=False)
    r = run_prefill_decode(mesh, cfg, kind, sd, seq, steps=2, bar=synth_bar(kind))
    print(f"[{kind} S={seq}] prefill_pcc={r['prefill_pcc']} decode_pcc={r['decode_pcc']}")


@pytest.mark.parametrize("kind", KINDS)
def test_batched_prefill_single_call(mesh, cfg, kind):
    sd = load_state_dict(kind, real_weights=False)
    r = run_prefill_decode(mesh, cfg, kind, sd, 160, steps=2, batch=2, seed=8, bar=synth_bar(kind))
    print(f"[{kind} B=2 single-call] prefill_pcc={r['prefill_pcc']} decode_pcc={r['decode_pcc']}")


@pytest.mark.parametrize("kind", KINDS)
def test_staggered_batch_decode(mesh, cfg, kind):
    """4 users with different prefill lengths, batched decode at per-user positions."""
    torch.manual_seed(1)
    sd = load_state_dict(kind, real_weights=False)
    lengths = [96, 128, 161, 200]
    B = len(lengths)
    ref = build_reference_block(cfg, KIND_LAYER[kind], sd)
    dec, paged, bpu = build(mesh, cfg, kind, sd, max_batch=B, total_ctx=max(lengths) + 8 + BLOCK)
    pt_torch = make_page_table(B, bpu, paged.max_num_blocks, seed=7)
    pt = to_mesh(mesh, pt_torch, ttnn.int32, ttnn.ROW_MAJOR_LAYOUT)

    caches = []
    for b, S in enumerate(lengths):
        x = rand_hidden(1, S, cfg.hidden_size)
        ref_out, cache = reference_prefill(ref, x)
        caches.append(cache)
        pt_b = to_mesh(mesh, pt_torch[b : b + 1], ttnn.int32, ttnn.ROW_MAJOR_LAYOUT)
        out = dec.prefill_forward(to_mesh(mesh, x.reshape(1, 1, S, -1)), user_id=b, page_table=pt_b)
        passing, pcc = comp_pcc(ref_out, from_mesh(out, mesh).reshape(1, S, -1), synth_bar(kind))
        assert passing, f"user {b} prefill pcc={pcc}"

    cur_pos = torch.tensor(lengths, dtype=torch.int32)
    for step in range(3):
        xd = rand_hidden(B, 1, cfg.hidden_size)
        ref_rows = torch.cat([reference_decode_step(ref, xd[b : b + 1], caches[b]) for b in range(B)])
        od = dec.decode_forward(
            to_mesh(mesh, xd.reshape(1, 1, B, -1)),
            cur_pos_tensor=to_mesh(mesh, cur_pos, ttnn.int32, ttnn.ROW_MAJOR_LAYOUT),
            page_table=pt,
        )
        passing, pcc = comp_pcc(ref_rows, from_mesh(od, mesh).reshape(B, 1, -1), synth_bar(kind))
        print(f"[{kind} staggered step={step}] pcc={pcc}")
        assert passing, f"staggered decode step {step} pcc={pcc}"
        cur_pos += 1


@pytest.mark.parametrize("kind", KINDS)
def test_batch32_decode(mesh, cfg, kind):
    """Maximum-batch (32) decode after 32 per-user prefills."""
    torch.manual_seed(2)
    sd = load_state_dict(kind, real_weights=False)
    B, S = 32, 64
    ref = build_reference_block(cfg, KIND_LAYER[kind], sd)
    dec, paged, bpu = build(mesh, cfg, kind, sd, max_batch=B, total_ctx=S + 8 + BLOCK)
    pt_torch = make_page_table(B, bpu, paged.max_num_blocks, seed=3)
    pt = to_mesh(mesh, pt_torch, ttnn.int32, ttnn.ROW_MAJOR_LAYOUT)

    caches = []
    xs = rand_hidden(B, S, cfg.hidden_size)
    for b in range(B):
        _, cache = reference_prefill(ref, xs[b : b + 1])
        caches.append(cache)
        pt_b = to_mesh(mesh, pt_torch[b : b + 1], ttnn.int32, ttnn.ROW_MAJOR_LAYOUT)
        dec.prefill_forward(to_mesh(mesh, xs[b : b + 1].reshape(1, 1, S, -1)), user_id=b, page_table=pt_b)

    cur_pos = torch.full((B,), S, dtype=torch.int32)
    for step in range(2):
        xd = rand_hidden(B, 1, cfg.hidden_size)
        ref_rows = torch.cat([reference_decode_step(ref, xd[b : b + 1], caches[b]) for b in range(B)])
        od = dec.decode_forward(
            to_mesh(mesh, xd.reshape(1, 1, B, -1)),
            cur_pos_tensor=to_mesh(mesh, cur_pos, ttnn.int32, ttnn.ROW_MAJOR_LAYOUT),
            page_table=pt,
        )
        passing, pcc = comp_pcc(ref_rows, from_mesh(od, mesh).reshape(B, 1, -1), synth_bar(kind))
        print(f"[{kind} batch32 step={step}] pcc={pcc}")
        assert passing, f"batch32 decode step {step} pcc={pcc}"
        cur_pos += 1


@pytest.mark.parametrize("kind", KINDS)
def test_traced_decode(mesh, cfg, kind):
    """Decode via captured trace replay on the mesh (CCLs inside the trace);
    PCC per step + replay-stability check."""
    torch.manual_seed(3)
    sd = load_state_dict(kind, real_weights=False)
    S, steps = 128, 8
    ref = build_reference_block(cfg, KIND_LAYER[kind], sd)
    dec, paged, bpu = build(mesh, cfg, kind, sd, total_ctx=S + steps + BLOCK)
    pt = to_mesh(mesh, make_page_table(1, bpu, paged.max_num_blocks), ttnn.int32, ttnn.ROW_MAJOR_LAYOUT)

    x = rand_hidden(1, S, cfg.hidden_size)
    _, cache = reference_prefill(ref, x)
    dec.prefill_forward(to_mesh(mesh, x.reshape(1, 1, S, -1)), page_table=pt)

    step_inputs = [rand_hidden(1, 1, cfg.hidden_size) for _ in range(steps)]
    cur_pos = torch.tensor([S], dtype=torch.int32)
    xdt = to_mesh(mesh, step_inputs[0].reshape(1, 1, 1, -1))
    cpt = to_mesh(mesh, cur_pos, ttnn.int32, ttnn.ROW_MAJOR_LAYOUT)

    out0 = dec.decode_forward(xdt, cur_pos_tensor=cpt, page_table=pt)
    ttnn.synchronize_device(mesh)
    ref_d = reference_decode_step(ref, step_inputs[0], cache)
    passing, pcc = comp_pcc(ref_d, from_mesh(out0, mesh).reshape(1, 1, -1), synth_bar(kind))
    assert passing, f"warmup decode pcc={pcc}"

    tid = ttnn.begin_trace_capture(mesh, cq_id=0)
    out_t = dec.decode_forward(xdt, cur_pos_tensor=cpt, page_table=pt)
    ttnn.end_trace_capture(mesh, tid, cq_id=0)

    for step in range(1, steps):
        cur_pos += 1
        ttnn.copy_host_to_device_tensor(host_replicated(mesh, step_inputs[step].reshape(1, 1, 1, -1)), xdt)
        ttnn.copy_host_to_device_tensor(host_replicated(mesh, cur_pos, ttnn.int32, ttnn.ROW_MAJOR_LAYOUT), cpt)
        ttnn.execute_trace(mesh, tid, cq_id=0, blocking=True)
        ref_d = reference_decode_step(ref, step_inputs[step], cache)
        passing, pcc = comp_pcc(ref_d, from_mesh(out_t, mesh).reshape(1, 1, -1), synth_bar(kind))
        print(f"[{kind} traced step={step}] pcc={pcc}")
        assert passing, f"traced decode step {step} pcc={pcc}"

    if kind == "attention":
        first = from_mesh(out_t, mesh)
        ttnn.execute_trace(mesh, tid, cq_id=0, blocking=True)
        second = from_mesh(out_t, mesh)
        assert torch.equal(first, second), "trace replay at same position was not deterministic"
    ttnn.release_trace(mesh, tid)


@pytest.mark.parametrize("kind", KINDS)
def test_traced_stress(mesh, cfg, kind):
    """Stress: 96 traced decode replays (CCLs included) with advancing
    positions; the final step must still match the CPU reference."""
    torch.manual_seed(9)
    sd = load_state_dict(kind, real_weights=False)
    S, steps = 64, 96
    ref = build_reference_block(cfg, KIND_LAYER[kind], sd)
    dec, paged, bpu = build(mesh, cfg, kind, sd, total_ctx=S + steps + BLOCK)
    pt = to_mesh(mesh, make_page_table(1, bpu, paged.max_num_blocks), ttnn.int32, ttnn.ROW_MAJOR_LAYOUT)

    x = rand_hidden(1, S, cfg.hidden_size)
    _, cache = reference_prefill(ref, x)
    dec.prefill_forward(to_mesh(mesh, x.reshape(1, 1, S, -1)), page_table=pt)

    step_inputs = [rand_hidden(1, 1, cfg.hidden_size) for _ in range(steps)]
    cur_pos = torch.tensor([S], dtype=torch.int32)
    xdt = to_mesh(mesh, step_inputs[0].reshape(1, 1, 1, -1))
    cpt = to_mesh(mesh, cur_pos, ttnn.int32, ttnn.ROW_MAJOR_LAYOUT)
    dec.decode_forward(xdt, cur_pos_tensor=cpt, page_table=pt)  # compile == step 0
    ttnn.synchronize_device(mesh)
    ref_d = reference_decode_step(ref, step_inputs[0], cache)

    tid = ttnn.begin_trace_capture(mesh, cq_id=0)
    out_t = dec.decode_forward(xdt, cur_pos_tensor=cpt, page_table=pt)
    ttnn.end_trace_capture(mesh, tid, cq_id=0)

    for step in range(1, steps):
        cur_pos += 1
        ttnn.copy_host_to_device_tensor(host_replicated(mesh, step_inputs[step].reshape(1, 1, 1, -1)), xdt)
        ttnn.copy_host_to_device_tensor(host_replicated(mesh, cur_pos, ttnn.int32, ttnn.ROW_MAJOR_LAYOUT), cpt)
        ttnn.execute_trace(mesh, tid, cq_id=0, blocking=True)
        ref_d = reference_decode_step(ref, step_inputs[step], cache)
    out = from_mesh(out_t, mesh).reshape(1, 1, -1)
    assert torch.isfinite(out).all(), "non-finite output after stress replays"
    passing, pcc = comp_pcc(ref_d, out, synth_bar(kind))
    print(f"[{kind} stress final step {steps - 1}] pcc={pcc}")
    assert passing, f"stress final-step pcc={pcc}"
    ttnn.release_trace(mesh, tid)


@pytest.mark.parametrize("kind", KINDS)
def test_determinism(mesh, cfg, kind):
    """Two identical prefill+decode runs must produce bitwise-identical outputs
    (collectives included)."""
    sd = load_state_dict(kind, real_weights=False)

    def one_run():
        torch.manual_seed(4)
        dec, paged, bpu = build(mesh, cfg, kind, sd, total_ctx=200 + BLOCK)
        pt = to_mesh(mesh, make_page_table(1, bpu, paged.max_num_blocks), ttnn.int32, ttnn.ROW_MAJOR_LAYOUT)
        x = rand_hidden(1, 160, cfg.hidden_size)
        out_p = from_mesh(dec.prefill_forward(to_mesh(mesh, x.reshape(1, 1, 160, -1)), page_table=pt), mesh)
        outs = [out_p]
        cur = torch.tensor([160], dtype=torch.int32)
        for _ in range(2):
            xd = rand_hidden(1, 1, cfg.hidden_size)
            od = dec.decode_forward(
                to_mesh(mesh, xd.reshape(1, 1, 1, -1)),
                cur_pos_tensor=to_mesh(mesh, cur, ttnn.int32, ttnn.ROW_MAJOR_LAYOUT),
                page_table=pt,
            )
            outs.append(from_mesh(od, mesh))
            cur += 1
        return outs

    a, b = one_run(), one_run()
    for i, (x, y) in enumerate(zip(a, b)):
        assert torch.equal(x, y), f"{kind} output {i} differs between identical runs"


@pytest.mark.parametrize("kind", KINDS)
def test_chunked_prefill(mesh, cfg, kind):
    """Multi-call prefill continuation (state carry / chunked SDPA)."""
    if kind == "moe":
        pytest.skip("moe has no cross-token state; chunking is internal and covered elsewhere")
    torch.manual_seed(5)
    sd = load_state_dict(kind, real_weights=False)
    S, chunk = 384, 128
    ref = build_reference_block(cfg, KIND_LAYER[kind], sd)
    dec, paged, bpu = build(mesh, cfg, kind, sd, total_ctx=S + 8 + BLOCK)
    pt = to_mesh(mesh, make_page_table(1, bpu, paged.max_num_blocks), ttnn.int32, ttnn.ROW_MAJOR_LAYOUT)

    x = rand_hidden(1, S, cfg.hidden_size)
    ref_out, cache = reference_prefill(ref, x)
    outs = []
    for s0 in range(0, S, chunk):
        s1 = min(s0 + chunk, S)
        oc = dec.prefill_forward(
            to_mesh(mesh, x[:, s0:s1].reshape(1, 1, s1 - s0, -1)), page_table=pt, chunk_start_idx=s0
        )
        outs.append(from_mesh(oc, mesh))
    tt_out = torch.cat(outs, dim=2).reshape(1, S, -1)
    passing, pcc = comp_pcc(ref_out, tt_out, synth_bar(kind))
    print(f"[{kind} chunked prefill] pcc={pcc}")
    assert passing, f"chunked prefill pcc={pcc}"

    xd = rand_hidden(1, 1, cfg.hidden_size)
    ref_d = reference_decode_step(ref, xd, cache)
    od = dec.decode_forward(
        to_mesh(mesh, xd.reshape(1, 1, 1, -1)),
        cur_pos_tensor=to_mesh(mesh, torch.tensor([S], dtype=torch.int32), ttnn.int32, ttnn.ROW_MAJOR_LAYOUT),
        page_table=pt,
    )
    passing, pcc = comp_pcc(ref_d, from_mesh(od, mesh).reshape(1, 1, -1), synth_bar(kind))
    assert passing, f"decode after chunked prefill pcc={pcc}"


def test_stacked_kinds_layout_contract(mesh, cfg):
    """mamba -> moe -> attention chained device-side: each layer's replicated
    output feeds the next layer with no host hop or reshard (decode carries
    the stage-04 width-sharded L1 residual contract between layers; prefill
    stays DRAM-interleaved); the chain matches the CPU reference composition
    of the three blocks."""
    torch.manual_seed(6)
    S, steps = 160, 2
    sds = {k: load_state_dict(k, real_weights=False) for k in KINDS}
    refs = {k: build_reference_block(cfg, KIND_LAYER[k], sds[k]) for k in KINDS}
    chain = ["mamba", "moe", "attention"]

    decs, pts, bpus = {}, {}, {}
    for k in chain:
        decs[k], paged, bpu = build(mesh, cfg, k, sds[k], total_ctx=S + steps + BLOCK)
        pts[k] = to_mesh(
            mesh, make_page_table(1, bpu, paged.max_num_blocks, seed=13), ttnn.int32, ttnn.ROW_MAJOR_LAYOUT
        )

    x = rand_hidden(1, S, cfg.hidden_size)
    # CPU reference chain
    ref_x, caches = x, {}
    for k in chain:
        ref_x_out, caches[k] = reference_prefill(refs[k], ref_x)
        ref_x = ref_x_out.reshape(1, S, -1)
    # Device chain (no host hops between layers)
    t = to_mesh(mesh, x.reshape(1, 1, S, -1))
    for k in chain:
        t = decs[k].prefill_forward(t, page_table=pts[k])
    got = from_mesh(t, mesh).reshape(1, S, -1)
    passing, pcc = comp_pcc(ref_x, got, synth_bar("mamba"))
    print(f"[stacked prefill chain] pcc={pcc}")
    assert passing, f"stacked prefill chain pcc={pcc}"

    cur = torch.tensor([S], dtype=torch.int32)
    for step in range(steps):
        xd = rand_hidden(1, 1, cfg.hidden_size)
        ref_t = xd
        for k in chain:
            ref_t = reference_decode_step(refs[k], ref_t, caches[k]).reshape(1, 1, -1)
        td = to_mesh(mesh, xd.reshape(1, 1, 1, -1))
        cpt = to_mesh(mesh, cur, ttnn.int32, ttnn.ROW_MAJOR_LAYOUT)
        for k in chain:
            td = decs[k].decode_forward(td, cur_pos_tensor=cpt, page_table=pts[k])
        got = from_mesh(td, mesh).reshape(1, 1, -1)
        passing, pcc = comp_pcc(ref_t, got, synth_bar("mamba"))
        print(f"[stacked decode step={step}] pcc={pcc}")
        assert passing, f"stacked decode step {step} pcc={pcc}"
        cur += 1


@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.skipif(not real_weights_available(), reason="local HF snapshot not available")
def test_real_weights(mesh, cfg, kind):
    """Real dequantized checkpoint weights, non-aligned length, prefill + decode."""
    sd = load_state_dict(kind, real_weights=True)
    r = run_prefill_decode(mesh, cfg, kind, sd, 333, steps=3, seed=6)
    print(f"[{kind} real weights] prefill_pcc={r['prefill_pcc']} decode_pcc={r['decode_pcc']}")
