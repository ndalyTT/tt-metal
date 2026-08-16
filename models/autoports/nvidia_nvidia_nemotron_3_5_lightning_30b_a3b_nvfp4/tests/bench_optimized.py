# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""Candidate bench harness for the optimized decoder.

Runs one layer kind with an OptPolicy candidate: correctness PCC vs the fp32
CPU reference (prefill S=333 non-aligned + 2 decode steps), then warmed prefill
S=2048 wall time and 32 traced decode replays.

Usage:
    python tests/bench_optimized.py --kind moe [--policy moe_up_in0bw=14 ...] \
        [--real-weights] [--skip-correctness] [--decode-only]
"""

import argparse
import time

import torch

import ttnn
from models.autoports.nvidia_nvidia_nemotron_3_5_lightning_30b_a3b_nvfp4.tests.utils import (
    KIND_LAYER,
    from_tt,
    load_config,
    load_state_dict,
    make_page_table,
    rand_hidden,
    to_tt,
)
from models.autoports.nvidia_nvidia_nemotron_3_5_lightning_30b_a3b_nvfp4.tt.functional_decoder import PagedCacheConfig
from models.autoports.nvidia_nvidia_nemotron_3_5_lightning_30b_a3b_nvfp4.tt.optimized_decoder import (
    OptimizedDecoder,
    OptPolicy,
)
from models.autoports.nvidia_nvidia_nemotron_3_5_lightning_30b_a3b_nvfp4.tt.reference import (
    build_reference_block,
    reference_decode_step,
    reference_prefill,
)
from models.common.utility_functions import comp_pcc

BLOCK = 64

DTYPES = {"bf16": ttnn.bfloat16, "bfp8": ttnn.bfloat8_b, "bfp4": ttnn.bfloat4_b}


def parse_policy(kvs):
    kw = {}
    for kv in kvs or []:
        k, v = kv.split("=")
        if v in DTYPES:
            kw[k] = DTYPES[v]
        elif v in ("True", "False"):
            kw[k] = v == "True"
        elif "," in v:
            kw[k] = tuple(int(x) for x in v.split(","))
        else:
            try:
                kw[k] = int(v)
            except ValueError:
                kw[k] = v
    return OptPolicy(**kw)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kind", required=True, choices=["mamba", "attention", "moe"])
    ap.add_argument("--policy", nargs="*", default=[])
    ap.add_argument("--real-weights", action="store_true")
    ap.add_argument("--skip-correctness", action="store_true")
    ap.add_argument("--decode-only", action="store_true")
    ap.add_argument("--prefill-s", type=int, default=2048)
    ap.add_argument("--decode-iters", type=int, default=32)
    ap.add_argument("--no-warm-prefill", action="store_true", help="skip prefill entirely (profiling decode windows)")
    args = ap.parse_args()

    policy = parse_policy(args.policy)
    print(f"[bench] kind={args.kind} policy={policy}")

    torch.manual_seed(20)
    cfg = load_config()
    sd = load_state_dict(args.kind, real_weights=args.real_weights)
    mesh = ttnn.open_mesh_device(ttnn.MeshShape(1, 1), trace_region_size=0)
    try:
        run(mesh, cfg, sd, args, policy)
    finally:
        ttnn.close_mesh_device(mesh)


def run(mesh, cfg, sd, args, policy):
    S_perf = args.prefill_s

    # ---- correctness: S=333 (non-aligned) prefill + 2 decode steps ----
    # Synthetic-weight runs use the mamba diagnostic bar (BFP4 projections;
    # see SYNTH_BAR in test_optimized_decoder.py). Real weights: 0.995.
    bar = 0.98 if (args.kind == "mamba" and not args.real_weights) else 0.995
    if not args.skip_correctness:
        S = 333
        ref = build_reference_block(cfg, KIND_LAYER[args.kind], sd)
        blocks = -(-(S + 8 + BLOCK) // BLOCK)
        paged = PagedCacheConfig(block_size=BLOCK, max_num_blocks=blocks + 8)
        dec = OptimizedDecoder.from_state_dict(
            sd,
            hf_config=cfg,
            layer_idx=KIND_LAYER[args.kind],
            mesh_device=mesh,
            max_batch_size=1,
            max_seq_len=512,
            paged_config=paged,
            policy=policy,
        )
        pt = to_tt(mesh, make_page_table(1, blocks, paged.max_num_blocks), ttnn.int32, ttnn.ROW_MAJOR_LAYOUT)
        x = rand_hidden(1, S, cfg.hidden_size)
        ref_out, cache = reference_prefill(ref, x)
        out = dec.prefill_forward(to_tt(mesh, x.reshape(1, 1, S, -1)), page_table=pt)
        passing, pcc = comp_pcc(ref_out, from_tt(out).reshape(1, S, -1), bar)
        print(f"[bench] prefill S={S} pcc={pcc} {'PASS' if passing else 'FAIL'}")
        cur = torch.tensor([S], dtype=torch.int32)
        for step in range(2):
            xd = rand_hidden(1, 1, cfg.hidden_size)
            ref_d = reference_decode_step(ref, xd, cache)
            od = dec.decode_forward(
                to_tt(mesh, xd.reshape(1, 1, 1, -1)),
                cur_pos_tensor=to_tt(mesh, cur, ttnn.int32, ttnn.ROW_MAJOR_LAYOUT),
                page_table=pt,
            )
            passing, pcc = comp_pcc(ref_d, from_tt(od).reshape(1, 1, -1), bar)
            print(f"[bench] decode step={step} pcc={pcc} {'PASS' if passing else 'FAIL'}")
            cur += 1
        del dec
        ttnn.synchronize_device(mesh)

    # ---- perf: warmed prefill + traced decode ----
    blocks = -(-(S_perf + args.decode_iters + BLOCK) // BLOCK)
    paged = PagedCacheConfig(block_size=BLOCK, max_num_blocks=blocks + 8)
    dec = OptimizedDecoder.from_state_dict(
        sd,
        hf_config=cfg,
        layer_idx=KIND_LAYER[args.kind],
        mesh_device=mesh,
        max_batch_size=1,
        max_seq_len=S_perf,
        paged_config=paged,
        policy=policy,
    )
    pt = to_tt(mesh, make_page_table(1, blocks, paged.max_num_blocks, seed=20), ttnn.int32, ttnn.ROW_MAJOR_LAYOUT)

    try:
        from tracy import signpost
    except Exception:

        def signpost(_):
            pass

    x = rand_hidden(1, S_perf, cfg.hidden_size)
    xt = to_tt(mesh, x.reshape(1, 1, S_perf, -1))
    if not args.decode_only:
        dec.prefill_forward(xt, page_table=pt)
        ttnn.synchronize_device(mesh)
        xt2 = to_tt(mesh, x.reshape(1, 1, S_perf, -1))
        signpost("PERF_PREFILL")
        t0 = time.perf_counter()
        out = dec.prefill_forward(xt2, page_table=pt)
        ttnn.synchronize_device(mesh)
        t_prefill = time.perf_counter() - t0
        signpost("PERF_PREFILL_END")
        print(f"[bench] warmed prefill S={S_perf}: {t_prefill * 1e3:.1f} ms ({S_perf / t_prefill:.0f} tok/s/layer)")
        out.deallocate(True)
    elif not args.no_warm_prefill:
        dec.prefill_forward(xt, page_table=pt)
        ttnn.synchronize_device(mesh)

    xd = rand_hidden(1, 1, cfg.hidden_size)
    cur = torch.tensor([S_perf], dtype=torch.int32)
    xdt = to_tt(mesh, xd.reshape(1, 1, 1, -1))
    cpt = to_tt(mesh, cur, ttnn.int32, ttnn.ROW_MAJOR_LAYOUT)
    dec.decode_forward(xdt, cur_pos_tensor=cpt, page_table=pt)  # compile
    ttnn.synchronize_device(mesh)
    tid = ttnn.begin_trace_capture(mesh, cq_id=0)
    out_t = dec.decode_forward(xdt, cur_pos_tensor=cpt, page_table=pt)
    ttnn.end_trace_capture(mesh, tid, cq_id=0)
    ttnn.execute_trace(mesh, tid, cq_id=0, blocking=True)

    signpost("PERF_DECODE")
    t0 = time.perf_counter()
    for _ in range(args.decode_iters):
        ttnn.execute_trace(mesh, tid, cq_id=0, blocking=False)
    ttnn.synchronize_device(mesh)
    t_decode = (time.perf_counter() - t0) / args.decode_iters
    signpost("PERF_DECODE_END")
    print(f"[bench] traced decode: {t_decode * 1e6:.0f} us/step over {args.decode_iters} replays")
    ttnn.release_trace(mesh, tid)
    _ = out_t


if __name__ == "__main__":
    main()
