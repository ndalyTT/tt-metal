# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""Bench harness for the multichip decoder on the 1x4 QuietBox2 ring.

Runs one layer kind: correctness PCC vs the fp32 CPU reference (prefill S=333
non-aligned + 2 decode steps), then warmed prefill S=2048 wall time and traced
decode replays — the same methodology as bench_optimized.py so the numbers are
directly comparable to the stage-02 single-chip baseline.

Usage:
    python tests/bench_multichip.py --kind moe [--real-weights] \
        [--skip-correctness] [--decode-only] [--decode-iters 32]
"""

import argparse
import time

import torch

import ttnn
from models.autoports.nvidia_nvidia_nemotron_3_5_lightning_30b_a3b_nvfp4.tests.utils import (
    KIND_LAYER,
    load_config,
    load_state_dict,
    make_page_table,
    rand_hidden,
)
from models.autoports.nvidia_nvidia_nemotron_3_5_lightning_30b_a3b_nvfp4.tests.utils_mc import from_mesh, to_mesh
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

BLOCK = 64


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kind", required=True, choices=["mamba", "attention", "moe"])
    ap.add_argument("--policy", nargs="*", default=[], help="OptPolicy overrides, e.g. moe_up_dec=0,28")
    ap.add_argument("--real-weights", action="store_true")
    ap.add_argument("--skip-correctness", action="store_true")
    ap.add_argument("--decode-only", action="store_true")
    ap.add_argument("--prefill-s", type=int, default=2048)
    ap.add_argument("--decode-iters", type=int, default=32)
    ap.add_argument("--no-warm-prefill", action="store_true", help="skip prefill entirely (profiling decode windows)")
    args = ap.parse_args()

    from models.autoports.nvidia_nvidia_nemotron_3_5_lightning_30b_a3b_nvfp4.tests.bench_optimized import DTYPES
    from models.autoports.nvidia_nvidia_nemotron_3_5_lightning_30b_a3b_nvfp4.tt.multichip_decoder import MultichipPolicy

    kw = {}
    for kv in args.policy:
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
    args.policy_obj = MultichipPolicy(**kw)
    print(f"[bench-mc] kind={args.kind} mesh=1x4 ring policy={args.policy_obj}")
    torch.manual_seed(20)
    cfg = load_config()
    sd = load_state_dict(args.kind, real_weights=args.real_weights)
    mesh = open_multichip_mesh()
    get_ccl_manager(mesh)
    try:
        run(mesh, cfg, sd, args)
    finally:
        ttnn.close_mesh_device(mesh)


def run(mesh, cfg, sd, args):
    S_perf = args.prefill_s

    bar = 0.98 if (args.kind == "mamba" and not args.real_weights) else 0.995
    if not args.skip_correctness:
        S = 333
        ref = build_reference_block(cfg, KIND_LAYER[args.kind], sd)
        blocks = -(-(S + 8 + BLOCK) // BLOCK)
        paged = PagedCacheConfig(block_size=BLOCK, max_num_blocks=blocks + 8)
        dec = MultichipDecoder.from_state_dict(
            sd,
            hf_config=cfg,
            layer_idx=KIND_LAYER[args.kind],
            mesh_device=mesh,
            max_batch_size=1,
            max_seq_len=512,
            paged_config=paged,
            policy=args.policy_obj,
        )
        pt = to_mesh(mesh, make_page_table(1, blocks, paged.max_num_blocks), ttnn.int32, ttnn.ROW_MAJOR_LAYOUT)
        x = rand_hidden(1, S, cfg.hidden_size)
        ref_out, cache = reference_prefill(ref, x)
        out = dec.prefill_forward(to_mesh(mesh, x.reshape(1, 1, S, -1)), page_table=pt)
        passing, pcc = comp_pcc(ref_out, from_mesh(out, mesh).reshape(1, S, -1), bar)
        print(f"[bench-mc] prefill S={S} pcc={pcc} {'PASS' if passing else 'FAIL'}")
        cur = torch.tensor([S], dtype=torch.int32)
        for step in range(2):
            xd = rand_hidden(1, 1, cfg.hidden_size)
            ref_d = reference_decode_step(ref, xd, cache)
            od = dec.decode_forward(
                to_mesh(mesh, xd.reshape(1, 1, 1, -1)),
                cur_pos_tensor=to_mesh(mesh, cur, ttnn.int32, ttnn.ROW_MAJOR_LAYOUT),
                page_table=pt,
            )
            passing, pcc = comp_pcc(ref_d, from_mesh(od, mesh).reshape(1, 1, -1), bar)
            print(f"[bench-mc] decode step={step} pcc={pcc} {'PASS' if passing else 'FAIL'}")
            cur += 1
        del dec
        ttnn.synchronize_device(mesh)

    blocks = -(-(S_perf + args.decode_iters + BLOCK) // BLOCK)
    paged = PagedCacheConfig(block_size=BLOCK, max_num_blocks=blocks + 8)
    dec = MultichipDecoder.from_state_dict(
        sd,
        hf_config=cfg,
        layer_idx=KIND_LAYER[args.kind],
        mesh_device=mesh,
        max_batch_size=1,
        max_seq_len=S_perf,
        paged_config=paged,
        policy=args.policy_obj,
    )
    pt = to_mesh(mesh, make_page_table(1, blocks, paged.max_num_blocks, seed=20), ttnn.int32, ttnn.ROW_MAJOR_LAYOUT)

    try:
        from tracy import signpost
    except Exception:

        def signpost(_):
            pass

    x = rand_hidden(1, S_perf, cfg.hidden_size)
    xt = to_mesh(mesh, x.reshape(1, 1, S_perf, -1))
    if not args.decode_only:
        dec.prefill_forward(xt, page_table=pt)
        ttnn.synchronize_device(mesh)
        xt2 = to_mesh(mesh, x.reshape(1, 1, S_perf, -1))
        signpost("PERF_PREFILL")
        t0 = time.perf_counter()
        out = dec.prefill_forward(xt2, page_table=pt)
        ttnn.synchronize_device(mesh)
        t_prefill = time.perf_counter() - t0
        signpost("PERF_PREFILL_END")
        print(f"[bench-mc] warmed prefill S={S_perf}: {t_prefill * 1e3:.1f} ms ({S_perf / t_prefill:.0f} tok/s/layer)")
        out.deallocate(True)
    elif not args.no_warm_prefill:
        dec.prefill_forward(xt, page_table=pt)
        ttnn.synchronize_device(mesh)

    xd = rand_hidden(1, 1, cfg.hidden_size)
    cur = torch.tensor([S_perf], dtype=torch.int32)
    xdt = to_mesh(mesh, xd.reshape(1, 1, 1, -1))
    cpt = to_mesh(mesh, cur, ttnn.int32, ttnn.ROW_MAJOR_LAYOUT)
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
    print(f"[bench-mc] traced decode: {t_decode * 1e6:.0f} us/step over {args.decode_iters} replays")
    ttnn.release_trace(mesh, tid)
    _ = out_t


if __name__ == "__main__":
    main()
