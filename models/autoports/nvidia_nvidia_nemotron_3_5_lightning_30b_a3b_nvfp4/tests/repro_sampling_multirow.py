# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""Repro: Sampling1D multi-row non-greedy correctness on the 1x4 mesh.

Serving evidence (vLLM stage): with >1 active user and top_k > 1, only user
row 0 samples a token from its top-k candidate set; other rows return junk.
Greedy (k=1) is correct for all rows.

This drives the exact serving sampler (models/common/modules/sampling/
sampling_1d.py Sampling1D, same construction as tt/model.py) over controlled
vocab-sharded logits: row r has its top-k mass on global token ids
[1000*r, 1000*r + K); any correct sampler must return an id in that window
for row r.

Usage: python .../repro_sampling_multirow.py [--users 8] [--k 2] [--greedy]
"""

import argparse

import torch

import ttnn
from models.common.modules.sampling.sampling_1d import Sampling1D, Sampling1DConfig
from models.common.modules.tt_ccl import get_tt_ccl

VOCAB = 131072
B = 32


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--users", type=int, default=8)
    ap.add_argument("--k", type=int, default=2)
    ap.add_argument("--greedy", action="store_true", help="k=1 control")
    ap.add_argument("--junk-pad", action="store_true", help="poison padding rows with NaN/Inf/huge")
    ap.add_argument("--seed-mode", choices=("large", "small", "equal"), default="large")
    ap.add_argument("--trials", type=int, default=500)
    ap.add_argument(
        "--ties", action="store_true", help="make all top-K candidates EXACTLY tied (real-logits bf16 tie regime)"
    )
    ap.add_argument(
        "--serving-rows",
        action="store_true",
        help="serving row mix: active rows k=K/p=1.0/equal seeds, padding rows k=1/p=0/changing nonce seeds",
    )
    ap.add_argument(
        "--vary-pad",
        action="store_true",
        help="rewrite PADDING-row logits with fresh junk every trial (active rows fixed); active draws must not move",
    )
    ap.add_argument(
        "--pre-compute",
        type=int,
        default=0,
        help="N chained busy-work eltwise ops captured in the trace BEFORE the sampler (mimics the model trace preceding the sampler in serving)",
    )
    ap.add_argument(
        "--two-traces",
        action="store_true",
        help="capture busy work and sampler as SEPARATE traces and replay both per trial (exact serving structure)",
    )
    args = ap.parse_args()
    K = 1 if args.greedy else args.k

    ttnn.set_fabric_config(ttnn.FabricConfig.FABRIC_1D_RING)
    mesh = ttnn.open_mesh_device(ttnn.MeshShape(1, 4))
    print("mesh open", flush=True)
    try:
        sampler = Sampling1D.from_config(
            Sampling1DConfig(
                vocab_size=VOCAB,
                mesh_device=mesh,
                tt_ccl=get_tt_ccl(mesh),
                max_batch_size=B,
                max_top_k=32,
                num_gather_links=1,
                allow_force_argmax=True,
                ag_topology=ttnn.Topology.Linear,
            )
        )
        print("sampler built", flush=True)
        sampler.load_device_buffers()
        print("buffers loaded", flush=True)

        # Controlled logits: row r puts descending peaks on ids 1000r..1000r+K-1.
        logits = torch.full((1, 1, B, VOCAB), -10.0)
        for r in range(B):
            for j in range(max(K, 2)):
                step_v = 0.0 if args.ties else j * 0.5
                logits[0, 0, r, 1000 * r + j] = 10.0 - step_v
        if args.junk_pad:
            # Serving padded rows carry garbage logits (junk mamba/KV state);
            # poison rows args.users.. with NaN/Inf/huge to test row isolation.
            g = torch.Generator().manual_seed(3)
            for r in range(args.users, B):
                row = torch.randn(VOCAB, generator=g) * 1e30
                row[::7] = float("nan")
                row[1::11] = float("inf")
                row[2::13] = float("-inf")
                logits[0, 0, r] = row
        tt_logits = ttnn.from_torch(
            logits,
            dtype=ttnn.bfloat16,
            layout=ttnn.TILE_LAYOUT,
            device=mesh,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            mesh_mapper=ttnn.ShardTensorToMesh(mesh, dim=-1),
        )
        rep = ttnn.ReplicateTensorToMesh(mesh)
        mk = lambda t, dt: ttnn.from_torch(
            t, dtype=dt, layout=ttnn.ROW_MAJOR_LAYOUT, device=mesh, mesh_mapper=rep
        )  # noqa: E731
        if args.serving_rows:
            k_host = torch.tensor([K] * args.users + [1] * (B - args.users), dtype=torch.int32)
            p_host = torch.tensor([1.0] * args.users + [0.0] * (B - args.users))
        else:
            k_host = torch.full((B,), K, dtype=torch.int32)
            p_host = torch.full((B,), 0.0 if K == 1 else 0.9)
        k = mk(k_host, ttnn.int32)
        p = mk(p_host, ttnn.bfloat16)
        temp = mk(torch.ones(B), ttnn.bfloat16)
        if args.seed_mode == "large":
            seed_vals = torch.arange(1, B + 1, dtype=torch.int32) * 7919
        elif args.seed_mode == "small":
            seed_vals = torch.arange(7, 7 + B, dtype=torch.int32)  # serving: seed+pos, tiny values
        else:
            seed_vals = torch.full((B,), 12, dtype=torch.int32)  # same seed all rows
        seeds = mk(seed_vals, ttnn.uint32)
        out_tok = mk(torch.zeros(1, 1, 1, B, dtype=torch.int32), ttnn.uint32)

        print("inputs built", flush=True)
        for trial in range(3):
            tok, _ = sampler.decode_forward(tt_logits, k=k, p=p, temp=temp, seeds=seeds, tt_out_tok=out_tok)
            got = ttnn.to_torch(ttnn.get_device_tensors(out_tok)[0]).reshape(-1)[:B].tolist()
            bad = [r for r in range(args.users) if not (1000 * r <= got[r] < 1000 * r + max(K, 1))]
            print(f"eager trial {trial}: rows0..{args.users - 1} = {got[: args.users]}")
            print("PASS" if not bad else f"FAIL rows {bad}")

        # Traced replay path — exactly the serving decode contract: capture the
        # sampler over persistent inputs, then replay with per-step seed
        # refreshes. Serving shows a SPORADIC anomaly (one row occasionally
        # draws a different token with identical seed/pos/history), so replay
        # many times with FIXED seed content: every replay must produce the
        # identical token vector. Any deviation = the serving bug.
        busy = None
        if args.pre_compute:
            busy = ttnn.from_torch(
                torch.randn(1, 1, 2048, 2048),
                dtype=ttnn.bfloat16,
                layout=ttnn.TILE_LAYOUT,
                device=mesh,
                mesh_mapper=rep,
            )
            # compile the busy ops once before capture (wedge invariant)
            x = busy
            for _ in range(args.pre_compute):
                x = ttnn.mul(x, 1.0001)
                x = ttnn.sin(x)
            ttnn.synchronize_device(mesh)
        busy_tid = None
        if args.two_traces and args.pre_compute:
            busy_tid = ttnn.begin_trace_capture(mesh, cq_id=0)
            x = busy
            for _ in range(args.pre_compute):
                x = ttnn.mul(x, 1.0001)
                x = ttnn.sin(x)
            ttnn.end_trace_capture(mesh, busy_tid, cq_id=0)
        tid = ttnn.begin_trace_capture(mesh, cq_id=0)
        if args.pre_compute and not args.two_traces:
            x = busy
            for _ in range(args.pre_compute):
                x = ttnn.mul(x, 1.0001)
                x = ttnn.sin(x)
        sampler.decode_forward(tt_logits, k=k, p=p, temp=temp, seeds=seeds, tt_out_tok=out_tok)
        ttnn.end_trace_capture(mesh, tid, cq_id=0)
        print("sampler trace captured", flush=True)

        # Reference draw with the fixed seeds.
        ttnn.copy_host_to_device_tensor(
            ttnn.from_torch(seed_vals, dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, mesh_mapper=rep), seeds
        )
        ttnn.execute_trace(mesh, tid, cq_id=0, blocking=False)
        ref = ttnn.to_torch(ttnn.get_device_tensors(out_tok)[0]).reshape(-1)[:B].tolist()
        print(f"reference draw: {ref[: args.users]}")
        anomalies = 0
        for trial in range(args.trials):
            # Rewrite the SAME seed content each replay (mirrors serving's
            # per-step seed refresh host->device write).
            ttnn.copy_host_to_device_tensor(
                ttnn.from_torch(seed_vals, dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, mesh_mapper=rep), seeds
            )
            if busy_tid is not None:
                ttnn.execute_trace(mesh, busy_tid, cq_id=0, blocking=False)
            ttnn.execute_trace(mesh, tid, cq_id=0, blocking=False)
            got = ttnn.to_torch(ttnn.get_device_tensors(out_tok)[0]).reshape(-1)[:B].tolist()
            if got != ref:
                anomalies += 1
                diff = [(r, ref[r], got[r]) for r in range(B) if got[r] != ref[r]]
                print(f"ANOMALY at trial {trial}: rows(ref,got)={diff[:8]}")

        # Serving-exact variant: the seed CONTENT CHANGES every step (seed+pos
        # stream) while the previous replay may still be in flight on laggard
        # devices; the sampled-token tensor is REPLICATED and must stay
        # identical across all mesh devices (the model consumes it per device).
        gvary = torch.Generator().manual_seed(11)
        print("changing-seed x-device consistency phase", flush=True)
        div_trials = 0
        row_mismatch = 0
        for trial in range(args.trials):
            new_seeds = seed_vals + (0 if args.vary_pad else trial % 97)
            if args.serving_rows:
                new_seeds = new_seeds.clone()
                new_seeds[args.users :] = (
                    trial * 7919 + torch.arange(B - args.users, dtype=torch.int32) * 131
                ) & 0x7FFFFFFF
            ttnn.copy_host_to_device_tensor(
                ttnn.from_torch(new_seeds, dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, mesh_mapper=rep), seeds
            )
            if args.vary_pad:
                newlog = logits.clone()
                for r in range(args.users, B):
                    newlog[0, 0, r] = torch.randn(VOCAB, generator=gvary) * 8.0
                ttnn.copy_host_to_device_tensor(
                    ttnn.from_torch(
                        newlog,
                        dtype=ttnn.bfloat16,
                        layout=ttnn.TILE_LAYOUT,
                        mesh_mapper=ttnn.ShardTensorToMesh(mesh, dim=-1),
                    ),
                    tt_logits,
                )
            if busy_tid is not None:
                ttnn.execute_trace(mesh, busy_tid, cq_id=0, blocking=False)
            ttnn.execute_trace(mesh, tid, cq_id=0, blocking=False)
            shards = [ttnn.to_torch(s).reshape(-1)[:B] for s in ttnn.get_device_tensors(out_tok)]
            base = shards[0]
            for d in range(1, len(shards)):
                if not torch.equal(base, shards[d]):
                    div_trials += 1
                    rows = [(r, int(base[r]), int(shards[d][r])) for r in range(B) if base[r] != shards[d][r]]
                    print(f"XDEV DIVERGENCE trial {trial} dev0 vs dev{d}: {rows[:6]}")
                    break
            got = base.tolist()
            miss = [r for r in range(args.users) if not (1000 * r <= got[r] < 1000 * r + max(K, 1))]
            if miss:
                row_mismatch += 1
                print(f"WINDOW MISS trial {trial}: rows {miss} toks {[got[r] for r in miss]}")
        print(f"changing-seed: trials={args.trials} xdev_divergent={div_trials} window_misses={row_mismatch}")
        print("XDEV_STABLE" if div_trials == 0 and row_mismatch == 0 else "XDEV_ANOMALOUS")
        window = [r for r in range(B) if not (1000 * r <= ref[r] < 1000 * r + max(K, 1))]
        print(f"trials={args.trials} anomalies={anomalies} out-of-window-rows={window}")
        print("TRACED_STABLE" if anomalies == 0 and not window else "TRACED_ANOMALOUS")
        ttnn.release_trace(mesh, tid)
    finally:
        ttnn.close_mesh_device(mesh)
        ttnn.set_fabric_config(ttnn.FabricConfig.DISABLED)


if __name__ == "__main__":
    main()
