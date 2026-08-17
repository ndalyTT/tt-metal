# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""Long sampled decode loop through the adapter (reduced 3-layer target).

Mirrors serving decode exactly (model trace replay + split-sampler trace
replay + per-step CHANGING seed writes) minus the vLLM engine, and checks:
- run-to-run determinism of every row's token sequence;
- cross-device equality of the replicated sampled-token tensor every step.

Usage: python .../repro_adapter_sampled_loop.py [--steps 200] [--rows 10]
"""

import argparse
import os
from types import SimpleNamespace

import torch

import ttnn

os.environ.setdefault("NEMOTRON_WEIGHT_CACHE", "/home/ttuser/nemo35lightning/weight_cache")
os.environ["NEMOTRON_VLLM_LAYERS"] = "0,1,5"

from models.autoports.nvidia_nvidia_nemotron_3_5_lightning_30b_a3b_nvfp4.tt import hf_weights as hw
from models.autoports.nvidia_nvidia_nemotron_3_5_lightning_30b_a3b_nvfp4.tt.generator_vllm import NemotronHForCausalLM
from models.autoports.nvidia_nvidia_nemotron_3_5_lightning_30b_a3b_nvfp4.tt.model import open_full_model_mesh

B = 32
MAX_LEN = 32768
NUM_BLOCKS = MAX_LEN // 64 + B
WIDTH = MAX_LEN // 64


def _real_prompt(n=32):
    from pathlib import Path

    from models.common.readiness_check.schema import load_reference

    ref = load_reference(Path(__file__).resolve().parents[1] / "readiness_aime24_chat.refpt")
    return ref.entries[0].prompt_tokens[0][:n].tolist()


def _sp(n_rows, seed, penalized=False):
    if penalized:
        return SimpleNamespace(
            temperature=[0.0] * B,
            top_k=[1] * B,
            top_p=[1.0] * B,
            seed=[None] * B,
            presence_penalty=[1.5 if (r % 2 and r < n_rows) else 0.0 for r in range(B)],
            frequency_penalty=[0.0] * B,
            repetition_penalty=[1.0] * B,
            num_logprobs=None,
            enable_log_probs=[False] * B,
        )
    return SimpleNamespace(
        temperature=[1.0] * n_rows + [0.0] * (B - n_rows),
        top_k=[50] * n_rows + [1] * (B - n_rows),
        top_p=[1.0] * B,
        seed=[seed] * n_rows + [None] * (B - n_rows),
        presence_penalty=[0.0] * B,
        frequency_penalty=[0.0] * B,
        repetition_penalty=[1.0] * B,
        num_logprobs=None,
        enable_log_probs=[False] * B,
    )


def run_loop(ad, n_rows, steps, seed, penalized=False):
    prompt = _real_prompt(16)
    pt = torch.zeros(B, WIDTH, dtype=torch.int32)
    for r in range(n_rows):
        pt[r, :8] = torch.arange(8 + 8 * r, 16 + 8 * r, dtype=torch.int32)
    sp = _sp(n_rows, seed, penalized)
    cur = [0] * B
    pos = [-1] * B
    for r in range(n_rows):
        out = ad.prefill_forward(
            tokens=torch.tensor(prompt, dtype=torch.long).reshape(1, -1),
            page_table=pt[r : r + 1],
            kv_cache=ad._test_kv,
            enable_trace=True,
            prompt_lens=[len(prompt)],
            start_pos=torch.zeros(1, dtype=torch.int32),
            sampling_params=sp,
            empty_slots=[r],
        )
        cur[r] = int(out[0])
        pos[r] = len(prompt)
    seqs = [[cur[r]] for r in range(n_rows)]
    xdev_div = 0
    diverged = set()
    prompt_pad = None
    out_hist = None
    n_out = 0
    if penalized:
        prompt_pad = torch.full((B, len(prompt)), -1, dtype=torch.int64)
        out_hist = torch.full((B, steps + 8), -1, dtype=torch.int64)
        for r in range(n_rows):
            prompt_pad[r, :] = torch.tensor(prompt)
            out_hist[r, 0] = cur[r]
        n_out = 1
    for i in range(steps):
        out = ad.decode_forward(
            tokens=torch.tensor(cur, dtype=torch.int32).reshape(B, 1),
            start_pos=torch.tensor(pos, dtype=torch.int32),
            page_table=pt,
            kv_cache=ad._test_kv,
            enable_trace=True,
            read_from_device=True,
            sampling_params=sp,
            reset_batch=(i == 0),
            prompt_tokens=prompt_pad if penalized else None,
            output_tokens=out_hist[:, :n_out] if penalized else None,
        )
        if penalized:
            for r in range(n_rows):
                out_hist[r, n_out] = int(out[r])
            n_out += 1
        # Cross-device equality of the replicated sampled-token tensor.
        shards = [ttnn.to_torch(s).reshape(-1)[:B] for s in ttnn.get_device_tensors(ad.gen.tok_dev)]
        for d in range(1, len(shards)):
            if not torch.equal(shards[0], shards[d]):
                xdev_div += 1
                rows = [(r, int(shards[0][r]), int(shards[d][r])) for r in range(B) if shards[0][r] != shards[d][r]]
                print(f"XDEV DIVERGENCE step {i} dev0 vs dev{d}: {rows[:6]}", flush=True)
                break
        # Which stage diverges first: model logits rows or sampler draws?
        # (All active rows share prompt+seed, so until a row's TOKEN history
        # diverges, its logits must be bitwise-equal to row 0's.)
        if ad.gen._model_trace is not None:
            lg = torch.cat(
                [ttnn.to_torch(s).float() for s in ttnn.get_device_tensors(ad.gen._model_trace[1])], dim=-1
            ).reshape(-1, ad.model.vocab)
            toks_now = shards[0]
            for r in range(1, n_rows):
                if r in diverged:
                    continue
                logit_eq = torch.equal(lg[r], lg[0])
                tok_eq = bool(toks_now[r] == toks_now[0])
                if not logit_eq or not tok_eq:
                    n_diff = int((lg[r] != lg[0]).sum())
                    mx = float((lg[r] - lg[0]).abs().max())
                    print(
                        f"FIRST DIVERGENCE row {r} at step {i}: logits_equal={logit_eq} "
                        f"(n_diff={n_diff}, max_abs={mx:.6g}) token_equal={tok_eq} "
                        f"tok0={int(toks_now[0])} tokr={int(toks_now[r])}",
                        flush=True,
                    )
                    diverged.add(r)
        for r in range(n_rows):
            cur[r] = int(out[r])
            pos[r] += 1
            seqs[r].append(cur[r])
    return seqs, xdev_div


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=200)
    ap.add_argument("--rows", type=int, default=10)
    ap.add_argument(
        "--const-seed",
        action="store_true",
        help="A/B: freeze seed content after the first decode step (no per-step host seed writes)",
    )
    ap.add_argument(
        "--penalized",
        action="store_true",
        help="all rows temperature=0 (greedy), presence penalty 1.5 on odd rows: exercises the "
        "penalized EAGER sampler after the model trace (stage-review watch item); every row must "
        "be deterministic across runs and even no-penalty rows identical to each other",
    )
    args = ap.parse_args()

    mesh = open_full_model_mesh()
    try:
        ad = NemotronHForCausalLM.initialize_vllm_model(
            hf_config=hw.load_hf_config(), mesh_device=mesh, max_batch_size=B, max_seq_len=MAX_LEN
        )
        kv = ad.allocate_kv_cache((NUM_BLOCKS, 1, 64, 128), torch.bfloat16, 6)
        ad.warmup_model_prefill(kv_cache=kv, can_sample_on_device=True, enable_trace=False)
        ad.warmup_model_decode(
            kv_cache=kv, max_batch_size=B, num_blocks=NUM_BLOCKS, can_sample_on_device=True, enable_trace=False
        )
        ad.warmup_model_prefill(kv_cache=kv, can_sample_on_device=True, enable_trace=True)
        ad.warmup_model_decode(
            kv_cache=kv, max_batch_size=B, num_blocks=NUM_BLOCKS, can_sample_on_device=True, enable_trace=True
        )
        ad._test_kv = kv
        print("warmup done", flush=True)

        if args.const_seed:
            import types

            orig = ad._maybe_write_seeds
            state = {"wrote": False}

            def once(self, sampling_params, cur_pos):
                if state["wrote"]:
                    return
                state["wrote"] = True
                orig(sampling_params, cur_pos)

            ad._maybe_write_seeds = types.MethodType(once, ad)
        s1, d1 = run_loop(ad, args.rows, args.steps, seed=0, penalized=args.penalized)
        print(f"run1 done xdev_div={d1}", flush=True)
        if args.const_seed:
            state["wrote"] = False
        s2, d2 = run_loop(ad, args.rows, args.steps, seed=0, penalized=args.penalized)
        print(f"run2 done xdev_div={d2}", flush=True)

        # Same seed + same prompt for every row -> all rows should match each
        # other AND reproduce across runs. In --penalized mode, compare
        # no-penalty rows to row 0 and penalized rows to row 1.
        if args.penalized:
            row_mismatch = sum(1 for r in range(0, args.rows, 2) if s1[r] != s1[0]) + sum(
                1 for r in range(1, args.rows, 2) if s1[r] != s1[1]
            )
        else:
            row_mismatch = sum(1 for r in range(args.rows) if s1[r] != s1[0])
        run_mismatch = sum(1 for r in range(args.rows) if s1[r] != s2[r])
        print(f"rows differing from row0 (run1): {row_mismatch}")
        print(f"rows differing across runs: {run_mismatch}")
        for r in range(args.rows):
            if s1[r] != s1[0]:
                first = next(i for i in range(len(s1[0])) if s1[r][i] != s1[0][i])
                print(
                    f"  row {r} diverges from row0 at token {first}: {s1[0][max(0,first-1):first+2]} vs {s1[r][max(0,first-1):first+2]}"
                )
        print("LOOP_STABLE" if (row_mismatch == 0 and run_mismatch == 0 and d1 + d2 == 0) else "LOOP_ANOMALOUS")
    finally:
        ttnn.close_mesh_device(mesh)
        ttnn.set_fabric_config(ttnn.FabricConfig.DISABLED)


if __name__ == "__main__":
    main()
