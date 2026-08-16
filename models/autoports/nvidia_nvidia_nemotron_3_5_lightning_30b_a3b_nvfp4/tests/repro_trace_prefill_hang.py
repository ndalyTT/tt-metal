# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""Bisect repro for the post-trace prefill hang seen in
test_full_model_trace.py::test_token_feedback_and_position_on_device
(host blocked enqueueing layer-0 prefill rms_norm; triage showed kernel
.text mismatches for eltwise_sfpu/reader_unary/writer_unary on device 1).

Sequence (matches the failing test):
  build gen (max_seq_len=65536, warmup=True: prefill-128 compile + trace
  capture) -> decode_forward at pos 7 and 8 -> reset() -> generate(32-token
  prompt, 8 greedy tokens).

Toggles bisect the suspects:
  --skip-decodefwd     drop the two direct decode_forward calls
  --skip-reset-mult    make reset skip the ttnn.multiply_ cache zeroing
  --prompt-len N       the post-reset prompt length (default 32)
  --seq-len N          generator max_seq_len (default 65536)

Prints REPRO_OK if the sequence completes.
"""

import argparse
import os

import torch

import ttnn

os.environ.setdefault("NEMOTRON_WEIGHT_CACHE", "/home/ttuser/nemo35lightning/weight_cache")

from models.autoports.nvidia_nvidia_nemotron_3_5_lightning_30b_a3b_nvfp4.tt.generator import NemotronGenerator
from models.autoports.nvidia_nvidia_nemotron_3_5_lightning_30b_a3b_nvfp4.tt.model import open_full_model_mesh

PROMPT = list(range(1000, 1032))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-decodefwd", action="store_true")
    ap.add_argument("--skip-reset-mult", action="store_true")
    ap.add_argument("--prompt-len", type=int, default=32)
    ap.add_argument("--seq-len", type=int, default=65536)
    ap.add_argument("--two-generates", action="store_true", help="repeat the same-length generate (E1)")
    ap.add_argument("--first-gen-tokens", type=int, default=8, help="decode tokens in the first generate")
    args = ap.parse_args()

    mesh = open_full_model_mesh()
    try:
        gen = NemotronGenerator(mesh, max_batch_size=1, max_seq_len=args.seq_len)
        print("BUILT", flush=True)
        if not args.skip_decodefwd:
            gen.decode_forward(torch.tensor([[1234]]), torch.tensor([7]))
            gen.decode_forward(torch.tensor([[98765]]), torch.tensor([8]))
            print("DECODEFWD_DONE", flush=True)
        if args.skip_reset_mult:
            gen.model.reset_states = lambda: None
        gen.reset()
        print("RESET_DONE", flush=True)
        prompt = [(37 * i + 11) % 100000 + 10 for i in range(args.prompt_len)]
        out = gen.generate(prompt, args.first_gen_tokens, next_input=None, enable_trace=True, stop_on_eos=False)
        print(f"GEN_DONE {out}", flush=True)
        if args.two_generates:
            gen.reset()
            out2 = gen.generate(prompt, 8, next_input=None, enable_trace=True, stop_on_eos=False)
            print(f"GEN2_DONE {out2}", flush=True)
        print("REPRO_OK", flush=True)
    finally:
        ttnn.close_mesh_device(mesh)


if __name__ == "__main__":
    main()
