# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""Decisive experiment: are row-0 decode logits bitwise-invariant to the
content of OTHER batch rows?

Sampled serving reproducibility fails while greedy passes and the split
sampler is deterministic in isolation (repro_sampling_multirow.py). The
remaining hypothesis: the model's decode logits for row r are perturbed at
the ULP level by other rows' content (MoE expert-union accumulation order is
batch-coupled), which flips sampled top-k candidate order but never moves a
greedy argmax with margin.

Protocol (reduced 3-layer target, host-sampling decode so logits come back):
  cycle(a): prefill rows 0 and 1; decode one step with row-1 token = A
  cycle(b): same with row-1 token = B
  cycle(c): repeat of cycle(a)  (control)
Compare row-0 logits bitwise: (a) vs (c) must match (determinism control);
(a) vs (b) differing proves batch coupling.
"""

import os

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


def _real_prompt(n=16):
    from pathlib import Path

    from models.common.readiness_check.schema import load_reference

    ref = load_reference(Path(__file__).resolve().parents[1] / "readiness_aime24_chat.refpt")
    return ref.entries[0].prompt_tokens[0][:n].tolist()


def main():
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
        prompt = _real_prompt(16)
        pt = torch.zeros(B, WIDTH, dtype=torch.int32)
        pt[0, :8] = torch.arange(8, 16, dtype=torch.int32)
        pt[1, :8] = torch.arange(24, 32, dtype=torch.int32)

        def cycle(row1_token):
            for r in (0, 1):
                ad.prefill_forward(
                    tokens=torch.tensor(prompt, dtype=torch.long).reshape(1, -1),
                    page_table=pt[r : r + 1],
                    kv_cache=kv,
                    enable_trace=True,
                    prompt_lens=[len(prompt)],
                    start_pos=torch.zeros(1, dtype=torch.int32),
                    sampling_params=None,  # host mode: logits back
                    empty_slots=[r],
                )
            toks = [1000, row1_token] + [0] * (B - 2)
            pos = [len(prompt), len(prompt)] + [-1] * (B - 2)
            logits = ad.decode_forward(
                tokens=torch.tensor(toks, dtype=torch.int32).reshape(B, 1),
                start_pos=torch.tensor(pos, dtype=torch.int32),
                page_table=pt,
                kv_cache=kv,
                enable_trace=True,
                read_from_device=True,
                sampling_params=None,  # host mode: logits back
                reset_batch=True,
            )
            return logits[0, 0]  # row-0 logits (vocab,)

        a = cycle(2000)
        b = cycle(3000)
        c = cycle(2000)
        det_ok = torch.equal(a, c)
        coupled = not torch.equal(a, b)
        diff_ab = (a != b).sum().item()
        diff_ac = (a != c).sum().item()
        max_ab = (a - b).abs().max().item()
        print(f"determinism control (a vs c): equal={det_ok} n_diff={diff_ac}")
        print(f"other-row coupling  (a vs b): differs={coupled} n_diff={diff_ab} max_abs_diff={max_ab:.6g}")
        if det_ok and coupled:
            print("VERDICT: row-0 logits are deterministic but batch-coupled (other-row content perturbs them)")
        elif not det_ok:
            print("VERDICT: row-0 logits are NOT even run-to-run deterministic")
        else:
            print("VERDICT: no batch coupling detected")
    finally:
        ttnn.close_mesh_device(mesh)
        ttnn.set_fabric_config(ttnn.FabricConfig.DISABLED)


if __name__ == "__main__":
    main()
