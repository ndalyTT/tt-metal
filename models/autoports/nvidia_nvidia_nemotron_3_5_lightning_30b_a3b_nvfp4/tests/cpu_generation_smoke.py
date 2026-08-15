# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""Dequantization sanity check: build the full NemotronH model on CPU from the
manually dequantized checkpoint and greedy-generate a few tokens.

NVFP4 nibble order / scale layout bugs are position-sensitive and invisible to
single-layer PCC tests (reference and TTNN share the dequantized weights), so
coherent CPU generation is the evidence that the dequantizer is correct.

Run: python models/autoports/<model>/tests/cpu_generation_smoke.py
"""

import time

import torch
from transformers import AutoTokenizer
from transformers.models.nemotron_h.modeling_nemotron_h import NemotronHForCausalLM

from models.autoports.nvidia_nvidia_nemotron_3_5_lightning_30b_a3b_nvfp4.tt import hf_weights as hw


def main():
    cfg = hw.load_hf_config()
    cfg.use_mamba_kernels = False
    cfg._attn_implementation = "eager"
    reader = hw._ShardReader()

    t0 = time.time()
    with torch.device("meta"):
        model = NemotronHForCausalLM(cfg)
    model = model.to_empty(device="cpu").to(torch.bfloat16).eval()
    print(f"model skeleton built in {time.time() - t0:.0f}s")

    sd = {}
    t0 = time.time()
    sd["model.embeddings.weight"] = reader.get("backbone.embeddings.weight")
    sd["model.norm_f.weight"] = reader.get("backbone.norm_f.weight")
    sd["lm_head.weight"] = hw._dequant_linear(reader, "lm_head").to(torch.bfloat16)
    for lyr in range(cfg.num_hidden_layers):
        block_sd = hw.load_block_state_dict(lyr, reader=reader, config=cfg)
        for k, v in block_sd.items():
            sd[f"model.layers.{lyr}.{k}"] = v
        if lyr % 10 == 0:
            print(f"  layer {lyr} loaded ({time.time() - t0:.0f}s)")
    missing, unexpected = model.load_state_dict(sd, strict=False, assign=True)
    assert not unexpected, unexpected[:5]
    assert not missing, missing[:5]
    print(f"weights loaded in {time.time() - t0:.0f}s")

    tok = AutoTokenizer.from_pretrained(hw.snapshot_dir())
    prompts = [
        "The capital of France is",
        "Water is made of two elements:",
    ]
    for prompt in prompts:
        ids = tok(prompt, return_tensors="pt").input_ids
        t0 = time.time()
        with torch.no_grad():
            out = model.generate(ids, max_new_tokens=16, do_sample=False)
        text = tok.decode(out[0], skip_special_tokens=True)
        print(f"[{time.time() - t0:.0f}s] PROMPT: {prompt!r}")
        print(f"  OUTPUT: {text!r}")


if __name__ == "__main__":
    main()
