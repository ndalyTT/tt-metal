# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""Reduced-model smoke for one precision-config candidate.

Builds a 3-layer (mamba 0 / moe 1 / attention 5) generator under
NEMOTRON_PRECISION_CONFIG (or the default resolution), runs a non-aligned
71-token prefill + 8 traced greedy decode steps, and dumps the prefill
last-position logits top-8 and the decode token ids to JSON. With
``--compare <baseline.json>`` it reports top-1 agreement and logit PCC vs a
previous (baseline-config) run — the quick dtype-semantics check the sweep
skill requires before spending a full-model run on a candidate.

Run: python .../tests/smoke_precision_config.py --out <json> [--compare <json>]
"""

import argparse
import json
import os
from pathlib import Path

import torch

import ttnn

os.environ.setdefault("NEMOTRON_WEIGHT_CACHE", "/home/ttuser/nemo35lightning/weight_cache")

from models.autoports.nvidia_nvidia_nemotron_3_5_lightning_30b_a3b_nvfp4.tt.generator import NemotronGenerator
from models.autoports.nvidia_nvidia_nemotron_3_5_lightning_30b_a3b_nvfp4.tt.model import open_full_model_mesh

LAYERS = [0, 1, 5]
PROMPT_LEN = 71  # deliberately non-tile/block-aligned
DECODE_STEPS = 8


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--compare", type=Path, default=None)
    args = ap.parse_args()

    mesh = open_full_model_mesh()
    try:
        gen = NemotronGenerator(mesh, max_batch_size=1, max_seq_len=8192, layer_indices=LAYERS, warmup=False)
        torch.manual_seed(0)
        prompt = torch.randint(10, 100000, (PROMPT_LEN,)).tolist()

        # Non-aligned prefill, last-position logits to host.
        toks = torch.tensor(prompt).reshape(1, -1)
        logits = gen.model.prefill_tokens(toks, page_table_dev=gen.pt_dev)  # (1,1,vocab)
        vec = logits[0, 0].float()
        assert torch.isfinite(vec).all(), "non-finite prefill logits"
        top8 = vec.topk(8)

        # Traced greedy generate (prefill again via public path + decode).
        gen.reset()
        out_toks = gen.generate(prompt, DECODE_STEPS + 1, next_input=None, enable_trace=True, stop_on_eos=False)

        result = {
            "config": os.environ.get("NEMOTRON_PRECISION_CONFIG", "<default>"),
            "prompt_len": PROMPT_LEN,
            "layers": LAYERS,
            "top8_ids": top8.indices.tolist(),
            "top8_vals": [float(v) for v in top8.values],
            "logits_l2": float(vec.norm()),
            "decode_tokens": [int(t) for t in out_toks],
            "logits_all": vec.tolist(),
        }
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(result))
        print(f"top8_ids={result['top8_ids']}")
        print(f"decode_tokens={result['decode_tokens']}")

        if args.compare:
            ref = json.loads(args.compare.read_text())
            a = torch.tensor(ref["logits_all"])
            b = vec
            pcc = float(torch.corrcoef(torch.stack([a, b]))[0, 1])
            top1_match = ref["top8_ids"][0] == result["top8_ids"][0]
            tok_match = sum(x == y for x, y in zip(ref["decode_tokens"], result["decode_tokens"]))
            print(
                f"COMPARE logit_pcc={pcc:.6f} top1_match={top1_match} decode_token_match={tok_match}/{len(result['decode_tokens'])}"
            )
        print("SMOKE_OK")
    finally:
        ttnn.close_mesh_device(mesh)
        ttnn.set_fabric_config(ttnn.FabricConfig.DISABLED)


if __name__ == "__main__":
    main()
