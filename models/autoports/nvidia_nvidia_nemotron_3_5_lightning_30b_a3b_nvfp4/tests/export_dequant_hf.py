# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""Export a plain-bf16 dequantized HF checkpoint of the NVFP4 snapshot.

The readiness harness (generate.py / run_autoregressive.py) loads the HF
reference with a vanilla ``AutoModelForCausalLM.from_pretrained``; the NVFP4
modelopt checkpoint is not loadable that way on CPU. This script rebuilds the
model from the audited manual dequantizer (``tt/hf_weights.py`` — validated by
``tests/cpu_generation_smoke.py`` coherent generation) and saves a standard
bf16 checkpoint plus tokenizer/chat-template assets.

Run: python models/autoports/<model>/tests/export_dequant_hf.py --out <dir>
"""

import argparse
import json
import os
import shutil
import time

import torch
from transformers import AutoTokenizer
from transformers.models.nemotron_h.modeling_nemotron_h import NemotronHForCausalLM

from models.autoports.nvidia_nvidia_nemotron_3_5_lightning_30b_a3b_nvfp4.tt import hf_weights as hw


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    snap = hw.snapshot_dir()
    cfg = hw.load_hf_config()
    reader = hw._ShardReader()

    t0 = time.time()
    with torch.device("meta"):
        model = NemotronHForCausalLM(cfg)
    model = model.to_empty(device="cpu").to(torch.bfloat16).eval()

    sd = {
        "model.embeddings.weight": reader.get("backbone.embeddings.weight"),
        "model.norm_f.weight": reader.get("backbone.norm_f.weight"),
        "lm_head.weight": hw._dequant_linear(reader, "lm_head").to(torch.bfloat16),
    }
    for lyr in range(cfg.num_hidden_layers):
        block_sd = hw.load_block_state_dict(lyr, reader=reader, config=cfg)
        for k, v in block_sd.items():
            sd[f"model.layers.{lyr}.{k}"] = v
        if lyr % 10 == 0:
            print(f"  layer {lyr} loaded ({time.time() - t0:.0f}s)", flush=True)
    missing, unexpected = model.load_state_dict(sd, strict=False, assign=True)
    assert not unexpected, unexpected[:5]
    assert not missing, missing[:5]
    del sd
    print(f"weights loaded in {time.time() - t0:.0f}s", flush=True)

    os.makedirs(args.out, exist_ok=True)
    # Strip the quantization block so from_pretrained treats it as plain bf16.
    model.config.quantization_config = None
    if hasattr(model.config, "_pre_quantization_dtype"):
        del model.config._pre_quantization_dtype
    model.config.dtype = "bfloat16"
    model.save_pretrained(args.out, safe_serialization=True)
    # save_pretrained may re-serialize quantization_config: None; scrub it.
    cfg_path = os.path.join(args.out, "config.json")
    with open(cfg_path) as f:
        cfg_json = json.load(f)
    cfg_json.pop("quantization_config", None)
    with open(cfg_path, "w") as f:
        json.dump(cfg_json, f, indent=1)

    tok = AutoTokenizer.from_pretrained(snap)
    tok.save_pretrained(args.out)
    for extra in ("chat_template.jinja", "generation_config.json"):
        src = os.path.join(snap, extra)
        if os.path.exists(src):
            shutil.copy(src, os.path.join(args.out, extra))
    with open(os.path.join(args.out, "DEQUANT_PROVENANCE.json"), "w") as f:
        json.dump(
            {
                "source_snapshot": snap,
                "hf_model_id": hw.HF_MODEL_ID,
                "dequantizer": "models/autoports/nvidia_nvidia_nemotron_3_5_lightning_30b_a3b_nvfp4/tt/hf_weights.py",
                "validated_by": "tests/cpu_generation_smoke.py (doc/functional_decoder/cpu_generation_smoke.log)",
                "dtype": "bfloat16",
            },
            f,
            indent=1,
        )
    print(f"exported to {args.out} in {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
