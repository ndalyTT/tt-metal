# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""Shared qualitative prompt suite ($qualitative-check) for the full model.

The model is chat/instruct (non-empty chat_template in the checkpoint), so
every prompt is rendered with `tokenizer.apply_chat_template(...,
add_generation_prompt=True)` — never judged from raw completions.

Two sides, run as separate processes (TT owns the device; HF is CPU-only):

  python .../tests/run_qualitative.py tt   # TT generator, greedy, traced
  python .../tests/run_qualitative.py hf   # HF dequant-export control

Artifacts under doc/full_model/qualitative/:
  qualitative_prompt_format.json  — prompt-format decision + metadata
  rendered_prompts.json           — rendered text + token ids per prompt
  tt_outputs.json / hf_outputs.json
"""

import argparse
import json
import os
import time
from pathlib import Path

import torch

os.environ.setdefault("NEMOTRON_WEIGHT_CACHE", "/home/ttuser/nemo35lightning/weight_cache")

MODEL_DIR = Path(__file__).resolve().parents[1]
OUT_DIR = Path(os.environ.get("QUAL_OUT_DIR", MODEL_DIR / "doc" / "full_model" / "qualitative"))
PROMPTS_FILE = Path("models/common/readiness_check/vllm_prompts.txt")
DEQUANT = "/home/ttuser/nemo35lightning/hf_dequant_bf16"
GEN_LEN = 128


def load_prompts():
    text = PROMPTS_FILE.read_text(encoding="utf-8")
    return [p.strip() for p in text.split("\n\n") if p.strip()]


def render(tokenizer, prompt):
    ids = tokenizer.apply_chat_template(
        [{"role": "user", "content": prompt}], add_generation_prompt=True, tokenize=True
    )
    if hasattr(ids, "keys") and "input_ids" in ids:
        ids = ids["input_ids"]
        if ids and isinstance(ids[0], (list, tuple)):
            ids = ids[0]
    text = tokenizer.apply_chat_template(
        [{"role": "user", "content": prompt}], add_generation_prompt=True, tokenize=False
    )
    return list(map(int, ids)), text


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("side", choices=["tt", "hf"])
    ap.add_argument("--gen-len", type=int, default=GEN_LEN)
    args = ap.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(DEQUANT)
    prompts = load_prompts()
    rendered = [render(tokenizer, p) for p in prompts]

    fmt = {
        "hf_model_id": "nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-NVFP4",
        "reference_checkpoint": DEQUANT + " (bf16 dequant of the NVFP4 snapshot; DEQUANT_PROVENANCE.json)",
        "tokenizer_class": type(tokenizer).__name__,
        "chat_template_present": bool(tokenizer.chat_template),
        "prompt_mode": "chat",
        "rendering": "tokenizer.apply_chat_template(add_generation_prompt=True)",
        "generation": {"strategy": "greedy", "max_new_tokens": args.gen_len},
        "prompt_source": str(PROMPTS_FILE),
    }
    (OUT_DIR / "qualitative_prompt_format.json").write_text(json.dumps(fmt, indent=1))
    (OUT_DIR / "rendered_prompts.json").write_text(
        json.dumps(
            [
                {"prompt_id": i, "prompt": p, "rendered_text": t, "token_ids": ids}
                for i, (p, (ids, t)) in enumerate(zip(prompts, rendered))
            ],
            indent=1,
        )
    )

    outputs = []
    if args.side == "hf":
        from transformers import AutoModelForCausalLM

        model = AutoModelForCausalLM.from_pretrained(DEQUANT).eval()
        for i, (ids, _) in enumerate(rendered):
            t0 = time.time()
            with torch.no_grad():
                out = model.generate(
                    torch.tensor([ids]),
                    max_new_tokens=args.gen_len,
                    do_sample=False,
                    num_beams=1,
                    pad_token_id=tokenizer.eos_token_id,
                )
            gen_ids = out[0, len(ids) :].tolist()
            outputs.append(
                {
                    "prompt_id": i,
                    "token_ids": gen_ids,
                    "text": tokenizer.decode(gen_ids, skip_special_tokens=False),
                    "seconds": round(time.time() - t0, 1),
                }
            )
            print(f"[hf {i}] {outputs[-1]['text'][:100]!r}", flush=True)
        (OUT_DIR / "hf_outputs.json").write_text(json.dumps(outputs, indent=1))
    else:
        import ttnn
        from models.autoports.nvidia_nvidia_nemotron_3_5_lightning_30b_a3b_nvfp4.tt.generator import NemotronGenerator
        from models.autoports.nvidia_nvidia_nemotron_3_5_lightning_30b_a3b_nvfp4.tt.model import open_full_model_mesh

        mesh = open_full_model_mesh()
        try:
            # 262144-token pool: qualitative prompts are <=60 tokens + 128
            # generated, so the smaller pool only speeds allocation; the 1M
            # capacity/gate builds are prefill/TF/capacity (work_log step 19).
            gen = NemotronGenerator(mesh, max_batch_size=1, max_seq_len=262144)
            for i, (ids, _) in enumerate(rendered):
                gen.reset()
                t0 = time.time()
                toks = gen.generate(ids, args.gen_len, next_input=None, enable_trace=True)
                outputs.append(
                    {
                        "prompt_id": i,
                        "token_ids": toks,
                        "text": tokenizer.decode(toks, skip_special_tokens=False),
                        "seconds": round(time.time() - t0, 1),
                        "counters": dict(gen.counters),
                    }
                )
                print(f"[tt {i}] {outputs[-1]['text'][:100]!r}", flush=True)
            (OUT_DIR / "tt_outputs.json").write_text(json.dumps(outputs, indent=1))
        finally:
            ttnn.close_mesh_device(mesh)
    print("QUALITATIVE_DONE", flush=True)


if __name__ == "__main__":
    main()
