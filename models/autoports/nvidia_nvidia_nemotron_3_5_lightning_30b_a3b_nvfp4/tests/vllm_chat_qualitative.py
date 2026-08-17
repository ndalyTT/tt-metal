# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""Chat-format qualitative pass against a live vLLM server.

The checkpoint declares a chat template, so per $qualitative-check the serving
quality verdict must come from chat-formatted requests (/v1/chat/completions),
judged against the existing HF chat controls from the datatype-sweep stage
(same prompt suite, same rendering). The readiness runner's raw-completions
qualitative stage remains as labeled continuation stress coverage.

Writes greedy + sampled chat outputs and prompt-format metadata.
"""

import argparse
import json
from pathlib import Path

import requests

PROMPTS_FILE = Path("models/common/readiness_check/vllm_prompts.txt")


def chat(url, model, prompt, temperature, top_p=None, max_tokens=128, seed=None):
    body = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": temperature,
    }
    if top_p is not None:
        body["top_p"] = top_p
    if seed is not None:
        body["seed"] = seed
    r = requests.post(f"{url}/v1/chat/completions", json=body, timeout=900)
    r.raise_for_status()
    return r.json()["choices"][0]["message"]["content"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://localhost:8000")
    ap.add_argument("--model", required=True)
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    prompts = [p.strip() for p in PROMPTS_FILE.read_text().split("\n\n") if p.strip()]

    results = []
    for i, p in enumerate(prompts, 1):
        greedy = chat(args.url, args.model, p, temperature=0.0)
        sampled = chat(args.url, args.model, p, temperature=0.7, top_p=0.9, seed=1234)
        results.append({"prompt": p, "greedy_completion": greedy, "sampled_completion": sampled})
        print(f"[{i}/{len(prompts)}] greedy: {greedy[:70]!r}")
        print(f"          sampled: {sampled[:70]!r}")

    (out_dir / "vllm_chat_qualitative_outputs.json").write_text(json.dumps(results, indent=2))
    (out_dir / "qualitative_prompt_format.json").write_text(
        json.dumps(
            {
                "hf_model_id": args.model,
                "chat_template_present": True,
                "prompt_mode": "chat",
                "rendering": "/v1/chat/completions (server-side apply_chat_template, add_generation_prompt=True)",
                "generation": {
                    "greedy": {"temperature": 0.0, "max_new_tokens": 128},
                    "sampled": {"temperature": 0.7, "top_p": 0.9, "seed": 1234, "max_new_tokens": 128},
                },
                "prompt_source": str(PROMPTS_FILE),
                "hf_control": "doc/datatype_sweep/qualitative/hf_outputs.json (same suite, chat-rendered, greedy 128)",
            },
            indent=2,
        )
    )
    print(f"saved to {out_dir}")


if __name__ == "__main__":
    main()
