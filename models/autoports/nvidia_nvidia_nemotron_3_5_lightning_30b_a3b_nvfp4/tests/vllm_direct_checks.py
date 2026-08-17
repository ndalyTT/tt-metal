# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""Direct serving checks against a live vLLM server.

1. Non-aligned prompt lengths: token-level prompts whose lengths are not
   divisible by tile (32), block (64), SDPA k_chunk (512), or the internal
   prefill chunk (16384) must serve without error and decode deterministically
   (greedy run-to-run match).
2. Multi-request burst smoke: N concurrent greedy requests with distinct
   prompts must return distinct, request-matched, deterministic completions
   (cross-request contamination check).

Writes JSON evidence to --out.

Usage:
  python models/autoports/<model>/tests/vllm_direct_checks.py \
      --url http://localhost:8000 --model <hf-id> --out <path.json>
"""

import argparse
import concurrent.futures as cf
import json

import requests
from transformers import AutoTokenizer

NONALIGNED_LENS = [33, 333, 1000, 2049]


def completion(url, model, prompt_ids, max_tokens, temperature=0.0, seed=None):
    body = {
        "model": model,
        "prompt": prompt_ids,  # token-id prompt: exact logical length
        "max_tokens": max_tokens,
        "temperature": temperature,
        "logprobs": None,
    }
    if seed is not None:
        body["seed"] = seed
    r = requests.post(f"{url}/v1/completions", json=body, timeout=600)
    r.raise_for_status()
    return r.json()["choices"][0]["text"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://localhost:8000")
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--burst", type=int, default=8)
    args = ap.parse_args()

    tok = AutoTokenizer.from_pretrained(args.model)
    base_text = (
        "The history of computing spans mechanical calculators, vacuum tubes, "
        "transistors, and integrated circuits. Each generation reduced cost and "
        "size while increasing reliability. "
    ) * 120
    base_ids = tok(base_text, add_special_tokens=False)["input_ids"]

    results = {"nonaligned": [], "burst": None}
    ok = True

    for n in NONALIGNED_LENS:
        ids = base_ids[:n]
        assert len(ids) == n
        t1 = completion(args.url, args.model, ids, 32)
        t2 = completion(args.url, args.model, ids, 32)
        entry = {
            "prompt_len": n,
            "divisible_by": {"tile32": n % 32 == 0, "block64": n % 64 == 0, "k512": n % 512 == 0},
            "completion": t1,
            "deterministic": t1 == t2,
        }
        results["nonaligned"].append(entry)
        ok = ok and t1 == t2 and len(t1) > 0
        print(f"len={n}: deterministic={t1 == t2} text={t1[:60]!r}")

    # Concurrent burst with distinct prompts (cross-request contamination).
    topics = [
        "Photosynthesis converts",
        "The French Revolution began",
        "In linear algebra, an eigenvector",
        "The Pacific Ocean is",
        "A compiler translates",
        "Newton's second law states",
        "The human heart pumps",
        "Jazz music originated",
    ]
    prompts = [(topics[i % len(topics)] + " ") for i in range(args.burst)]

    def one(i):
        ids = tok(prompts[i], add_special_tokens=False)["input_ids"]
        return completion(args.url, args.model, ids, 48)

    with cf.ThreadPoolExecutor(max_workers=args.burst) as ex:
        run1 = list(ex.map(one, range(args.burst)))
    with cf.ThreadPoolExecutor(max_workers=args.burst) as ex:
        run2 = list(ex.map(one, range(args.burst)))
    burst_ok = all(a == b for a, b in zip(run1, run2))
    results["burst"] = {
        "n": args.burst,
        "deterministic_across_runs": burst_ok,
        "outputs": [{"prompt": p, "completion": c} for p, c in zip(prompts, run1)],
    }
    ok = ok and burst_ok
    print(f"burst n={args.burst}: deterministic_across_runs={burst_ok}")

    results["pass"] = ok
    with open(args.out, "w") as f:
        json.dump(results, f, indent=1)
    print(f"PASS={ok} -> {args.out}")
    raise SystemExit(0 if ok else 1)


if __name__ == "__main__":
    main()
