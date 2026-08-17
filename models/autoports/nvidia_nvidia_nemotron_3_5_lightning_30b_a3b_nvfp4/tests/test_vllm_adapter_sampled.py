# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""Multi-row SAMPLED decode through the adapter (reduced 3-layer target).

Serving evidence: concurrent requests with top_k > 1 emit junk on all rows
but one, while greedy concurrent decode is correct and the Sampling1D
sampler is correct in isolation (repro_sampling_multirow.py, eager+traced,
clean/junk/small-seed variants all pass). This test reproduces the serving
flow at the adapter level with REAL model logits: near-greedy sampling
(k=2, temperature 0.01 -> top-1 prob ~ 1) must produce the same tokens as
greedy for every row.
"""

import os
from types import SimpleNamespace

import pytest
import torch

import ttnn

os.environ.setdefault("NEMOTRON_WEIGHT_CACHE", "/home/ttuser/nemo35lightning/weight_cache")
os.environ["NEMOTRON_VLLM_LAYERS"] = "0,1,5"

from models.autoports.nvidia_nvidia_nemotron_3_5_lightning_30b_a3b_nvfp4.tt import hf_weights as hw
from models.autoports.nvidia_nvidia_nemotron_3_5_lightning_30b_a3b_nvfp4.tt.generator_vllm import NemotronHForCausalLM
from models.autoports.nvidia_nvidia_nemotron_3_5_lightning_30b_a3b_nvfp4.tt.model import open_full_model_mesh

B = 4
MAX_LEN = 32768
NUM_BLOCKS = MAX_LEN // 64 + B
WIDTH = MAX_LEN // 64


def _real_prompt(n=32):
    from pathlib import Path

    from models.common.readiness_check.schema import load_reference

    ref = load_reference(Path(__file__).resolve().parents[1] / "readiness_aime24_chat.refpt")
    return ref.entries[0].prompt_tokens[0][:n].tolist()


def _sp(rows):
    def col(name, default):
        vals = [r.get(name, default) for r in rows]
        return vals + [default] * (B - len(vals))

    return SimpleNamespace(
        temperature=col("temperature", 0.0),
        top_k=col("top_k", 1),
        top_p=col("top_p", 1.0),
        seed=col("seed", None),
        presence_penalty=col("presence_penalty", 0.0),
        frequency_penalty=col("frequency_penalty", 0.0),
        repetition_penalty=col("repetition_penalty", 1.0),
        num_logprobs=None,
        enable_log_probs=[False] * B,
    )


GREEDY = _sp([{} for _ in range(B)])
NEARGREEDY = _sp([{"temperature": 0.01, "top_k": 2, "seed": 42} for _ in range(B)])


@pytest.fixture(scope="module")
def adapter():
    mesh = open_full_model_mesh()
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
    yield ad
    ttnn.close_mesh_device(mesh)
    ttnn.set_fabric_config(ttnn.FabricConfig.DISABLED)


def _run_batch(ad, prompts, sampling, n_steps):
    """Prefill len(prompts) rows (row i = slot i) and decode n_steps together."""
    n = len(prompts)
    pt = torch.zeros(B, WIDTH, dtype=torch.int32)
    for r in range(n):
        pt[r, :16] = torch.arange(8 + 24 * r, 8 + 24 * r + 16, dtype=torch.int32)
    cur = [0] * B
    pos = [-1] * B
    for r in range(n):
        toks = torch.tensor(prompts[r], dtype=torch.long).reshape(1, -1)
        out = ad.prefill_forward(
            tokens=toks,
            page_table=pt[r : r + 1],
            kv_cache=ad._test_kv,
            enable_trace=True,
            prompt_lens=[len(prompts[r])],
            start_pos=torch.zeros(1, dtype=torch.int32),
            sampling_params=sampling,
            empty_slots=[r],
        )
        cur[r] = int(out[0])
        pos[r] = len(prompts[r])
    seqs = [[cur[r]] for r in range(n)]
    for i in range(n_steps):
        out = ad.decode_forward(
            tokens=torch.tensor(cur, dtype=torch.int32).reshape(B, 1),
            start_pos=torch.tensor(pos, dtype=torch.int32),
            page_table=pt,
            kv_cache=ad._test_kv,
            enable_trace=True,
            read_from_device=True,
            sampling_params=sampling,
            reset_batch=(i == 0),
        )
        for r in range(n):
            cur[r] = int(out[r])
            pos[r] += 1
            seqs[r].append(cur[r])
    return seqs


def test_multirow_neargreedy_matches_greedy(adapter):
    ad = adapter
    prompts = [_real_prompt(48), list(reversed(_real_prompt(48))), _real_prompt(40), _real_prompt(56)]
    greedy = _run_batch(ad, prompts, GREEDY, 8)
    sampled = _run_batch(ad, prompts, NEARGREEDY, 8)
    for r in range(len(prompts)):
        assert sampled[r] == greedy[r], (
            f"row {r}: near-greedy (k=2, temp=0.01) diverged from greedy:\n"
            f"greedy : {greedy[r]}\nsampled: {sampled[r]}"
        )


def test_mixed_penalty_greedy_rows_deterministic(adapter):
    """Serving suite flags mixed penalty/greedy batches; verify at the adapter
    level that greedy no-penalty rows in a penalized batch are deterministic
    across rows and runs (temp=0 everywhere, presence on odd rows)."""
    ad = adapter
    prompt = _real_prompt(24)
    sp = _sp([{}, {"presence_penalty": 1.5}, {}, {"presence_penalty": 1.5}])

    def run():
        pt = torch.zeros(B, WIDTH, dtype=torch.int32)
        for r in range(4):
            pt[r, :8] = torch.arange(8 + 8 * r, 16 + 8 * r, dtype=torch.int32)
        cur, pos = [0] * B, [-1] * B
        prompt_pad = torch.full((B, len(prompt)), -1, dtype=torch.int64)
        for r in range(4):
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
            prompt_pad[r, :] = torch.tensor(prompt)
        seqs = [[cur[r]] for r in range(4)]
        out_hist = torch.full((B, 64), -1, dtype=torch.int64)
        for r in range(4):
            out_hist[r, 0] = cur[r]
        n_out = 1
        for i in range(30):
            out = ad.decode_forward(
                tokens=torch.tensor(cur, dtype=torch.int32).reshape(B, 1),
                start_pos=torch.tensor(pos, dtype=torch.int32),
                page_table=pt,
                kv_cache=ad._test_kv,
                enable_trace=True,
                read_from_device=True,
                sampling_params=sp,
                reset_batch=(i == 0),
                prompt_tokens=prompt_pad,
                output_tokens=out_hist[:, :n_out],
            )
            for r in range(4):
                cur[r] = int(out[r])
                pos[r] += 1
                seqs[r].append(cur[r])
                out_hist[r, n_out] = cur[r]
            n_out += 1
        return seqs

    s1 = run()
    s2 = run()
    assert s1[0] == s1[2], f"greedy no-penalty rows in one batch must match: {s1[0]} vs {s1[2]}"
    assert s1[1] == s1[3], f"penalized rows with equal params must match: {s1[1]} vs {s1[3]}"
    for r in range(4):
        assert s1[r] == s2[r], f"row {r} not reproducible across runs (temp=0): {s1[r]} vs {s2[r]}"
