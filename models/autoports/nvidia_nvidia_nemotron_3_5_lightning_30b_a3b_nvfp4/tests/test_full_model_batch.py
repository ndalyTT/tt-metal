# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""Batch-dimension coverage for the full model / generator.

Batch 1 is the primary latency target; these tests prove the batch contract:
  - equal-length batched single-call prefill agrees with sequential per-user
    prefill (same weights, same caches, same last-position logits ranking);
  - mixed-length prompts in fixed slots decode independently: permuting
    which slot holds which prompt permutes the outputs identically
    (slot-invariance — catches cross-slot leakage in cache/page-table/
    position handling and output formatting);
  - repeated batched decode is deterministic;
  - batch-32 smoke via the same low-level API.

Run: pytest -svv .../tests/test_full_model_batch.py           (B=4 module)
     pytest -svv .../tests/test_full_model_batch.py -k b32    (B=32, slow)
"""

import os

import pytest
import torch

import ttnn

os.environ.setdefault("NEMOTRON_WEIGHT_CACHE", "/home/ttuser/nemo35lightning/weight_cache")

from models.autoports.nvidia_nvidia_nemotron_3_5_lightning_30b_a3b_nvfp4.tt.generator import NemotronGenerator
from models.autoports.nvidia_nvidia_nemotron_3_5_lightning_30b_a3b_nvfp4.tt.model import open_full_model_mesh

B = 4
PROMPTS = {
    0: [(11 * i + 3) % 90000 + 10 for i in range(64)],
    1: [(13 * i + 5) % 90000 + 10 for i in range(37)],  # non-aligned length
    2: [(17 * i + 7) % 90000 + 10 for i in range(64)],
    3: [(19 * i + 9) % 90000 + 10 for i in range(129)],  # crosses a tile boundary
}


@pytest.fixture(scope="module")
def mesh():
    m = open_full_model_mesh()
    yield m
    ttnn.close_mesh_device(m)
    ttnn.set_fabric_config(ttnn.FabricConfig.DISABLED)


@pytest.fixture(scope="module")
def gen(mesh):
    g = NemotronGenerator(mesh, max_batch_size=B, max_seq_len=32768)
    yield g
    g.teardown()


def _decode_greedy_steps(gen, lens, steps, first_tokens):
    """Serving-style stepping through the low-level API: caller owns positions."""
    tokens = torch.tensor(first_tokens).reshape(B, 1)
    pos = torch.tensor(lens, dtype=torch.int32)
    outs = []
    for _ in range(steps):
        logits = gen.decode_forward(tokens, pos, kv_cache=None)
        nxt = logits.argmax(dim=-1)
        outs.append([int(x) for x in nxt])
        tokens = nxt.reshape(B, 1)
        pos = pos + 1
    return outs


def _run_mixed(gen, slot_assignment, steps=6):
    """Prefill all four prompts into the given slots and greedy-decode."""
    gen.reset()
    lens = [0] * B
    first = [0] * B
    for slot, pid in enumerate(slot_assignment):
        prompt = PROMPTS[pid]
        lens[slot] = len(prompt)
        out = gen.prefill_forward(torch.tensor([prompt]), prompt_lens=[len(prompt)], user_ids=[slot])
        first[slot] = int(out[0, 0].argmax().item())
    steps_out = _decode_greedy_steps(gen, lens, steps, first)
    # per-prompt sequences: first token + decode steps
    return {pid: [first[slot]] + [s[slot] for s in steps_out] for slot, pid in enumerate(slot_assignment)}


def test_batched_prefill_matches_sequential(gen):
    prompt = PROMPTS[0]
    toks = torch.tensor([prompt, PROMPTS[2][: len(prompt)]])
    gen.reset()
    batched = gen.prefill_forward(toks, prompt_lens=[len(prompt)] * 2, user_ids=[0, 1])
    gen.reset()
    seq0 = gen.prefill_forward(toks[0:1], prompt_lens=[len(prompt)], user_ids=[0])
    seq1 = gen.prefill_forward(toks[1:2], prompt_lens=[len(prompt)], user_ids=[1])
    for b, seq in ((0, seq0), (1, seq1)):
        bt = batched[b, 0]
        st = seq[0, 0]
        assert int(bt.argmax()) == int(st.argmax()), f"user {b}: batched vs sequential argmax differ"
        top5_b = set(bt.topk(5).indices.tolist())
        top5_s = set(st.topk(5).indices.tolist())
        assert len(top5_b & top5_s) >= 4, f"user {b}: batched vs sequential top5 diverged: {top5_b} vs {top5_s}"


def test_mixed_length_slot_invariance(gen):
    a = _run_mixed(gen, [0, 1, 2, 3])
    b = _run_mixed(gen, [3, 2, 1, 0])
    for pid in range(4):
        assert a[pid] == b[pid], f"prompt {pid} output depends on its slot: {a[pid]} vs {b[pid]}"


def test_batched_decode_deterministic(gen):
    a = _run_mixed(gen, [0, 1, 2, 3])
    b = _run_mixed(gen, [0, 1, 2, 3])
    assert a == b


@pytest.mark.b32
def test_b32_smoke(mesh):
    g = NemotronGenerator(mesh, max_batch_size=32, max_seq_len=32768)
    try:
        torch.manual_seed(0)
        prompt = torch.randint(10, 90000, (32, 128), dtype=torch.long)
        out = g.prefill_forward(prompt, prompt_lens=[128] * 32, user_ids=list(range(32)))
        assert out.shape[0] == 32
        first = [int(out[i, 0].argmax()) for i in range(32)]
        tokens = torch.tensor(first).reshape(32, 1)
        pos = torch.full((32,), 128, dtype=torch.int32)
        seqs = [[t] for t in first]
        for _ in range(8):
            logits = g.decode_forward(tokens, pos, kv_cache=None)
            assert torch.isfinite(logits).all(), "non-finite logits in batch-32 decode"
            nxt = logits.argmax(dim=-1)
            for i in range(32):
                seqs[i].append(int(nxt[i]))
            tokens = nxt.reshape(32, 1)
            pos = pos + 1
        # deterministic rerun of the decode window
        g.reset()
        g.prefill_forward(prompt, prompt_lens=[128] * 32, user_ids=list(range(32)))
        tokens = torch.tensor(first).reshape(32, 1)
        pos = torch.full((32,), 128, dtype=torch.int32)
        for step in range(3):
            logits = g.decode_forward(tokens, pos, kv_cache=None)
            nxt = logits.argmax(dim=-1)
            for i in range(32):
                assert int(nxt[i]) == seqs[i][step + 1], f"batch-32 rerun diverged at user {i} step {step}"
            tokens = nxt.reshape(32, 1)
            pos = pos + 1
    finally:
        g.teardown()
