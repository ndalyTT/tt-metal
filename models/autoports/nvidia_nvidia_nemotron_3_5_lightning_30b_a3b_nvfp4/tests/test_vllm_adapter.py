# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""Adapter-level vLLM-contract tests (no vLLM process needed).

Drives ``tt/generator_vllm.py`` exactly the way the TT vLLM plugin does —
allocate_kv_cache → two-phase warmup → prefill_forward / decode_forward with
plugin-shaped inputs — on a reduced 3-layer target (one mamba / one MoE /
one attention layer via NEMOTRON_VLLM_LAYERS) so the serving contract can be
verified quickly:

- steady device-sampled decode performs ZERO host token/pos/page-table writes;
- stale/garbage host tokens+positions on steady steps do not affect output
  (the on-device sampled token + plus_one position are authoritative);
- reset_batch steps merge device tokens for continuing rows (host may lag);
- page-table content changes are detected and pushed; unchanged tables are not;
- slot_remap moves the mamba recurrent state with the request;
- the async split (read_from_device=False / read_decode_output(async_read=True)
  / process_decode_output_host) returns the same tokens as the sync path;
- host-sampling decode returns deterministic full logits;
- penalties change output through the shared on-device Penalties1D path;
- non-block-aligned prompt lengths serve without alignment requirements.

Run: pytest models/autoports/nvidia_nvidia_nemotron_3_5_lightning_30b_a3b_nvfp4/tests/test_vllm_adapter.py -v
"""

import os
from types import SimpleNamespace

import pytest
import torch

import ttnn

os.environ.setdefault("NEMOTRON_WEIGHT_CACHE", "/home/ttuser/nemo35lightning/weight_cache")
os.environ["NEMOTRON_VLLM_LAYERS"] = "0,1,5"  # one mamba, one moe, one attention

from models.autoports.nvidia_nvidia_nemotron_3_5_lightning_30b_a3b_nvfp4.tt import hf_weights as hw
from models.autoports.nvidia_nvidia_nemotron_3_5_lightning_30b_a3b_nvfp4.tt.generator_vllm import NemotronHForCausalLM
from models.autoports.nvidia_nvidia_nemotron_3_5_lightning_30b_a3b_nvfp4.tt.model import open_full_model_mesh

B = 4
MAX_LEN = 32768
NUM_BLOCKS = MAX_LEN // 64 + B  # worker heuristic: pool + block_size*max_batch
WIDTH = MAX_LEN // 64  # max_num_blocks_per_req


def _real_prompt(n=32):
    from pathlib import Path

    from models.common.readiness_check.schema import load_reference

    ref = load_reference(Path(__file__).resolve().parents[1] / "readiness_aime24_chat.refpt")
    return ref.entries[0].prompt_tokens[0][:n].tolist()


def _sp(rows):
    """Plugin-shaped TTSamplingParams stand-in (per-row lists, padded to B)."""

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


def _pt_for(slots_blocks):
    """(B, WIDTH) page table; slots_blocks: dict row -> list of physical blocks."""
    pt = torch.zeros(B, WIDTH, dtype=torch.int32)
    for row, blocks in slots_blocks.items():
        pt[row, : len(blocks)] = torch.tensor(blocks, dtype=torch.int32)
    return pt


@pytest.fixture(scope="module")
def mesh():
    m = open_full_model_mesh()
    yield m
    ttnn.close_mesh_device(m)
    ttnn.set_fabric_config(ttnn.FabricConfig.DISABLED)


@pytest.fixture(scope="module")
def adapter(mesh):
    ad = NemotronHForCausalLM.initialize_vllm_model(
        hf_config=hw.load_hf_config(),
        mesh_device=mesh,
        max_batch_size=B,
        max_seq_len=MAX_LEN,
    )
    kv = ad.allocate_kv_cache((NUM_BLOCKS, 1, 64, 128), torch.bfloat16, 6)
    # Two-phase warmup, plugin order: compile everything, then capture traces.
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


def _prefill_one(ad, prompt, row, slot, pt, sampling=GREEDY):
    toks = torch.tensor(prompt, dtype=torch.long).reshape(1, -1)
    out = ad.prefill_forward(
        tokens=toks,
        page_table=pt[row : row + 1],
        kv_cache=ad._test_kv,
        enable_trace=True,
        prompt_lens=[len(prompt)],
        start_pos=torch.zeros(1, dtype=torch.int32),
        sampling_params=sampling,
        empty_slots=[slot],
    )
    return int(out[0])


def _decode(ad, tokens, pos, pt, *, reset=False, sampling=GREEDY, remap=None, prompt_tokens=None, output_tokens=None):
    out = ad.decode_forward(
        tokens=torch.tensor(tokens, dtype=torch.int32).reshape(B, 1),
        start_pos=torch.tensor(pos, dtype=torch.int32),
        page_table=pt,
        kv_cache=ad._test_kv,
        enable_trace=True,
        read_from_device=True,
        sampling_params=sampling,
        reset_batch=reset,
        slot_remap=remap,
        prompt_tokens=prompt_tokens,
        output_tokens=output_tokens,
    )
    return out


def _run_greedy(ad, prompt, blocks, n_steps, *, garbage_steady=False, reset_every_step=False):
    """Prefill into row/slot 0 and greedy-decode n_steps, returning tokens."""
    pt = _pt_for({0: blocks})
    t0 = _prefill_one(ad, prompt, 0, 0, pt)
    seq = [t0]
    cur = t0
    pos = len(prompt)
    for i in range(n_steps):
        reset = reset_every_step or i == 0
        if reset:
            toks = [cur, 0, 0, 0]
            ps = [pos, -1, -1, -1]
        elif garbage_steady:
            toks = [11111, 22222, 33333, 44444]
            ps = [777, 777, 777, 777]
        else:
            toks = [cur, 0, 0, 0]
            ps = [pos, -1, -1, -1]
        out = _decode(ad, toks, ps, pt, reset=reset)
        cur = int(out[0])
        seq.append(cur)
        pos += 1
    return seq


PROMPT = _real_prompt(64)
BLK_A = list(range(8, 8 + 16))
BLK_B = list(range(40, 40 + 16))
BLK_C = list(range(80, 80 + 16))


def test_steady_greedy_zero_host_writes_and_stale_input_immunity(adapter):
    ad = adapter
    ref = _run_greedy(ad, PROMPT, BLK_A, 10)

    # Same request again; steady steps get GARBAGE host tokens/positions
    # (reset_batch=False) — the device token/position must be authoritative.
    c0 = dict(ad.gen.counters)
    stale = _run_greedy(ad, PROMPT, BLK_A, 10, garbage_steady=True)
    c1 = dict(ad.gen.counters)
    assert stale == ref, f"stale host inputs changed the output: {stale} vs {ref}"

    # Steady-state accounting: exactly 1 sync step (the post-prefill reset);
    # the 9 steady steps did zero token/pos/page-table host writes.
    assert c1["token_host_writes"] - c0["token_host_writes"] <= 2, (c0, c1)  # prompt write + reset write
    assert c1["pos_host_writes"] - c0["pos_host_writes"] == 1, (c0, c1)
    assert c1["seed_host_writes"] == c0["seed_host_writes"], "greedy decode must not write seeds"
    assert c1["logit_readbacks"] == c0["logit_readbacks"], "device-sampled decode must not read logits"

    # reset_batch=True on every step with correct host values (merge path)
    # must reproduce the same sequence.
    merged = _run_greedy(ad, PROMPT, BLK_A, 10, reset_every_step=True)
    assert merged == ref, f"per-step reset merge diverged: {merged} vs {ref}"


def test_page_table_change_detection(adapter):
    ad = adapter
    pt = _pt_for({0: BLK_A})
    t0 = _prefill_one(ad, PROMPT, 0, 0, pt)
    _decode(ad, [t0, 0, 0, 0], [len(PROMPT), -1, -1, -1], pt, reset=True)
    c0 = dict(ad.gen.counters)
    # Unchanged table across 3 steady steps -> zero page-table writes.
    for _ in range(3):
        _decode(ad, [t0, 0, 0, 0], [777] * 4, pt)
    c1 = dict(ad.gen.counters)
    assert c1["page_table_host_writes"] == c0["page_table_host_writes"], "unchanged page table must not be re-pushed"
    # Append a block for row 0 (scheduler grows the request) -> exactly one push.
    pt2 = pt.clone()
    pt2[0, 16] = 200
    _decode(ad, [t0, 0, 0, 0], [777] * 4, pt2)
    c2 = dict(ad.gen.counters)
    assert c2["page_table_host_writes"] == c1["page_table_host_writes"] + 1, "changed page table must be pushed once"


def test_slot_remap_moves_recurrent_state(adapter):
    ad = adapter
    p1 = _real_prompt(48)
    p2 = list(reversed(_real_prompt(48)))

    # Control: both requests decode 6 steps in their original rows.
    pt = _pt_for({0: BLK_A, 1: BLK_B})
    tA = _prefill_one(ad, p1, 0, 0, pt)
    tB = _prefill_one(ad, p2, 1, 1, pt)
    toks, ps = [tA, tB, 0, 0], [len(p1), len(p2), -1, -1]
    seqB_ctrl = []
    cur = list(toks)
    pos = list(ps)
    for i in range(6):
        out = _decode(ad, cur, pos, pt, reset=(i == 0))
        cur[0], cur[1] = int(out[0]), int(out[1])
        pos[0] += 1
        pos[1] += 1
        seqB_ctrl.append(cur[1])

    # Scenario: after 3 steps, request A finishes; B condenses to row 0 with
    # slot_remap=[1,0,2,3]. Its continuation must match the control.
    tA = _prefill_one(ad, p1, 0, 0, pt)
    tB = _prefill_one(ad, p2, 1, 1, pt)
    cur = [tA, tB, 0, 0]
    pos = [len(p1), len(p2), -1, -1]
    seqB = []
    for i in range(3):
        out = _decode(ad, cur, pos, pt, reset=(i == 0))
        cur[0], cur[1] = int(out[0]), int(out[1])
        pos[0] += 1
        pos[1] += 1
        seqB.append(cur[1])
    pt_moved = _pt_for({0: BLK_B})  # B's blocks now on row 0
    cur2 = [cur[1], 0, 0, 0]
    pos2 = [pos[1], -1, -1, -1]
    for i in range(3):
        # The plugin sends slot_remap exactly once (it commits the move).
        remap = torch.tensor([1, 0, 2, 3]) if i == 0 else None
        out = _decode(ad, cur2, pos2, pt_moved, reset=(i == 0), remap=remap)
        cur2[0] = int(out[0])
        pos2[0] += 1
        seqB.append(cur2[0])
    assert seqB == seqB_ctrl, f"slot-remap continuation diverged: {seqB} vs {seqB_ctrl}"
    assert ad.gen.counters["state_slot_remaps"] >= 1


def test_async_split_matches_sync(adapter):
    ad = adapter
    pt = _pt_for({0: BLK_A})
    t0 = _prefill_one(ad, PROMPT, 0, 0, pt)
    _decode(ad, [t0, 0, 0, 0], [len(PROMPT), -1, -1, -1], pt, reset=True)
    # Async split: submit, deferred read, host format.
    dev = ad.decode_forward(
        tokens=torch.tensor([[t0], [0], [0], [0]], dtype=torch.int32),
        start_pos=torch.tensor([len(PROMPT) + 1, -1, -1, -1], dtype=torch.int32),
        page_table=pt,
        kv_cache=ad._test_kv,
        enable_trace=True,
        read_from_device=False,
        sampling_params=GREEDY,
        reset_batch=False,
    )
    host, events = ad.read_decode_output(dev, async_read=True)
    for ev in events:
        ttnn.event_synchronize(ev)
    tok_async = ad.process_decode_output_host(host, is_tokens=True)
    assert tok_async.shape[0] == B
    # Determinism: replaying the same two steps synchronously gives the same token.
    t0b = _prefill_one(ad, PROMPT, 0, 0, pt)
    assert t0b == t0
    o1 = _decode(ad, [t0, 0, 0, 0], [len(PROMPT), -1, -1, -1], pt, reset=True)
    o2 = _decode(ad, [int(o1[0]), 0, 0, 0], [len(PROMPT) + 1, -1, -1, -1], pt)
    assert int(tok_async[0]) == int(o2[0]), "async split token != sync token"


def test_host_sampling_mode_logits_deterministic(adapter):
    ad = adapter
    pt = _pt_for({0: BLK_A})

    def run():
        toks = torch.tensor(PROMPT, dtype=torch.long).reshape(1, -1)
        logits_pf = ad.prefill_forward(
            tokens=toks,
            page_table=pt[:1],
            kv_cache=ad._test_kv,
            enable_trace=True,
            prompt_lens=[len(PROMPT)],
            start_pos=torch.zeros(1, dtype=torch.int32),
            sampling_params=None,
            empty_slots=[0],
        )
        nxt = int(torch.argmax(logits_pf[0, 0]).item())
        logits_dec = _decode(ad, [nxt, 0, 0, 0], [len(PROMPT), -1, -1, -1], pt, reset=True, sampling=None)
        return logits_pf, logits_dec

    pf1, dec1 = run()
    pf2, dec2 = run()
    assert pf1.shape == (1, 1, ad.model.vocab) and dec1.shape == (B, 1, ad.model.vocab)
    assert torch.isfinite(pf1).all() and torch.isfinite(dec1).all()
    assert torch.equal(pf1, pf2), "host-sampling prefill logits must be run-to-run deterministic"
    assert torch.equal(dec1[0], dec2[0]), "host-sampling decode logits (active row) must be run-to-run deterministic"


def test_penalties_change_output(adapter):
    ad = adapter
    # Rows 2 (no penalty) and 3 (strongly negative presence penalty) get
    # identical prompts (both eager-prefilled). The negative penalty BOOSTS
    # previously generated tokens, forcing the penalized row's argmax into
    # its output history — a mechanical proof penalties reach the logits.
    base = _real_prompt(8)
    prompt = (base * 8)[:48]
    pt = _pt_for({2: BLK_A, 3: BLK_B})
    sp = _sp([{}, {}, {}, {"presence_penalty": -20.0}])
    t0 = _prefill_one(ad, prompt, 2, 2, pt, sampling=GREEDY)
    t1 = _prefill_one(ad, prompt, 3, 3, pt, sampling=GREEDY)
    assert t0 == t1, "identical prompts must prefill to identical greedy tokens"
    cur = [0, 0, t0, t1]
    pos = [-1, -1, len(prompt), len(prompt)]
    seq0, seq1 = [t0], [t1]
    prompt_pad = torch.full((B, len(prompt)), -1, dtype=torch.int64)
    prompt_pad[2, :] = torch.tensor(prompt)
    prompt_pad[3, :] = torch.tensor(prompt)
    out_hist = torch.full((B, 16), -1, dtype=torch.int64)
    out_hist[2, 0] = t0
    out_hist[3, 0] = t1
    n_out = 1
    c0 = ad.gen.counters["penalized_steps"]
    for i in range(8):
        out = _decode(
            ad, cur, pos, pt, reset=(i == 0), sampling=sp, prompt_tokens=prompt_pad, output_tokens=out_hist[:, :n_out]
        )
        cur[2], cur[3] = int(out[2]), int(out[3])
        pos[2] += 1
        pos[3] += 1
        seq0.append(cur[2])
        seq1.append(cur[3])
        out_hist[2, n_out] = cur[2]
        out_hist[3, n_out] = cur[3]
        n_out += 1
    assert ad.gen.counters["penalized_steps"] - c0 == 8
    assert seq0 != seq1, f"presence penalty must change the greedy output: {seq0} vs {seq1}"
    # presence=-20 boosts previously generated tokens by +20: every token
    # after the first must come from the row's output history (mechanical
    # proof the mask+penalty actually reached the logits).
    for i in range(1, len(seq1)):
        assert seq1[i] in seq1[:i], f"penalized row step {i} ({seq1[i]}) not in history {seq1[:i]}"


def test_nonaligned_prompt_lengths(adapter):
    ad = adapter
    prompt = _real_prompt(64) * 6
    for n in (37, 333):
        p = prompt[:n]
        pt = _pt_for({2: BLK_C})
        # slot 2 -> eager prefill path (traced prefill is slot-0-only)
        toks = torch.tensor(p, dtype=torch.long).reshape(1, -1)
        run = []
        for _ in range(2):
            out = ad.prefill_forward(
                tokens=toks,
                page_table=pt[2:3],
                kv_cache=ad._test_kv,
                enable_trace=True,
                prompt_lens=[n],
                start_pos=torch.zeros(1, dtype=torch.int32),
                sampling_params=GREEDY,
                empty_slots=[2],
            )
            t0 = int(out[0])
            seq = [t0]
            cur = [0, 0, t0, 0]
            pos = [-1, -1, n, -1]
            for i in range(3):
                o = _decode(ad, cur, pos, pt, reset=(i == 0))
                cur[2] = int(o[2])
                pos[2] += 1
                seq.append(cur[2])
            run.append(seq)
        assert run[0] == run[1], f"non-aligned length {n} not deterministic: {run}"
