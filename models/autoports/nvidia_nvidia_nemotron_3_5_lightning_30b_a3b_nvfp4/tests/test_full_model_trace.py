# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""Split-sampling trace-contract tests for the full 52-layer model.

Proves (on the real delivered path, not a reduced probe):
  - two decode replays with different token/position values consume the
    refreshed persistent trace inputs and produce different outputs;
  - the sampled token from step N is the token input for step N+1 with no
    host reconstruction (free-run greedy == host-sampling control, and the
    persistent token buffer holds exactly the sampled token after each
    replay);
  - current position advances on device (ttnn.plus_one) — no host position
    refresh in the loop;
  - unchanged page table: zero per-token page-table copies; changed page
    table: one refresh, correct decode over permuted physical blocks;
  - greedy -> sampled -> greedy parameter switches reuse the same traces
    (params are persistent tensor inputs) and greedy stays deterministic;
  - repeated identical greedy runs are token-identical;
  - non-aligned prompt lengths through the public generate path.

Run: pytest -svv .../tests/test_full_model_trace.py
(builds the full 52-layer model once per session; ~10 min total)
"""

import os

import pytest
import torch

import ttnn

os.environ.setdefault("NEMOTRON_WEIGHT_CACHE", "/home/ttuser/nemo35lightning/weight_cache")

from models.autoports.nvidia_nvidia_nemotron_3_5_lightning_30b_a3b_nvfp4.tt.generator import NemotronGenerator
from models.autoports.nvidia_nvidia_nemotron_3_5_lightning_30b_a3b_nvfp4.tt.model import open_full_model_mesh


def _real_prompt(n=32):
    """Real chat-text tokens (sharp logits). Arbitrary-id prompts produce
    near-flat logits where ttnn.topk and host argmax legitimately break ties
    differently, which is not a feedback bug."""
    from pathlib import Path

    from models.common.readiness_check.schema import load_reference

    ref = load_reference(Path(__file__).resolve().parents[1] / "readiness_aime24_chat.refpt")
    return ref.entries[0].prompt_tokens[0][:n].tolist()


PROMPT = _real_prompt(32)
NONALIGNED_PROMPTS = [37, 333, 511]  # non-tile / non-block / near-page-boundary


@pytest.fixture(scope="module")
def mesh():
    m = open_full_model_mesh()
    yield m
    ttnn.close_mesh_device(m)
    ttnn.set_fabric_config(ttnn.FabricConfig.DISABLED)


@pytest.fixture(scope="module")
def gen(mesh):
    g = NemotronGenerator(mesh, max_batch_size=1, max_seq_len=65536)
    # Warm-up: compiles prefill and captures the decode + sampling traces so
    # every test below exercises the steady-state traced path.
    g.generate(PROMPT, 2, next_input=None, enable_trace=True, stop_on_eos=False)
    g.reset()
    yield g
    g.teardown()


def _read_dev(t):
    return ttnn.to_torch(ttnn.get_device_tensors(t)[0])


def test_two_step_replay_consumes_refreshed_inputs(gen):
    gen.reset()
    logits_a = gen.decode_forward(torch.tensor([[1234]]), torch.tensor([7]))
    tok_after = int(_read_dev(gen.tok_dev).reshape(-1)[0].item())
    pos_after = int(_read_dev(gen.pos_dev).reshape(-1)[0].item())
    assert tok_after == 1234, "persistent token input must hold the written token"
    assert pos_after == 8, "cur_pos must advance on device via ttnn.plus_one"

    logits_b = gen.decode_forward(torch.tensor([[98765]]), torch.tensor([8]))
    tok_after = int(_read_dev(gen.tok_dev).reshape(-1)[0].item())
    pos_after = int(_read_dev(gen.pos_dev).reshape(-1)[0].item())
    assert tok_after == 98765
    assert pos_after == 9
    assert not torch.equal(logits_a, logits_b), "replay with refreshed inputs must change outputs"


def test_token_feedback_and_position_on_device(gen):
    gen.reset()
    gen.reset_counters()
    free_run = gen.generate(PROMPT, 8, next_input=None, enable_trace=True, stop_on_eos=False)
    c = dict(gen.counters)
    # Steady-state greedy loop: no host token/pos/page-table/seed refreshes.
    assert c["token_host_writes"] <= 1, c  # <=1 request-boundary write
    assert c["pos_host_writes"] == 1, c  # single request-boundary position set
    assert c["page_table_host_writes"] == 0, c
    assert c["seed_host_writes"] == 0, c
    assert c["logit_readbacks"] == 0, c
    # The persistent decode token input holds the last sampled token.
    tok_dev_val = int(_read_dev(gen.tok_dev).reshape(-1)[0].item())
    assert tok_dev_val == free_run[-1], "tt_out_tok must write the sampled token into the decode token input"
    # Position advanced on device once per executed decode step.
    pos = int(_read_dev(gen.pos_dev).reshape(-1)[0].item())
    assert pos == len(PROMPT) + len(free_run) - 1, (pos, len(PROMPT), len(free_run))

    # Host-sampling control: same tokens => the device-fed token equals the
    # host-reconstructed greedy sequence (catches stale/step-lagged feedback).
    # bf16 logit TIES may legitimately break differently between ttnn.topk
    # and host argmax; on a divergence, require a true tie at that step —
    # a stale-feedback bug picks a token whose logit is NOT co-maximal.
    gen.reset()
    host_run = gen.generate(PROMPT, 8, next_input=None, enable_trace=True, stop_on_eos=False, host_sampling=True)
    if free_run != host_run:
        i = next(k for k, (a, b) in enumerate(zip(free_run, host_run)) if a != b)
        # Re-derive the step-i logits under teacher-forced host stepping.
        gen.reset()
        gen.prefill_forward(torch.tensor([PROMPT]), prompt_lens=[len(PROMPT)])
        logits = None
        pos = len(PROMPT)
        cur = host_run[0]
        for step in range(1, i + 1):
            logits = gen.decode_forward(torch.tensor([[cur]]), torch.tensor([pos]))
            cur = host_run[step] if step < len(host_run) else int(logits[0].argmax())
            pos += 1
        assert logits is not None, "divergence at step 0 requires prefill logits (unexpected)"
        la, lb = float(logits[0][free_run[i]]), float(logits[0][host_run[i]])
        assert la == lb, (
            f"on-device feedback diverged from host-sampling control at step {i} without a logit tie: "
            f"free={free_run} host={host_run} logits=({la}, {lb})"
        )


def test_page_table_unchanged_then_changed(gen):
    # Unchanged: no page-table copies during a whole generation.
    gen.reset()
    gen.reset_counters()
    base = gen.generate(PROMPT, 6, next_input=None, enable_trace=True, stop_on_eos=False)
    assert gen.counters["page_table_host_writes"] == 0

    # Changed: permute the physical blocks of slot 0 (same logical mapping
    # order); one refresh, identical tokens through the same traces.
    bpu = gen.blocks_per_user
    g = torch.Generator().manual_seed(11)
    perm = torch.randperm(bpu, generator=g).to(torch.int32)
    pt = gen.page_table.clone()
    pt[0] = perm
    gen.reset()
    gen.reset_counters()
    gen._write_page_table(pt)
    permuted = gen.generate(PROMPT, 6, next_input=None, enable_trace=True, stop_on_eos=False)
    assert gen.counters["page_table_host_writes"] == 1
    assert permuted == base, f"permuted physical blocks changed outputs: {permuted} vs {base}"
    # restore
    gen.reset()


def test_greedy_sampled_greedy_switch(gen):
    gen.reset()
    greedy1 = gen.generate(PROMPT, 6, next_input=None, enable_trace=True, stop_on_eos=False)
    gen.reset()
    sampled = gen.generate(
        PROMPT,
        6,
        next_input=None,
        enable_trace=True,
        stop_on_eos=False,
        sampling_params={"top_k": 32, "top_p": 0.9, "temperature": 0.7},
    )
    assert all(0 <= t < gen.model.vocab for t in sampled)
    assert gen.counters["seed_host_writes"] > 0, "sampled mode must refresh seeds per step"
    gen.reset()
    greedy2 = gen.generate(PROMPT, 6, next_input=None, enable_trace=True, stop_on_eos=False)
    assert greedy1 == greedy2, "greedy must be unaffected by an interleaved sampled request"


def test_traced_prefill_equivalence_and_usage(gen):
    """The traced single-chunk prefill path must (a) actually replay a
    captured prefill trace once a length is warm and (b) produce greedy
    tokens identical to the eager visits of the same length. Visit 1 of a
    novel length is eager (compiles; marks traces dirty), visit 2 is eager
    + capture, visit 3 replays the trace."""
    prompt = [(13 * i + 7) % 100000 + 10 for i in range(77)]
    outs = []
    for i in range(3):
        gen.reset()
        gen.reset_counters()
        outs.append(gen.generate(prompt, 6, next_input=None, enable_trace=True, stop_on_eos=False))
        expected_replays = 1 if i == 2 else 0
        assert gen.counters["prefill_trace_replays"] == expected_replays, (
            f"visit {i}: prefill_trace_replays={gen.counters['prefill_trace_replays']}, " f"expected {expected_replays}"
        )
    assert outs[0] == outs[1] == outs[2], f"eager/captured/replayed prefill outputs differ: {outs}"


def test_repeated_greedy_deterministic(gen):
    gen.reset()
    a = gen.generate(PROMPT, 8, next_input=None, enable_trace=True, stop_on_eos=False)
    gen.reset()
    b = gen.generate(PROMPT, 8, next_input=None, enable_trace=True, stop_on_eos=False)
    assert a == b


@pytest.mark.parametrize("plen", NONALIGNED_PROMPTS)
def test_nonaligned_prompt_lengths(gen, plen):
    gen.reset()
    prompt = [(37 * i + 11) % 100000 + 10 for i in range(plen)]
    out = gen.generate(prompt, 4, next_input=None, enable_trace=True, stop_on_eos=False)
    assert len(out) == 4
    assert all(0 <= t < gen.model.vocab for t in out)


BOUNDARY_FUNCS = ["from_torch", "to_torch", "as_tensor", "copy_host_to_device_tensor", "to_device", "from_device"]


class _Forbidden:
    def __init__(self, name):
        self.name = name

    def __call__(self, *a, **k):
        raise AssertionError(f"host boundary {self.name} called inside the steady-state decode loop")


def test_no_host_fallback_decode_loop(gen, monkeypatch):
    """The steady-state greedy token-out loop (model trace replay + sampler
    trace replay, on-device position advance and token feedback) must issue
    zero host<->device boundary calls and zero torch compute."""
    gen.reset()
    gen.generate(PROMPT, 2, next_input=None, enable_trace=True, stop_on_eos=False)  # steady state

    import torch as _torch

    for fn in BOUNDARY_FUNCS:
        if hasattr(ttnn, fn):
            monkeypatch.setattr(ttnn, fn, _Forbidden(f"ttnn.{fn}"))
    for fn in ("matmul", "einsum", "softmax", "cumsum", "exp", "argmax", "topk"):
        monkeypatch.setattr(_torch, fn, _Forbidden(f"torch.{fn}"))
    monkeypatch.setattr(_torch.Tensor, "numpy", _Forbidden("torch.Tensor.numpy"))

    for _ in range(4):
        gen._traced_step(sample_on_device=True)

    monkeypatch.undo()
    toks = gen._read_tokens()
    assert (0 <= toks).all() and (toks < gen.model.vocab).all()


def test_device_only_decode_forward_no_host(gen, monkeypatch):
    """The eager device-only decode forward (embedding -> 52 layers -> norm ->
    LM head -> plus_one) over the persistent inputs is host-free too."""
    import torch as _torch

    for fn in BOUNDARY_FUNCS:
        if hasattr(ttnn, fn):
            monkeypatch.setattr(ttnn, fn, _Forbidden(f"ttnn.{fn}"))
    for fn in ("matmul", "einsum", "softmax", "cumsum", "exp"):
        monkeypatch.setattr(_torch, fn, _Forbidden(f"torch.{fn}"))

    logits = gen.model.ttnn_decode_forward(gen.tok_dev, gen.pos_dev, gen.pt_dev)
    gen.model.sample_device(
        logits, k=gen._k_dev, p=gen._p_dev, temp=gen._temp_dev, seeds=gen._seed_dev, tt_out_tok=gen.tok_dev
    )
    monkeypatch.undo()
    assert logits.shape[-1] == gen.model.vocab_local


def test_prefill_host_staging_bounded(gen, monkeypatch):
    """Prefill's only host->device traffic is the request-boundary staging:
    token upload (one per internal chunk) and the per-user page-table row.
    No torch compute and no device->host reads inside the layer stack."""
    import torch as _torch

    calls = {"from_torch": 0}
    real_from_torch = ttnn.from_torch

    def counting_from_torch(*a, **k):
        calls["from_torch"] += 1
        return real_from_torch(*a, **k)

    monkeypatch.setattr(ttnn, "from_torch", counting_from_torch)
    for fn in ("matmul", "einsum", "softmax", "cumsum", "exp"):
        monkeypatch.setattr(_torch, fn, _Forbidden(f"torch.{fn}"))

    gen.reset()
    calls["from_torch"] = 0
    gen.prefill_forward(_torch.tensor([PROMPT]), prompt_lens=[len(PROMPT)])
    monkeypatch.undo()
    # 1 page-table upload (prefill rows) + 1 token upload for the single chunk
    assert calls["from_torch"] <= 3, f"unexpected host staging in prefill: {calls['from_torch']} from_torch calls"
