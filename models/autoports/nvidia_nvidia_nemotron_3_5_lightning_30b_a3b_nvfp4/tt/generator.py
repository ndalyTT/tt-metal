# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""Readiness/serving generator for nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-NVFP4.

Implements the standard Metal readiness generator contract
(``models.common.readiness_check.contract.Generator``) on top of the
full-model wrapper in ``tt/model.py``:

- ``build_generator(model_dir, mesh_device, **kwargs)`` factory;
- low-level ``prefill_forward`` / ``decode_forward`` with explicit
  page-table / kv-cache / position / prompt-length / batch state (fixed
  user slots; inactive slots simply keep stale-but-unread state);
- high-level ``generate`` with teacher forcing (``next_input``) and traced
  decode (``enable_trace=True`` is the only supported readiness mode).

Token-out decode is the canonical split-sampling pair of traces:

1. model decode trace: persistent token / cur-pos / page-table inputs ->
   embedding -> 52 layers -> final norm -> vocab-sharded LM head ->
   sampler-ready logits; ``cur_pos`` advances on device (ttnn.plus_one)
   inside the trace;
2. sampling trace: ``Sampling1D`` top-k/top-p/temperature sampling with
   ``tt_out_tok`` bound to the persistent decode token input, so the
   sampled token feeds the next replay entirely on device.

Greedy decode is the semantically greedy path through the same sampler
(k=1, p=0, temp=1). The steady-state greedy loop performs **zero** host
writes: no token, position, RoPE (the model is NoPE), mask, or page-table
refreshes — the only host interaction is the caller-visible read of the
sampled token. Teacher forcing adds exactly the semantically required
forced-token write; explicitly sampled (non-greedy) requests add a
per-step seed refresh so RNG draws are not replay-correlated (the same
contract canonical implementations use via their seed managers).

Host-sampling compatibility mode: ``generate(..., host_sampling=True)``
keeps the traced model decode but gathers full logits to the host and
samples there. It exists for shared tests that require host sampling and
is never the measured token-out path.

All host<->device interactions in the decode loop are counted in
``self.counters`` so the no-host-fallback audit can assert the
steady-state refresh counts are zero.
"""

import torch
from loguru import logger

import ttnn
from models.autoports.nvidia_nvidia_nemotron_3_5_lightning_30b_a3b_nvfp4.tt import hf_weights as hw
from models.autoports.nvidia_nvidia_nemotron_3_5_lightning_30b_a3b_nvfp4.tt.model import NemotronLightningModel
from models.common.readiness_check.contract import Generator


def _host_u32(mesh, t):
    return ttnn.from_torch(
        t.to(torch.int32), dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, mesh_mapper=ttnn.ReplicateTensorToMesh(mesh)
    )


def _host_i32(mesh, t):
    return ttnn.from_torch(
        t.to(torch.int32), dtype=ttnn.int32, layout=ttnn.ROW_MAJOR_LAYOUT, mesh_mapper=ttnn.ReplicateTensorToMesh(mesh)
    )


class NemotronGenerator(Generator):
    def __init__(
        self,
        mesh_device,
        *,
        max_batch_size=1,
        max_seq_len=1048576,
        model=None,
        stop_on_eos=True,
        warmup=True,
        prefill_trace=True,
        **model_kwargs,
    ):
        self.mesh = mesh_device
        self.model = model or NemotronLightningModel(
            mesh_device, max_batch_size=max_batch_size, max_seq_len=max_seq_len, **model_kwargs
        )
        self.B = self.model.max_batch
        self.tokenizer = _load_tokenizer()
        self.stop_on_eos = stop_on_eos
        self.eos_ids = _eos_ids(self.tokenizer, self.model.cfg)

        # Fixed-slot page table: user slot i owns blocks [i*bpu, (i+1)*bpu).
        blocks_total = self.model.paged.max_num_blocks
        bpu = blocks_total // self.B
        bpu -= bpu % 8  # keep per-user virtual length divisible by 512 (SDPA k_chunk pin)
        assert bpu >= 8, "page pool too small for the requested batch"
        self.blocks_per_user = bpu
        self.block_size = self.model.paged.block_size
        self.max_tokens_per_user = bpu * self.block_size
        self._default_page_table = torch.arange(self.B * bpu, dtype=torch.int32).reshape(self.B, bpu).contiguous()
        self.page_table = self._default_page_table.clone()

        # Persistent decode trace inputs.
        self.tok_dev = ttnn.from_torch(
            torch.zeros(1, 1, 1, self.B, dtype=torch.int32),
            dtype=ttnn.uint32,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            device=mesh_device,
            mesh_mapper=ttnn.ReplicateTensorToMesh(mesh_device),
        )
        self.pos_dev = ttnn.from_torch(
            torch.zeros(self.B, dtype=torch.int32),
            dtype=ttnn.int32,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            device=mesh_device,
            mesh_mapper=ttnn.ReplicateTensorToMesh(mesh_device),
        )
        self.pt_dev = ttnn.from_torch(
            self.page_table,
            dtype=ttnn.int32,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            device=mesh_device,
            mesh_mapper=ttnn.ReplicateTensorToMesh(mesh_device),
        )
        # Per-call sampling parameter tensors (persistent; refreshed only when
        # the requested sampling params change — request boundary, not per token).
        self._k_dev = ttnn.from_torch(
            torch.ones(self.B, dtype=torch.int32),
            dtype=ttnn.int32,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            device=mesh_device,
            mesh_mapper=ttnn.ReplicateTensorToMesh(mesh_device),
        )
        self._p_dev = ttnn.from_torch(
            torch.zeros(self.B),
            dtype=ttnn.bfloat16,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            device=mesh_device,
            mesh_mapper=ttnn.ReplicateTensorToMesh(mesh_device),
        )
        self._temp_dev = ttnn.from_torch(
            torch.ones(self.B),
            dtype=ttnn.bfloat16,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            device=mesh_device,
            mesh_mapper=ttnn.ReplicateTensorToMesh(mesh_device),
        )
        self._seed_dev = ttnn.from_torch(
            torch.arange(self.B, dtype=torch.int32),
            dtype=ttnn.uint32,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            device=mesh_device,
            mesh_mapper=ttnn.ReplicateTensorToMesh(mesh_device),
        )
        self._active_params = {"kind": "greedy", "k": 1, "p": 0.0, "temp": 1.0}
        self._seed_counter = 0

        # Trace state.
        self._model_trace = None  # (trace_id, logits_out_tensor)
        self._sampler_trace = None  # trace_id (reads model trace logits, writes tok_dev)
        self._compiled = False
        # vLLM serving rebinds the traced-prefill sampler I/O so a serving
        # prefill can never clobber the decode sampler state of in-flight
        # requests: `_ptrace_params` is an optional (k, p, temp, seeds)
        # tensor tuple and `_ptrace_out_tok` an optional output-token target.
        # Standalone mode leaves both None (decode tensors / tok_dev).
        self._ptrace_params = None
        self._ptrace_out_tok = None
        # Traced single-chunk prefill (stage 06): per-prompt-length prefill+
        # first-token-sampling traces over persistent inputs. A length is run
        # eagerly on its first visit (compiling its programs while no capture
        # can be invalidated by them) and captured on a later visit, so the
        # platform invariant "every live capture postdates every first
        # program compile" (see repro_trace_prefill_hang.py) is preserved.
        self._prefill_trace_enabled = prefill_trace
        self._prefill_traces = {}  # prompt_len -> (trace_id, logits_out_tensor)
        self._prefill_trace_order = []  # LRU for the trace-region budget
        self._prefill_trace_cap = 4
        # Only short prompts are traced: they are dispatch-bound (the TTFT
        # regime); long single-chunk prompts are device-bound and their
        # traces would not fit the trace region alongside the decode traces.
        self._prefill_trace_max_len = 2048
        self._prefill_trace_blacklist = set()  # lengths whose capture failed
        self._prefill_tok_inputs = {}  # prompt_len -> persistent uint32 (1,1,1,S)
        self._pt_row_dev = ttnn.from_torch(
            self.page_table[:1],
            dtype=ttnn.int32,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            device=mesh_device,
            mesh_mapper=ttnn.ReplicateTensorToMesh(mesh_device),
        )
        # Prefill shapes whose programs were compiled BEFORE the current trace
        # capture. Reusing an eager program that was first compiled AFTER a
        # trace capture wedges the device once any replay has run (verified on
        # this platform: tests/repro_trace_prefill_hang.py --two-generates
        # hangs, --first-gen-tokens 1 control passes), so any prefill with a
        # novel shape marks the traces dirty and they are re-captured before
        # the next decode step.
        self._safe_prefill_keys = set()
        self._traces_dirty = False

        self.counters = self._zero_counters()
        self._cur_pos_host = torch.zeros(self.B, dtype=torch.int32)  # mirror, host bookkeeping only

        if warmup:
            # Setup-time warmup: compile the standard 128-token prefill shape
            # and capture the decode + sampling traces so no compile/capture
            # cost sits inside a measured TTFT or decode window.
            g = torch.Generator().manual_seed(0)
            dummy = torch.randint(10, 100000, (128,), generator=g).tolist()
            self.generate(dummy, 2, next_input=None, enable_trace=True, stop_on_eos=False)
            self.reset()
            self.reset_counters()
            logger.info("generator warmup complete (prefill compile + trace capture)")

    # ------------------------------------------------------------------

    @staticmethod
    def _zero_counters():
        return {
            "trace_replays": 0,
            "sampler_replays": 0,
            "prefill_trace_replays": 0,
            "token_host_writes": 0,
            "teacher_forced_token_writes": 0,
            "pos_host_writes": 0,
            "page_table_host_writes": 0,
            "seed_host_writes": 0,
            "sampling_param_host_writes": 0,
            "token_readbacks": 0,
            "logit_readbacks": 0,
            "syncs": 0,
        }

    def reset_counters(self):
        self.counters = self._zero_counters()

    # ------------------------------------------------------------------
    # host <-> persistent-input plumbing (each is a counted refresh)
    # ------------------------------------------------------------------

    def _write_tokens(self, tokens_b, *, teacher_forced=False):
        """tokens_b: torch (B,) int — request-boundary or teacher-forcing write."""
        buf = torch.zeros(1, 1, 1, self.B, dtype=torch.int32)
        buf[0, 0, 0, : len(tokens_b)] = tokens_b.to(torch.int32)
        ttnn.copy_host_to_device_tensor(_host_u32(self.mesh, buf), self.tok_dev)
        self.counters["token_host_writes"] += 1
        if teacher_forced:
            self.counters["teacher_forced_token_writes"] += 1

    def _write_positions(self, pos_b):
        buf = torch.zeros(self.B, dtype=torch.int32)
        buf[: len(pos_b)] = pos_b.to(torch.int32)
        ttnn.copy_host_to_device_tensor(_host_i32(self.mesh, buf), self.pos_dev)
        self.counters["pos_host_writes"] += 1
        self._cur_pos_host = buf.clone()

    def _write_page_table(self, pt):
        assert pt.shape == self.page_table.shape, f"page table must be {tuple(self.page_table.shape)}"
        ttnn.copy_host_to_device_tensor(_host_i32(self.mesh, pt), self.pt_dev)
        ttnn.copy_host_to_device_tensor(_host_i32(self.mesh, pt[:1]), self._pt_row_dev)
        self.counters["page_table_host_writes"] += 1
        self.page_table = pt.clone().to(torch.int32)

    def _write_seeds(self):
        self._seed_counter += 1
        seeds = torch.arange(self.B, dtype=torch.int32) * 7919 + self._seed_counter
        ttnn.copy_host_to_device_tensor(
            ttnn.from_torch(
                seeds,
                dtype=ttnn.uint32,
                layout=ttnn.ROW_MAJOR_LAYOUT,
                mesh_mapper=ttnn.ReplicateTensorToMesh(self.mesh),
            ),
            self._seed_dev,
        )
        self.counters["seed_host_writes"] += 1

    def _read_tokens(self):
        """Read the sampled tokens (the caller-visible output of a decode step)."""
        t = ttnn.to_torch(ttnn.get_device_tensors(self.tok_dev)[0]).reshape(-1)[: self.B]
        self.counters["token_readbacks"] += 1
        return t.to(torch.int64)

    def _set_sampling_params(self, sampling_params):
        """Refresh k/p/temp device tensors if the request's params changed
        (request-boundary host writes, counted in sampling_param_host_writes).

        top_k is clamped to the gathered candidate bound
        (max_top_k x num_devices = 128): the split sampler gathers max_top_k
        candidates per device, so larger k cannot be honored exactly."""
        if sampling_params is None:
            want = {"kind": "greedy", "k": 1, "p": 0.0, "temp": 1.0}
        else:
            temp = float(sampling_params.get("temperature", 1.0))
            want = {
                "kind": "sampled" if (sampling_params.get("top_k", 1) != 1 or temp not in (0.0, 1.0)) else "greedy",
                "k": int(sampling_params.get("top_k", 1)),
                "p": float(sampling_params.get("top_p", 0.0)),
                "temp": temp if temp > 0 else 1.0,
            }
            if want["k"] <= 0 or temp == 0.0:
                want.update({"kind": "greedy", "k": 1, "p": 0.0, "temp": 1.0})
        if want != self._active_params:
            k = min(max(want["k"], 1), self.model.fpol.max_top_k * 4)  # 4 = mesh devices; gathered candidate bound
            ttnn.copy_host_to_device_tensor(
                ttnn.from_torch(
                    torch.full((self.B,), k, dtype=torch.int32),
                    dtype=ttnn.int32,
                    layout=ttnn.ROW_MAJOR_LAYOUT,
                    mesh_mapper=ttnn.ReplicateTensorToMesh(self.mesh),
                ),
                self._k_dev,
            )
            ttnn.copy_host_to_device_tensor(
                ttnn.from_torch(
                    torch.full((self.B,), want["p"]).bfloat16(),
                    dtype=ttnn.bfloat16,
                    layout=ttnn.ROW_MAJOR_LAYOUT,
                    mesh_mapper=ttnn.ReplicateTensorToMesh(self.mesh),
                ),
                self._p_dev,
            )
            ttnn.copy_host_to_device_tensor(
                ttnn.from_torch(
                    torch.full((self.B,), 1.0 / want["temp"]).bfloat16(),
                    dtype=ttnn.bfloat16,
                    layout=ttnn.ROW_MAJOR_LAYOUT,
                    mesh_mapper=ttnn.ReplicateTensorToMesh(self.mesh),
                ),
                self._temp_dev,
            )
            self._active_params = want
            self.counters["sampling_param_host_writes"] += 1
        return want["kind"]

    # ------------------------------------------------------------------
    # traced decode step
    # ------------------------------------------------------------------

    def _compile_and_capture(self):
        """Eager compile pass (this IS the first real decode step: trace
        capture records without executing), then capture the model +
        sampling traces over the persistent inputs."""
        m = self.model
        # Compile/warm — executes the current step for real (trace capture
        # below records without executing, so this is decode step N).
        logits_e = m.ttnn_decode_forward(self.tok_dev, self.pos_dev, self.pt_dev)
        m.sample_device(
            logits_e,
            k=self._k_dev,
            p=self._p_dev,
            temp=self._temp_dev,
            seeds=self._seed_dev,
            tt_out_tok=self._tok_view(),
        )
        ttnn.synchronize_device(self.mesh)
        self.counters["syncs"] += 1

        # Capture model decode trace.
        tid = ttnn.begin_trace_capture(self.mesh, cq_id=0)
        logits_t = m.ttnn_decode_forward(self.tok_dev, self.pos_dev, self.pt_dev)
        ttnn.end_trace_capture(self.mesh, tid, cq_id=0)
        self._model_trace = (tid, logits_t)

        # Capture sampling trace over the model-trace logits tensor.
        sid = ttnn.begin_trace_capture(self.mesh, cq_id=0)
        m.sample_device(
            logits_t,
            k=self._k_dev,
            p=self._p_dev,
            temp=self._temp_dev,
            seeds=self._seed_dev,
            tt_out_tok=self._tok_view(),
        )
        ttnn.end_trace_capture(self.mesh, sid, cq_id=0)
        self._sampler_trace = sid
        self._compiled = True
        logger.info("decode + sampling traces captured")
        return logits_e

    def _tok_view(self):
        """The persistent decode token input, as the sampler output target."""
        return self.tok_dev

    def _note_prefill_shape(self, batch, seq_len, mode="last"):
        """Record a prefill shape. A shape not compiled before the current
        trace capture marks the traces dirty (see _safe_prefill_keys)."""
        key = (batch, int(seq_len), mode)
        if key not in self._safe_prefill_keys:
            self._safe_prefill_keys.add(key)
            if self._compiled or self._prefill_traces:
                self._traces_dirty = True

    def _refresh_traces_if_dirty(self):
        """Release and re-capture the decode/sampling traces when a prefill
        compiled new programs after the current capture (reusing those
        programs after a replay wedges the device on this platform)."""
        if (self._compiled or self._prefill_traces) and self._traces_dirty:
            for tid in (self._model_trace[0] if self._model_trace else None, self._sampler_trace):
                if tid is not None:
                    ttnn.release_trace(self.mesh, tid)
            for tid, _ in self._prefill_traces.values():
                ttnn.release_trace(self.mesh, tid)
            self._prefill_traces = {}
            self._prefill_trace_order = []
            self._model_trace = None
            self._sampler_trace = None
            self._compiled = False
            logger.info("decode/sampling/prefill traces released for re-capture (new prefill shapes compiled)")
        self._traces_dirty = False

    def _pad_logits_rows(self, logits_dev):
        """ttnn.sampling requires B user rows; single-user prefill yields 1."""
        if self.B > 1 and logits_dev.shape[2] < self.B:
            return ttnn.pad(logits_dev, [(0, 0), (0, 0), (0, self.B - logits_dev.shape[2]), (0, 0)], value=0.0)
        return logits_dev

    def _prefill_step_traced(self, prompt, *, known, sample_on_device=True):
        """Single-user single-chunk prefill over persistent device inputs:
        eager on a length's first visit (its programs compile with no live
        capture at risk), captured on a later visit, trace replay after.
        Returns the device logits tensor (sampler already wrote tok_dev when
        sample_on_device)."""
        S = prompt.shape[1]
        m = self.model
        pk, pp, ptemp, pseeds = self._ptrace_params or (self._k_dev, self._p_dev, self._temp_dev, self._seed_dev)
        p_out = self._ptrace_out_tok if self._ptrace_out_tok is not None else self._tok_view()
        tok_in = self._prefill_tok_inputs.get(S)
        if tok_in is None:
            tok_in = ttnn.from_torch(
                torch.zeros(1, 1, 1, S, dtype=torch.int32),
                dtype=ttnn.uint32,
                layout=ttnn.ROW_MAJOR_LAYOUT,
                device=self.mesh,
                mesh_mapper=ttnn.ReplicateTensorToMesh(self.mesh),
            )
            self._prefill_tok_inputs[S] = tok_in
        ttnn.copy_host_to_device_tensor(_host_u32(self.mesh, prompt.reshape(1, 1, 1, S).to(torch.int32)), tok_in)
        self.counters["token_host_writes"] += 1  # request-boundary prompt write

        ent = self._prefill_traces.get(S)
        if ent is not None:
            tid, logits_t = ent
            ttnn.execute_trace(self.mesh, tid, cq_id=0, blocking=False)
            self.counters["prefill_trace_replays"] += 1
            return logits_t

        # Eager pass (this IS the prefill for this request).
        logits = m.ttnn_prefill_forward(tok_in, self._pt_row_dev, S)
        logits = self._pad_logits_rows(logits)
        if sample_on_device:
            m.sample_device(
                logits,
                k=pk,
                p=pp,
                temp=ptemp,
                seeds=pseeds,
                tt_out_tok=p_out,
            )
        if known and not self._traces_dirty and sample_on_device and S not in self._prefill_trace_blacklist:
            # Second visit of an already-compiled length: capture (records
            # without executing; programs are warm from the pass above).
            # Make room BEFORE capturing: with eviction only after append, up
            # to cap+1 large prefill traces coexisted transiently, which can
            # exceed the trace region (a ~1300-token 52-layer prefill trace is
            # ~100+ MB; observed overflowing the 512 MB region in the TTI
            # release run's mmlu_pro traffic).
            while len(self._prefill_trace_order) >= self._prefill_trace_cap:
                old = self._prefill_trace_order.pop(0)
                old_tid, _ = self._prefill_traces.pop(old)
                ttnn.release_trace(self.mesh, old_tid)
                logger.info(f"prefill trace for length {old} evicted pre-capture (LRU cap {self._prefill_trace_cap})")
            tid = None
            try:
                tid = ttnn.begin_trace_capture(self.mesh, cq_id=0)
                lg_t = m.ttnn_prefill_forward(tok_in, self._pt_row_dev, S)
                lg_t = self._pad_logits_rows(lg_t)
                m.sample_device(
                    lg_t,
                    k=pk,
                    p=pp,
                    temp=ptemp,
                    seeds=pseeds,
                    tt_out_tok=p_out,
                )
                ttnn.end_trace_capture(self.mesh, tid, cq_id=0)
            except Exception as e:  # noqa: BLE001 — degrade to eager prefill for this length
                logger.warning(f"prefill trace capture failed for length {S} (staying eager for it): {e}")
                self._prefill_trace_blacklist.add(S)
                if tid is not None:
                    try:  # best-effort: close/free a half-open capture
                        ttnn.end_trace_capture(self.mesh, tid, cq_id=0)
                        ttnn.release_trace(self.mesh, tid)
                    except Exception:  # noqa: BLE001
                        pass
                return logits
            self._prefill_traces[S] = (tid, lg_t)
            self._prefill_trace_order.append(S)
            logger.info(f"prefill trace captured for prompt length {S}")
        return logits

    def _traced_step(self, *, sample_on_device=True):
        """One decode step. Returns the device logits tensor of this step
        (valid until the next replay)."""
        self._refresh_traces_if_dirty()
        if not self._compiled:
            # The compile pass executes this step for real; return its (eager)
            # logits — the capture output tensor has not been executed yet.
            return self._compile_and_capture()
        tid, logits_t = self._model_trace
        ttnn.execute_trace(self.mesh, tid, cq_id=0, blocking=False)
        self.counters["trace_replays"] += 1
        if sample_on_device:
            ttnn.execute_trace(self.mesh, self._sampler_trace, cq_id=0, blocking=False)
            self.counters["sampler_replays"] += 1
        return logits_t

    # ------------------------------------------------------------------
    # Generator contract: low level
    # ------------------------------------------------------------------

    @property
    def mesh_device(self):
        return self.mesh

    def _resolve_page_table(self, page_table):
        if page_table is None:
            return self.page_table
        if isinstance(page_table, ttnn.Tensor):
            page_table = ttnn.to_torch(ttnn.get_device_tensors(page_table)[0])
        pt = page_table.to(torch.int32)
        full = self.page_table.clone()
        rows = min(pt.shape[0], full.shape[0])
        cols = min(pt.shape[1], full.shape[1])
        full[:rows, :cols] = pt[:rows, :cols]
        return full

    def _check_kv_cache(self, kv_cache):
        if kv_cache is not None:
            own = self.model.kv_cache_handles()
            assert len(kv_cache) == len(own), "external kv_cache must be the handles from kv_cache_handles()"

    def allocate_vllm_kv_cache(self, kv_cache_shape, num_layers, page_table_width):
        """vLLM cache-ownership mode: replace the construction-time paged KV
        buffers with vLLM-sized ones and rebuild the page-table geometry.

        ``kv_cache_shape`` is vLLM's per-device buffer shape ``(num_blocks,
        n_kv_local, block_size, head_dim)``. The KV dtype stays the selected
        precision policy's (``mixer.kv_dtype``, BFP8 by default); vLLM's torch
        dtype is an accounting fiction on the TT backend. After this call the
        page table is vLLM-owned: row ``i`` of every decode page table is
        request-row ``i``'s block list (no fixed per-slot partitioning), and
        the per-user context bound becomes ``page_table_width * block_size``.

        Must run before any trace capture (the traces bake in the cache and
        page-table tensor addresses). Returns ``[[k, v], ...]`` per attention
        layer — the exact tensors the low-level prefill/decode paths read and
        update in place.
        """
        from models.autoports.nvidia_nvidia_nemotron_3_5_lightning_30b_a3b_nvfp4.tt.functional_decoder import (
            PagedCacheConfig,
        )

        num_blocks, n_kv, block_size, head_dim = (int(x) for x in kv_cache_shape)
        assert not self._compiled and not self._prefill_traces, "allocate the vLLM KV cache before trace capture"
        attn = self.model.attn_layers
        assert num_layers >= len(attn), f"vLLM allocated {num_layers} attention layers; model has {len(attn)}"
        m0 = attn[0].mixer
        assert n_kv == m0.n_kv, f"per-device KV heads mismatch: vLLM {n_kv} vs model {m0.n_kv}"
        assert block_size == m0.paged.block_size, f"block size mismatch: vLLM {block_size} vs {m0.paged.block_size}"
        assert head_dim == m0.head_dim, f"head dim mismatch: vLLM {head_dim} vs {m0.head_dim}"

        paged = PagedCacheConfig(block_size=block_size, max_num_blocks=num_blocks)
        zeros = torch.zeros(num_blocks, n_kv, block_size, head_dim)
        caches = []
        for layer in attn:
            mixer = layer.mixer
            ttnn.deallocate(mixer.k_cache)
            ttnn.deallocate(mixer.v_cache)
            new_kv = []
            for _ in range(2):
                new_kv.append(
                    ttnn.from_torch(
                        zeros,
                        dtype=mixer.kv_dtype,
                        layout=ttnn.TILE_LAYOUT,
                        device=self.mesh,
                        memory_config=ttnn.DRAM_MEMORY_CONFIG,
                        mesh_mapper=ttnn.ReplicateTensorToMesh(self.mesh),
                    )
                )
            mixer.k_cache, mixer.v_cache = new_kv
            mixer.paged = paged
            caches.append([mixer.k_cache, mixer.v_cache])
        self.model.paged = paged

        # vLLM-owned page-table geometry: (B, page_table_width) row-indexed.
        W = int(page_table_width)
        self.blocks_per_user = W
        self.block_size = block_size
        self.max_tokens_per_user = W * block_size
        self._default_page_table = torch.zeros(self.B, W, dtype=torch.int32)
        self.page_table = self._default_page_table.clone()
        ttnn.deallocate(self.pt_dev)
        ttnn.deallocate(self._pt_row_dev)
        self.pt_dev = ttnn.from_torch(
            self.page_table,
            dtype=ttnn.int32,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            device=self.mesh,
            mesh_mapper=ttnn.ReplicateTensorToMesh(self.mesh),
        )
        self._pt_row_dev = ttnn.from_torch(
            self.page_table[:1],
            dtype=ttnn.int32,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            device=self.mesh,
            mesh_mapper=ttnn.ReplicateTensorToMesh(self.mesh),
        )
        logger.info(
            f"vLLM KV cache bound: {len(attn)} attention layers x (num_blocks={num_blocks}, "
            f"n_kv={n_kv}, block={block_size}, head={head_dim}) {mixer.kv_dtype}, page table {self.B}x{W}"
        )
        return caches

    def prefill_forward(
        self,
        tokens,
        *,
        page_table=None,
        kv_cache=None,
        prompt_lens=None,
        return_all_logits=False,
        user_ids=None,
        **kwargs,
    ):
        """Prefill user slots. tokens: torch [B, L] (may be padded); prompt_lens
        gives real lengths. Mixed prompt lengths run sequentially per user (the
        mamba recurrent state must not integrate padding). Updates the KV
        caches / mamba states in place and returns last-position logits
        [B, 1, vocab] (or [B, L, vocab] with return_all_logits)."""
        self._check_kv_cache(kv_cache)
        tokens = torch.as_tensor(tokens, dtype=torch.long)
        B, L = tokens.shape
        assert B <= self.B, f"batch {B} exceeds generator max_batch_size {self.B}"
        if user_ids is None:
            user_ids = list(range(B))
        if prompt_lens is None:
            prompt_lens = [L] * B
        prompt_lens = [int(x) for x in prompt_lens]
        for pl in prompt_lens:
            assert (
                1 <= pl <= self.max_tokens_per_user
            ), f"prompt length {pl} outside supported per-user context 1..{self.max_tokens_per_user}"
        pt = self._resolve_page_table(page_table)
        if not torch.equal(pt, self.page_table):
            self._write_page_table(pt)
        pt_rows = ttnn.from_torch(
            pt,
            dtype=ttnn.int32,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            device=self.mesh,
            mesh_mapper=ttnn.ReplicateTensorToMesh(self.mesh),
        )

        outs = []
        equal_lens = len(set(prompt_lens)) == 1 and prompt_lens[0] == L
        contiguous = user_ids == list(range(user_ids[0], user_ids[0] + B))
        if B > 1 and equal_lens and contiguous and L <= self.model.fpol.prefill_chunk and not return_all_logits:
            # Equal-length batched single-call prefill.
            self._note_prefill_shape(B, L)
            pt_batch = ttnn.slice(pt_rows, (user_ids[0], 0), (user_ids[0] + B, pt.shape[1]))
            out = self.model.prefill_tokens(tokens, page_table_dev=pt_batch, user_ids=user_ids)
            return out
        for bi, uid in enumerate(user_ids):
            pl = prompt_lens[bi]
            self._note_prefill_shape(1, pl, "all" if return_all_logits else "last")
            row = ttnn.slice(pt_rows, (uid, 0), (uid + 1, pt.shape[1]))
            out = self.model.prefill_tokens(
                tokens[bi : bi + 1, :pl],
                page_table_dev=row,
                user_ids=[uid],
                return_all_logits=return_all_logits,
            )
            outs.append(out)
        if return_all_logits:
            assert B == 1, "return_all_logits is a single-user readiness path"
            return outs[0].reshape(1, L, -1) if outs[0].dim() != 3 else outs[0]
        return torch.cat(outs, dim=0)

    def decode_forward(self, tokens, start_pos, *, page_table=None, kv_cache=None, sample=False, **kwargs):
        """One traced decode step for up to B fixed slots.

        tokens: torch [B, 1]; start_pos: torch [B] (position of the incoming
        token; the caller owns advancing it). Returns host logits [B, vocab]
        (or sampled tokens [B] when sample=True stays on device until the
        single token readback)."""
        self._check_kv_cache(kv_cache)
        tokens = torch.as_tensor(tokens).reshape(-1)
        start_pos = torch.as_tensor(start_pos).reshape(-1)
        pt = self._resolve_page_table(page_table)
        if not torch.equal(pt, self.page_table):
            self._write_page_table(pt)
        self._write_tokens(tokens)
        self._write_positions(start_pos)
        logits_t = self._traced_step(sample_on_device=sample)
        if sample:
            return self._read_tokens()
        host = self.model.logits_to_host(logits_t)  # (B_pad, vocab)
        self.counters["logit_readbacks"] += 1
        return host[: len(tokens)]

    # ------------------------------------------------------------------
    # Generator contract: high level
    # ------------------------------------------------------------------

    def generate(
        self,
        prompt_token_ids,
        max_new_tokens,
        *,
        next_input=None,
        enable_trace=True,
        sampling_params=None,
        stop_on_eos=None,
        host_sampling=False,
        **kwargs,
    ):
        """HF-style single-user generation over slot 0. Traced decode is the
        only supported readiness mode; ``enable_trace=False`` raises."""
        if not enable_trace:
            raise ValueError("eager decode is a debug-only path; readiness generation requires enable_trace=True")
        prompt = torch.tensor(prompt_token_ids, dtype=torch.long).reshape(1, -1)
        prompt_len = prompt.shape[1]
        assert prompt_len + max_new_tokens <= self.max_tokens_per_user, (
            f"prompt {prompt_len} + {max_new_tokens} new tokens exceeds the per-user context "
            f"{self.max_tokens_per_user} at batch {self.B}"
        )
        mode = self._set_sampling_params(sampling_params)
        stop = self.stop_on_eos if stop_on_eos is None else stop_on_eos
        teacher_forcing = next_input is not None

        # -- prefill (slot 0) ------------------------------------------------
        use_ptrace = self._prefill_trace_enabled and not host_sampling and prompt_len <= self._prefill_trace_max_len
        # The persistent-input traced path gets its own shape key ("ptrace"):
        # its first visit must mark the traces dirty even when the host-token
        # eager path already compiled this length, so any programs unique to
        # the persistent-input path compile with no live capture at risk
        # (the repro_trace_prefill_hang.py wedge invariant).
        mode_key = "ptrace" if use_ptrace else "last"
        key_known = (1, prompt_len, mode_key) in self._safe_prefill_keys
        self._note_prefill_shape(1, prompt_len, mode_key)
        if use_ptrace:
            # Traced single-chunk prefill path (persistent token/page-table
            # inputs; sampler writes tok_dev inside the same trace).
            self._refresh_traces_if_dirty()
            self._prefill_step_traced(prompt, known=key_known)
            p0 = int(self._read_tokens()[0].item())
        else:
            logits_dev = self.model.prefill_tokens(
                prompt,
                page_table_dev=ttnn.from_torch(
                    self.page_table[:1],
                    dtype=ttnn.int32,
                    layout=ttnn.ROW_MAJOR_LAYOUT,
                    device=self.mesh,
                    mesh_mapper=ttnn.ReplicateTensorToMesh(self.mesh),
                ),
                user_ids=[0],
                return_device_last=True,
            )
            if host_sampling:
                host = self.model.logits_to_host(logits_dev)[:1]
                self.counters["logit_readbacks"] += 1
                p0 = int(torch.argmax(host[0]).item())
            else:
                # First token through the same on-device sampler (eager call —
                # this prefill path is not the traced region). The single-user
                # prefill yields 1-row logits; the sampler expects B user rows.
                logits_dev = self._pad_logits_rows(logits_dev)
                self.model.sample_device(
                    logits_dev,
                    k=self._k_dev,
                    p=self._p_dev,
                    temp=self._temp_dev,
                    seeds=self._seed_dev,
                    tt_out_tok=self._tok_view(),
                )
                p0 = int(self._read_tokens()[0].item())

        predictions = [p0]
        forced0 = next_input(0, p0) if teacher_forcing else p0
        # Request-boundary writes: the incoming token (unless the on-device
        # sampler already wrote it) and its position.
        if host_sampling or forced0 != p0:
            self._write_tokens(torch.tensor([forced0]), teacher_forced=teacher_forcing and forced0 != p0)
        self._write_positions(torch.tensor([prompt_len]))

        # -- decode loop -------------------------------------------------------
        for i in range(1, max_new_tokens):
            if mode == "sampled":
                self._write_seeds()  # decorrelate RNG draws across replays
            logits_t = self._traced_step(sample_on_device=not host_sampling)
            if host_sampling:
                host = self.model.logits_to_host(logits_t)[:1]
                self.counters["logit_readbacks"] += 1
                if mode == "sampled":
                    probs = torch.softmax(host[0].float() / self._active_params["temp"], dim=-1)
                    k = self._active_params["k"]
                    vals, idxs = probs.topk(k)
                    pi = int(idxs[torch.multinomial(vals / vals.sum(), 1)].item())
                else:
                    pi = int(torch.argmax(host[0]).item())
                self._write_tokens(torch.tensor([pi]))
            else:
                pi = int(self._read_tokens()[0].item())
            predictions.append(pi)
            if teacher_forcing:
                forced = next_input(i, pi)
                if forced != pi or host_sampling:
                    self._write_tokens(torch.tensor([forced]), teacher_forced=True)
            elif stop and pi in self.eos_ids:
                break
        return predictions

    def reset(self):
        """Wipe per-prompt state: zero KV caches + mamba states, restore the
        default page table, zero positions. Keeps weights, buffers, and
        captured traces."""
        self.model.reset_states()
        if not torch.equal(self.page_table, self._default_page_table):
            self._write_page_table(self._default_page_table)
        self._write_positions(torch.zeros(self.B, dtype=torch.int32))
        self._write_tokens(torch.zeros(self.B, dtype=torch.int32))

    def teardown(self):
        tids = [self._model_trace[0] if self._model_trace else None, self._sampler_trace]
        tids += [tid for tid, _ in self._prefill_traces.values()]
        for tid in tids:
            if tid is not None:
                try:
                    ttnn.release_trace(self.mesh, tid)
                except Exception:  # noqa: BLE001 — best-effort cleanup
                    pass
        self._model_trace = None
        self._sampler_trace = None
        self._prefill_traces = {}
        self._prefill_trace_order = []
        self._compiled = False
        self._traces_dirty = False


def _load_tokenizer():
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(hw.snapshot_dir())


def _eos_ids(tokenizer, cfg):
    ids = set()
    for v in (tokenizer.eos_token_id, getattr(cfg, "eos_token_id", None)):
        if isinstance(v, int):
            ids.add(v)
        elif isinstance(v, (list, tuple)):
            ids.update(int(x) for x in v)
    return ids


def build_generator(model_dir=None, mesh_device=None, **kwargs):
    """Readiness factory. `model_dir` is the autoport directory (weights load
    from the HF snapshot via tt/hf_weights.py, so only the mesh matters)."""
    assert mesh_device is not None
    return NemotronGenerator(mesh_device, **kwargs)
