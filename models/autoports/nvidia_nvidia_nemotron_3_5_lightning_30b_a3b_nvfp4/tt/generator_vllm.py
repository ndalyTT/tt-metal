# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""vLLM serving adapter for nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-NVFP4.

Registered with the TT vLLM plugin as ``TTNemotronHForCausalLM``. The adapter
is a thin translation layer over the readiness generator in ``tt/generator.py``
— it delegates model execution, trace management, and split sampling to the
generator/model low-level methods and only owns the vLLM interface contract:

- **Cache ownership**: vLLM owns the attention KV cache. ``allocate_kv_cache``
  calls ``NemotronGenerator.allocate_vllm_kv_cache`` which rebinds every
  attention mixer's paged K/V buffers to vLLM-sized tensors (KV dtype stays
  the datatype-sweep-selected policy's BFP8) and switches the page-table
  geometry to vLLM's row-indexed layout. Mamba recurrent state (conv window +
  SSM state, constant size) stays model-owned per device state slot, as the
  plugin's ``empty_slots`` / ``slot_remap`` contract expects.

- **Traced decode + on-device split sampling**: every decode step replays the
  generator's canonical model trace (embedding → 52 layers → norm → vocab-
  sharded LM head, ``cur_pos`` advanced on device) and, for
  ``sample_on_device_mode=all``, the canonical ``Sampling1D`` split-sampling
  trace whose ``tt_out_tok`` writes straight into the persistent decode token
  input. There is no adapter-side sampling strategy, host argmax, full-logits
  readback, or per-token host token feedback.

- **Stale-input contract** (async scheduling): on steady device-sampled decode
  steps (``reset_batch=False``, no fresh prefills, previous step device-
  sampled) the adapter performs **zero** host writes — the device token/
  position from the previous replay are authoritative and vLLM guarantees the
  page table is unchanged. Host tokens/positions are only pushed on sync
  events (batch layout change, fresh prefill, host-sampled predecessor), and
  even then the device token is kept for rows whose device position chain is
  continuous with the host view (the host lags one step under async
  scheduling). Page-table content is mirror-compared and written only when it
  actually changed.

- **Penalties**: presence/frequency/repetition penalties use the shared
  ``Penalties1D`` module on device, applied to the model-trace logits before
  the same ``Sampling1D`` sampler (eager ops, programs compiled during
  warmup). History masks are re-initialized from vLLM's authoritative
  prompt/output token history each penalized step with token widths bucketed
  to fixed multiples so no novel program shapes appear during serving steady
  state. The unpenalized (benchmark) path never touches any of this.

- **Host-sampling compatibility**: when vLLM decides a batch needs host
  sampling (logprobs on this 4-device mesh, structured output, host-only
  params), ``decode_forward`` is called without ``sampling_params`` and
  returns logits; the traced model step still runs, only the sampler is
  host-side (vLLM's own sampler). This mode is vLLM-chosen per batch and
  never replaces the on-device traced sampling path used for performance.
"""

import os
import time
from types import SimpleNamespace

import torch
from loguru import logger

import ttnn
from models.autoports.nvidia_nvidia_nemotron_3_5_lightning_30b_a3b_nvfp4.tt.functional_decoder import PagedCacheConfig
from models.autoports.nvidia_nvidia_nemotron_3_5_lightning_30b_a3b_nvfp4.tt.generator import (
    NemotronGenerator,
    _host_i32,
    _host_u32,
)
from models.common.modules.sampling.penalties_1d import Penalties1D, PenaltyAccumulator, PenaltyParams, _materialize

_TIMING = bool(os.environ.get("NEMOTRON_VLLM_TIMING"))

# Penalty prompt/output history widths are padded up to multiples of this so
# the scatter programs keep fixed shapes (novel widths would compile new
# programs mid-serving; each new bucket is registered as a trace-dirty event).
_PENALTY_BUCKET = 128


def _bucket_width(n):
    return max(_PENALTY_BUCKET, -(-int(n) // _PENALTY_BUCKET) * _PENALTY_BUCKET)


def _shard0_to_torch(t):
    """First shard of a (replicated) multi-device tensor -> torch."""
    return ttnn.to_torch(ttnn.get_device_tensors(t)[0])


class NemotronHForCausalLM:
    # supports_async_decode: decode_forward(read_from_device=False) returns the
    # persistent device token tensor; read_decode_output(async_read=True) does
    # the minimal deferred read; process_decode_output_host formats on host.
    # Validated with decode trace enabled and the stale-input tests in
    # tests/test_vllm_adapter.py plus a live --async-scheduling serving run.
    model_capabilities = {
        "supports_prefix_caching": False,
        "supports_async_decode": True,
        "supports_sample_on_device": True,
    }
    # TT paged-attention block size. Upstream's hybrid attention+mamba config
    # hook rewrites cache_config.block_size to align attention pages with
    # mamba state pages, but on TT the mamba/conv state is model-owned (not a
    # vLLM KV cache); the TT platform hook restores this value.
    tt_kv_block_size = 64

    def __init__(self, generator: NemotronGenerator, max_seq_len: int):
        self.gen = generator
        self.model = generator.model
        self.mesh = generator.mesh
        self.B = generator.B
        self.max_seq_len = int(max_seq_len)
        self._num_devices = self.mesh.get_num_devices()
        self._kv = None  # handles returned by allocate_kv_cache (identity-checked)

        # Serving-side host state (mirrors of scheduler/device state; never a
        # token-feedback path — steady decode does zero host writes).
        self._tok_dev_valid = False  # tok_dev holds last device-sampled tokens
        self._slots_prefilled_since_decode = set()
        self._pos_mirror = torch.full((self.B,), -1, dtype=torch.int64)
        self._decode_params_cache = None
        self._unseeded_nonce = 0

        # Dedicated prefill sampler I/O: serving prefills sample through the
        # same Sampling1D stage but must not clobber the decode sampler param
        # tensors / persistent decode token input of in-flight requests.
        mk = lambda t, dt: ttnn.from_torch(  # noqa: E731
            t,
            dtype=dt,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            device=self.mesh,
            mesh_mapper=ttnn.ReplicateTensorToMesh(self.mesh),
        )
        self._pf_k = mk(torch.ones(self.B, dtype=torch.int32), ttnn.int32)
        self._pf_p = mk(torch.zeros(self.B), ttnn.bfloat16)
        self._pf_temp = mk(torch.ones(self.B), ttnn.bfloat16)
        self._pf_seed = mk(torch.zeros(self.B, dtype=torch.int32), ttnn.uint32)
        self._pf_out_tok = mk(torch.zeros(1, 1, 1, self.B, dtype=torch.int32), ttnn.uint32)
        self._pf_params_cache = None
        # Route the generator's traced-prefill sampler through the prefill I/O.
        generator._ptrace_params = (self._pf_k, self._pf_p, self._pf_temp, self._pf_seed)
        generator._ptrace_out_tok = self._pf_out_tok

        # Shared on-device penalties (lazy buffers; materialized in warmup).
        # Penalties1D's scatter/tilize path needs a tile-aligned batch, so the
        # module always runs at 32 rows; logits are padded/sliced around it
        # when the serving batch is smaller.
        self._pen_rows = max(32, self.B)
        assert self._pen_rows % 32 == 0, "penalties batch must be tile-aligned"
        self._pen = Penalties1D(vocab_size=self.model.vocab, mesh_device=self.mesh, max_batch_size=self._pen_rows)
        self._pen_params = None
        self._pen_accum = None
        self._pen_param_cache = None

        # Extra serving counters (generator counters keep the canonical ones).
        self.gen.counters.setdefault("state_slot_remaps", 0)
        self.gen.counters.setdefault("penalized_steps", 0)

    # ------------------------------------------------------------------
    # vLLM entry points: construction / sizing
    # ------------------------------------------------------------------

    @classmethod
    def initialize_vllm_model(
        cls,
        hf_config,
        mesh_device,
        max_batch_size,
        max_seq_len=None,
        tt_data_parallel=1,
        optimizations=None,
        n_layers=None,
        **kwargs,
    ):
        assert tt_data_parallel == 1, "this adapter serves one 1x4 mesh (no TT data parallel)"
        assert optimizations is None, (
            "optimizations presets are not supported: the model always constructs the "
            "datatype-sweep-selected precision config (tt/precision.py resolves it by default)"
        )
        max_seq_len = int(max_seq_len or hf_config.max_position_embeddings)
        layer_indices = None
        env_layers = os.environ.get("NEMOTRON_VLLM_LAYERS")
        if env_layers:
            layer_indices = [int(x) for x in env_layers.split(",")]
            logger.warning(f"NEMOTRON_VLLM_LAYERS={env_layers}: reduced debug target, NOT serving evidence")
        # Tiny construction-time paged config: vLLM owns the real KV cache and
        # binds it in allocate_kv_cache before any warmup/trace capture.
        paged = PagedCacheConfig(block_size=64, max_num_blocks=max(512, 8 * int(max_batch_size)))
        generator = NemotronGenerator(
            mesh_device,
            max_batch_size=int(max_batch_size),
            max_seq_len=max_seq_len,
            warmup=False,
            prefill_trace=True,
            paged_config=paged,
            layer_indices=layer_indices,
        )
        return cls(generator, max_seq_len)

    @classmethod
    def get_max_tokens_all_users(
        cls, model_name="", num_devices=1, tt_data_parallel=1, max_model_len=None, max_num_seqs=None, **kwargs
    ):
        # Measured capacity: doc/context_contract.json — the full advertised
        # 1,048,576-token paged pool fits per device with ~2.5x DRAM headroom
        # on the EP build (dram_usage_1m.json). The pool is shared across
        # users via vLLM's block allocator.
        return 1_048_576

    def allocate_kv_cache(self, kv_cache_shape, dtype, num_layers):
        """vLLM-owned attention KV cache. ``dtype`` (vLLM's accounting dtype)
        is intentionally ignored: the buffers use the selected precision
        policy's KV dtype (BFP8)."""
        num_blocks = int(kv_cache_shape[0])
        width = min(-(-self.max_seq_len // int(kv_cache_shape[2])), num_blocks)
        self._kv = self.gen.allocate_vllm_kv_cache(kv_cache_shape, num_layers, width)
        return self._kv

    def _check_kv(self, kv_cache):
        if kv_cache is not None and self._kv is not None:
            assert kv_cache is self._kv, "kv_cache must be the exact cache returned by allocate_kv_cache"

    # ------------------------------------------------------------------
    # Warmup (two-phase: compile everything, then capture traces)
    # ------------------------------------------------------------------

    @staticmethod
    def _warmup_sampling_params(n):
        return SimpleNamespace(
            temperature=[0.0] * n,
            top_k=[1] * n,
            top_p=[1.0] * n,
            seed=[None] * n,
            presence_penalty=[0.0] * n,
            frequency_penalty=[0.0] * n,
            repetition_penalty=[1.0] * n,
            num_logprobs=None,
            enable_log_probs=[False] * n,
        )

    def warmup_model_prefill(self, kv_cache=None, can_sample_on_device=True, enable_trace=False, **kwargs):
        """Run a 128-token prefill through the serving path. Phase 1
        (enable_trace=False) compiles the prefill + prefill-sampler programs;
        phase 2 revisits the same length so the generator captures its
        length-128 prefill trace (all programs already compiled)."""
        self._check_kv(kv_cache)
        g = torch.Generator().manual_seed(7)
        toks = torch.randint(10, 100000, (1, 128), generator=g)
        pt = torch.zeros(1, self.gen.blocks_per_user, dtype=torch.int32)  # block 0 = vLLM null block
        sp = self._warmup_sampling_params(1) if can_sample_on_device else None
        self.prefill_forward(
            tokens=toks,
            page_table=pt,
            kv_cache=self._kv,
            enable_trace=enable_trace,
            prompt_lens=[128],
            start_pos=torch.zeros(1, dtype=torch.int32),
            sampling_params=sp,
            empty_slots=[0],
        )
        if not can_sample_on_device:
            return
        # Also compile the host-logits prefill variant (used when vLLM picks
        # host sampling for a batch) — phase 1 only.
        if not enable_trace:
            self.prefill_forward(
                tokens=toks,
                page_table=pt,
                kv_cache=self._kv,
                enable_trace=False,
                prompt_lens=[128],
                start_pos=torch.zeros(1, dtype=torch.int32),
                sampling_params=None,
                empty_slots=[0],
            )

    def warmup_model_decode(
        self,
        kv_cache=None,
        max_batch_size=None,
        num_blocks=None,
        can_sample_on_device=True,
        enable_trace=False,
        **kwargs,
    ):
        self._check_kv(kv_cache)
        gen = self.gen
        m = self.model
        if not enable_trace:
            # Phase 1: compile every decode-step program with no live capture
            # at risk: model step, split sampler, penalties path, state-slot
            # remap gather. (The wedge invariant: every live capture must
            # postdate every first program compile.)
            logits = m.ttnn_decode_forward(gen.tok_dev, gen.pos_dev, gen.pt_dev)
            m.sample_device(
                logits, k=gen._k_dev, p=gen._p_dev, temp=gen._temp_dev, seeds=gen._seed_dev, tt_out_tok=gen.tok_dev
            )
            self._warm_penalties(logits)
            if self.B > 1:
                self._remap_mamba_slots(torch.arange(self.B))
            ttnn.synchronize_device(self.mesh)
            gen.counters["syncs"] += 1
        else:
            # Phase 2: capture the model + split-sampling decode traces over
            # the persistent inputs (the eager pass inside re-runs already-
            # compiled programs).
            gen._refresh_traces_if_dirty()
            gen._traced_step(sample_on_device=True)
            ttnn.synchronize_device(self.mesh)
            gen.counters["syncs"] += 1
        # Scrub warmup side effects: zero KV/mamba state, park positions.
        m.reset_states()
        gen._write_positions(torch.full((self.B,), -1, dtype=torch.int32))
        gen._write_tokens(torch.zeros(self.B, dtype=torch.int32))
        self._tok_dev_valid = False
        self._slots_prefilled_since_decode = set()
        self._pos_mirror = torch.full((self.B,), -1, dtype=torch.int64)
        gen.reset_counters()
        self.gen.counters.setdefault("state_slot_remaps", 0)
        self.gen.counters.setdefault("penalized_steps", 0)
        logger.info(f"vLLM decode warmup done (enable_trace={enable_trace})")

    def _ensure_penalty_state(self):
        if self._pen_params is not None:
            return
        self._pen.load_device_buffers()
        cfg = self._pen.config
        self._pen_params = PenaltyParams(
            prompt_mask=_materialize(cfg.prompt_mask),
            presence_penalties=_materialize(cfg.presence_penalties),
            frequency_penalties=_materialize(cfg.frequency_penalties),
            repetition_penalties=_materialize(cfg.repetition_penalties),
            inverse_repetition_penalties=_materialize(cfg.inverse_repetition_penalties),
        )
        self._pen_accum = PenaltyAccumulator(
            output_mask=_materialize(cfg.output_mask),
            output_counts=_materialize(cfg.output_counts),
            output_counts_gathered=_materialize(cfg.output_counts_gathered),
        )

    def _warm_penalties(self, logits):
        """Compile the penalties path (128-token history bucket + penalize +
        sample) during phase-1 warmup."""
        self._ensure_penalty_state()
        dummy = torch.full((self._pen_rows, _PENALTY_BUCKET), -1, dtype=torch.int64)
        dummy[:, 0] = 1
        self.gen._note_prefill_shape(1, _PENALTY_BUCKET, "pen_prompt")
        self.gen._note_prefill_shape(1, _PENALTY_BUCKET, "pen_out")
        self._write_penalty_params([0.1] * self.B, [0.1] * self.B, [1.1] * self.B)
        self._pen_params.prompt_mask = ttnn.mul(
            self._pen_params.prompt_mask, 0, output_tensor=self._pen_params.prompt_mask
        )
        self._pen.init_prompt_penalties(self._pen_params, self._pen_accum, dummy)
        self._pen.reset_output_tokens(self._pen_accum, dummy)
        penalized = self._penalize_logits(logits)
        self.model.sample_device(
            penalized,
            k=self.gen._k_dev,
            p=self.gen._p_dev,
            temp=self.gen._temp_dev,
            seeds=self.gen._seed_dev,
            tt_out_tok=self.gen.tok_dev,
        )
        self._write_penalty_params([0.0] * self.B, [0.0] * self.B, [1.0] * self.B)
        self._pen_param_cache = None

    # ------------------------------------------------------------------
    # Prefill
    # ------------------------------------------------------------------

    def prefill_forward(
        self,
        *,
        tokens,
        page_table,
        kv_cache=None,
        enable_trace=True,
        prompt_lens,
        start_pos=None,
        sampling_params=None,
        empty_slots=None,
        **kwargs,
    ):
        """Serving prefill. Runs each request through the generator/model
        low-level prefill (internal 16384-token chunking; logical prompt
        lengths need no alignment), filling vLLM's KV blocks via the passed
        page-table rows and the mamba state slot from ``empty_slots``.

        Returns sampled first tokens (device sampling) or last-position host
        logits ``(B, 1, vocab)`` (host sampling)."""
        self._check_kv(kv_cache)
        gen = self.gen
        tokens = torch.as_tensor(tokens, dtype=torch.long)
        n = tokens.shape[0]
        prompt_lens = [int(x) for x in prompt_lens]
        assert len(prompt_lens) == n
        if start_pos is not None:
            sp0 = torch.as_tensor(start_pos).reshape(-1)
            assert int(sp0.ne(0).sum()) == 0, "chunked-prefill/APC resume unsupported: start_pos must be all zeros"
        if empty_slots is None:
            empty_slots = list(range(n))
        pt = torch.as_tensor(page_table, dtype=torch.int32)
        device_sampling = sampling_params is not None
        if device_sampling and sampling_params.enable_log_probs is not None:
            assert not any(sampling_params.enable_log_probs), "device logprobs unsupported on this 4-device mesh"

        out_tokens = torch.zeros(n, dtype=torch.int32)
        logits_rows = []
        for bi in range(n):
            slot = int(empty_slots[bi])
            pl = prompt_lens[bi]
            assert (
                1 <= pl <= gen.max_tokens_per_user
            ), f"prompt length {pl} outside supported context 1..{gen.max_tokens_per_user}"
            prompt = tokens[bi : bi + 1, :pl]
            row = torch.zeros(1, gen.blocks_per_user, dtype=torch.int32)
            c = min(pt.shape[1], gen.blocks_per_user)
            row[0, :c] = pt[bi, :c]

            row_penalized = device_sampling and (
                float(sampling_params.presence_penalty[bi]) != 0.0
                or float(sampling_params.frequency_penalty[bi]) != 0.0
                or float(sampling_params.repetition_penalty[bi]) != 1.0
            )
            if device_sampling:
                self._write_prefill_sampling_params(sampling_params, bi, pl)

            use_ptrace = (
                device_sampling
                and not row_penalized  # penalties run eagerly on the padded logits
                and gen._prefill_trace_enabled
                and slot == 0
                and pl <= gen._prefill_trace_max_len
                and enable_trace
            )
            if use_ptrace:
                # Generator's traced single-chunk prefill (persistent inputs,
                # sampler writes the dedicated prefill token buffer). Slot-0
                # only: the trace bakes in user slot 0 for the mamba state.
                key_known = (1, pl, "ptrace") in gen._safe_prefill_keys
                gen._note_prefill_shape(1, pl, "ptrace")
                gen._refresh_traces_if_dirty()
                ttnn.copy_host_to_device_tensor(_host_i32(self.mesh, row), gen._pt_row_dev)
                gen.counters["page_table_host_writes"] += 1
                gen._prefill_step_traced(prompt, known=key_known)
                out_tokens[bi] = int(_shard0_to_torch(self._pf_out_tok).reshape(-1)[0].item())
                gen.counters["token_readbacks"] += 1
            else:
                gen._note_prefill_shape(1, pl, "last")
                row_dev = ttnn.from_torch(
                    row,
                    dtype=ttnn.int32,
                    layout=ttnn.ROW_MAJOR_LAYOUT,
                    device=self.mesh,
                    mesh_mapper=ttnn.ReplicateTensorToMesh(self.mesh),
                )
                logits_dev = self.model.prefill_tokens(
                    prompt, page_table_dev=row_dev, user_ids=[slot], return_device_last=True
                )
                if device_sampling:
                    logits_dev = gen._pad_logits_rows(logits_dev)
                    if row_penalized:
                        # Prompt-based penalties for the first sampled token
                        # (no output history yet). The user sits in logits
                        # row 0; penalty params are filled batch-wide with
                        # this user's values.
                        self._write_penalty_params(
                            [float(sampling_params.presence_penalty[bi])] * self.B,
                            [float(sampling_params.frequency_penalty[bi])] * self.B,
                            [float(sampling_params.repetition_penalty[bi])] * self.B,
                        )
                        self._pen_param_cache = None
                        hist = torch.full((self.B, pl), -1, dtype=torch.int64)
                        hist[0, :] = prompt[0]
                        pt_b = self._bucket_tokens(hist, "prompt")
                        self._pen_params.prompt_mask = ttnn.mul(
                            self._pen_params.prompt_mask, 0, output_tensor=self._pen_params.prompt_mask
                        )
                        self._pen.init_prompt_penalties(self._pen_params, self._pen_accum, pt_b)
                        self._pen.reset_output_tokens(self._pen_accum, None)
                        logits_dev = self._penalize_logits(logits_dev)
                    self.model.sample_device(
                        logits_dev,
                        k=self._pf_k,
                        p=self._pf_p,
                        temp=self._pf_temp,
                        seeds=self._pf_seed,
                        tt_out_tok=self._pf_out_tok,
                    )
                    out_tokens[bi] = int(_shard0_to_torch(self._pf_out_tok).reshape(-1)[0].item())
                    gen.counters["token_readbacks"] += 1
                else:
                    host = self.model.logits_to_host(logits_dev)[:1]
                    gen.counters["logit_readbacks"] += 1
                    logits_rows.append(host.reshape(1, 1, -1))
            self._slots_prefilled_since_decode.add(slot)

        if device_sampling:
            return out_tokens
        return torch.cat(logits_rows, dim=0)

    def _write_prefill_sampling_params(self, sampling_params, bi, prompt_len):
        k, p, tscale, greedy = self._row_kpt(sampling_params, bi)
        seed_base = sampling_params.seed[bi]
        if seed_base is None:
            self._unseeded_nonce += 1
            seed = self._unseeded_nonce * 7919 + 13
        else:
            # Deterministic first-token draw: seed + draw position (prompt_len-1),
            # continuing the same stream decode uses (seed + position).
            seed = int(seed_base) + prompt_len - 1
        key = (k, p, tscale, seed if not greedy else 0)
        if key == self._pf_params_cache:
            return
        self._pf_params_cache = key
        mesh = self.mesh
        ttnn.copy_host_to_device_tensor(_host_i32(mesh, torch.full((self.B,), k, dtype=torch.int32)), self._pf_k)
        ttnn.copy_host_to_device_tensor(
            ttnn.from_torch(
                torch.full((self.B,), p).bfloat16(),
                dtype=ttnn.bfloat16,
                layout=ttnn.ROW_MAJOR_LAYOUT,
                mesh_mapper=ttnn.ReplicateTensorToMesh(mesh),
            ),
            self._pf_p,
        )
        ttnn.copy_host_to_device_tensor(
            ttnn.from_torch(
                torch.full((self.B,), tscale).bfloat16(),
                dtype=ttnn.bfloat16,
                layout=ttnn.ROW_MAJOR_LAYOUT,
                mesh_mapper=ttnn.ReplicateTensorToMesh(mesh),
            ),
            self._pf_temp,
        )
        ttnn.copy_host_to_device_tensor(
            _host_u32(self.mesh, torch.full((self.B,), seed & 0x7FFFFFFF, dtype=torch.int32)), self._pf_seed
        )
        self.gen.counters["sampling_param_host_writes"] += 1

    def _row_kpt(self, sampling_params, i):
        """vLLM per-row sampling params -> Sampling1D (k, p, temp_scale, greedy)."""
        temp = float(sampling_params.temperature[i])
        k = int(sampling_params.top_k[i])
        p = float(sampling_params.top_p[i])
        if temp == 0.0:
            return 1, 0.0, 1.0, True
        kmax = self.model.fpol.max_top_k * self._num_devices  # gathered candidate bound (128)
        if k < 1:
            k = kmax  # vLLM: top_k<=0 means "all vocab"; the split sampler bounds it
        return min(k, kmax), p, 1.0 / temp, False

    # ------------------------------------------------------------------
    # Decode
    # ------------------------------------------------------------------

    def decode_forward(
        self,
        *,
        tokens,
        start_pos,
        page_table,
        kv_cache=None,
        enable_trace=True,
        read_from_device=True,
        sampling_params=None,
        prompt_tokens=None,
        output_tokens=None,
        reset_batch=False,
        slot_remap=None,
        **kwargs,
    ):
        if not enable_trace:
            raise ValueError("eager decode is debug-only; serving decode requires the traced path (trace_mode=all)")
        t0 = time.perf_counter() if _TIMING else 0.0
        self._check_kv(kv_cache)
        gen = self.gen
        device_sampling = sampling_params is not None
        host_toks = torch.as_tensor(tokens).reshape(-1).to(torch.int64)
        host_pos = torch.as_tensor(start_pos).reshape(-1).to(torch.int64)
        assert host_toks.shape[0] == self.B and host_pos.shape[0] == self.B

        remap = None
        if slot_remap is not None:
            r = torch.as_tensor(slot_remap, dtype=torch.long).reshape(-1)
            if not torch.equal(r, torch.arange(self.B)):
                remap = r
        if remap is not None:
            self._remap_mamba_slots(remap)

        # Page-table refresh only on real content change (mirror compare).
        pt = self._fit_page_table(page_table)
        if not torch.equal(pt, gen.page_table):
            gen._write_page_table(pt)

        need_sync = (
            reset_batch
            or remap is not None
            or not device_sampling
            or not self._tok_dev_valid
            or bool(self._slots_prefilled_since_decode)
        )
        if need_sync:
            cur_pos = self._sync_tokens_positions(
                host_toks, host_pos, remap, trust_device=device_sampling and self._tok_dev_valid
            )
        else:
            cur_pos = self._pos_mirror.clone()
        self._slots_prefilled_since_decode = set()

        penalized = device_sampling and self._has_penalties(sampling_params)
        if device_sampling:
            self._sync_decode_sampling_params(sampling_params)
            self._maybe_write_seeds(sampling_params, cur_pos)

        t1 = time.perf_counter() if _TIMING else 0.0
        logits_t = gen._traced_step(sample_on_device=device_sampling and not penalized)
        t2 = time.perf_counter() if _TIMING else 0.0
        if penalized:
            self._apply_penalties_and_sample(logits_t, prompt_tokens, output_tokens, sampling_params)

        self._pos_mirror = torch.where(cur_pos >= 0, cur_pos + 1, cur_pos)
        if os.environ.get("NEMOTRON_VLLM_DEBUG"):
            self._debug_step_log(need_sync, reset_batch, remap, cur_pos, sampling_params, device_sampling, penalized)
        if device_sampling:
            self._tok_dev_valid = True
            out = gen.tok_dev
        else:
            self._tok_dev_valid = False
            out = logits_t
        if read_from_device:
            host = self.read_decode_output(out, async_read=False)
            res = self.process_decode_output_host(host, is_tokens=device_sampling)
            if _TIMING:
                self._timing_acc(t0, t1, t2, time.perf_counter(), need_sync)
            return res
        if _TIMING:
            self._timing_acc(t0, t1, t2, time.perf_counter(), need_sync)
        return out

    def _timing_acc(self, t0, t1, t2, t3, need_sync):
        acc = getattr(self, "_tacc", None)
        if acc is None:
            acc = self._tacc = {"n": 0, "prep": 0.0, "submit": 0.0, "read": 0.0, "sync_steps": 0}
        acc["n"] += 1
        acc["prep"] += t1 - t0
        acc["submit"] += t2 - t1
        acc["read"] += t3 - t2
        acc["sync_steps"] += int(need_sync)
        if acc["n"] % 64 == 0:
            n = acc["n"]
            logger.info(
                f"decode timing over {n} steps: prep {acc['prep']/n*1e3:.2f} ms, "
                f"submit {acc['submit']/n*1e3:.2f} ms, read+wait {acc['read']/n*1e3:.2f} ms, "
                f"sync_steps {acc['sync_steps']}"
            )

    def _debug_step_log(self, need_sync, reset_batch, remap, cur_pos, sampling_params, device_sampling, penalized):
        import json

        self._dbg_step = getattr(self, "_dbg_step", 0) + 1
        toks = _shard0_to_torch(self.gen.tok_dev).reshape(-1)[: self.B].tolist()
        seeds = _shard0_to_torch(self.gen._seed_dev).reshape(-1)[: self.B].tolist()
        kk = _shard0_to_torch(self.gen._k_dev).reshape(-1)[: self.B].tolist()
        rec = {
            "step": self._dbg_step,
            "sync": bool(need_sync),
            "reset": bool(reset_batch),
            "remap": remap.tolist() if remap is not None else None,
            "pos": cur_pos.tolist(),
            "sampled_tok": toks,
            "seed_dev": seeds,
            "k_dev": kk,
            "dev_sampling": bool(device_sampling),
            "penalized": bool(penalized),
        }
        with open("/tmp/nemotron_vllm_debug.jsonl", "a") as f:
            f.write(json.dumps(rec) + "\n")

    def _fit_page_table(self, page_table):
        gen = self.gen
        pt = torch.as_tensor(page_table, dtype=torch.int32)
        if pt.dim() == 1:
            pt = pt.reshape(1, -1)
        W = gen.blocks_per_user
        if pt.shape == (self.B, W):
            return pt  # exact serving shape (the steady-state case): no copy
        if pt.shape[1] > W:
            assert bool((pt[:, W:] == 0).all()), "page table wider than the serving geometry with nonzero tail"
        full = torch.zeros(self.B, W, dtype=torch.int32)
        r, c = min(pt.shape[0], self.B), min(pt.shape[1], W)
        full[:r, :c] = pt[:r, :c]
        return full

    def _sync_tokens_positions(self, host_toks, host_pos, remap, *, trust_device):
        """Sync-step (reset/prefill/host-sampled) token+position push. The
        device token is kept for rows whose device position chain is
        continuous with the host view (host may lag one step under async
        scheduling); freshly prefilled rows and discontinuous rows take the
        host values."""
        gen = self.gen
        if trust_device:
            dev_tok = _shard0_to_torch(gen.tok_dev).reshape(-1)[: self.B].to(torch.int64)
            dev_pos = _shard0_to_torch(gen.pos_dev).reshape(-1)[: self.B].to(torch.int64)
            gen.counters["token_readbacks"] += 1
            if remap is not None:
                dev_tok = dev_tok[remap]
                dev_pos = dev_pos[remap]
            fresh = torch.zeros(self.B, dtype=torch.bool)
            if self._slots_prefilled_since_decode:
                for r in range(self.B):
                    s = int(remap[r]) if remap is not None else r
                    if s in self._slots_prefilled_since_decode:
                        fresh[r] = True
            use_dev = ((dev_pos == host_pos) | (dev_pos == host_pos + 1)) & ~fresh & (host_pos >= 0)
            toks = torch.where(use_dev, dev_tok, host_toks)
            pos = torch.where(use_dev, dev_pos, host_pos)
        else:
            toks, pos = host_toks, host_pos
        gen._write_tokens(toks)
        gen._write_positions(pos.to(torch.int32))
        return pos

    def _sync_decode_sampling_params(self, sampling_params):
        rows = [self._row_kpt(sampling_params, i) for i in range(self.B)]
        key = tuple(rows)
        if key == self._decode_params_cache:
            return
        self._decode_params_cache = key
        gen = self.gen
        mesh = self.mesh
        k = torch.tensor([r[0] for r in rows], dtype=torch.int32)
        p = torch.tensor([r[1] for r in rows])
        t = torch.tensor([r[2] for r in rows])
        ttnn.copy_host_to_device_tensor(_host_i32(mesh, k), gen._k_dev)
        ttnn.copy_host_to_device_tensor(
            ttnn.from_torch(
                p.bfloat16(),
                dtype=ttnn.bfloat16,
                layout=ttnn.ROW_MAJOR_LAYOUT,
                mesh_mapper=ttnn.ReplicateTensorToMesh(mesh),
            ),
            gen._p_dev,
        )
        ttnn.copy_host_to_device_tensor(
            ttnn.from_torch(
                t.bfloat16(),
                dtype=ttnn.bfloat16,
                layout=ttnn.ROW_MAJOR_LAYOUT,
                mesh_mapper=ttnn.ReplicateTensorToMesh(mesh),
            ),
            gen._temp_dev,
        )
        gen.counters["sampling_param_host_writes"] += 1

    def _maybe_write_seeds(self, sampling_params, cur_pos):
        """Per-step seed refresh for explicitly sampled rows only (greedy
        batches skip it entirely). Seeded rows draw seed+position so the
        stream is reproducible across runs and batch slots."""
        any_sampled = any(float(sampling_params.temperature[i]) != 0.0 for i in range(self.B))
        if not any_sampled:
            return
        seeds = torch.zeros(self.B, dtype=torch.int64)
        for i in range(self.B):
            base = sampling_params.seed[i]
            if base is None:
                self._unseeded_nonce += 1
                seeds[i] = self._unseeded_nonce * 7919 + i
            else:
                seeds[i] = int(base) + max(int(cur_pos[i]), 0)
        ttnn.copy_host_to_device_tensor(_host_u32(self.mesh, (seeds & 0x7FFFFFFF).to(torch.int32)), self.gen._seed_dev)
        self.gen.counters["seed_host_writes"] += 1

    @staticmethod
    def _has_penalties(sampling_params):
        return (
            any(float(x) != 0.0 for x in sampling_params.presence_penalty)
            or any(float(x) != 0.0 for x in sampling_params.frequency_penalty)
            or any(float(x) != 1.0 for x in sampling_params.repetition_penalty)
        )

    def _write_penalty_params(self, presence, frequency, repetition):
        self._ensure_penalty_state()
        mesh = self.mesh

        def _push(vals, neutral, target):
            full = torch.full((self._pen_rows, 1), neutral, dtype=torch.float32)
            full[: len(vals), 0] = torch.tensor(vals, dtype=torch.float32)
            ttnn.copy_host_to_device_tensor(
                ttnn.from_torch(
                    full,
                    dtype=ttnn.bfloat16,
                    layout=ttnn.TILE_LAYOUT,
                    mesh_mapper=ttnn.ReplicateTensorToMesh(mesh),
                ),
                target,
            )

        _push(presence, 0.0, self._pen_params.presence_penalties)
        _push(frequency, 0.0, self._pen_params.frequency_penalties)
        _push(repetition, 1.0, self._pen_params.repetition_penalties)
        _push([1.0 / max(float(r), 1e-3) for r in repetition], 1.0, self._pen_params.inverse_repetition_penalties)

    def _bucket_tokens(self, t, kind):
        """Pad a (B, N) int history to (pen_rows, fixed-width bucket) with -1
        padding and register novel buckets as trace-dirty shape keys."""
        if t is None:
            return None
        t = torch.as_tensor(t, dtype=torch.int64)
        if t.dim() == 1:
            t = t.reshape(1, -1)
        W = _bucket_width(max(t.shape[1], 1))
        out = torch.full((self._pen_rows, W), -1, dtype=torch.int64)
        r, c = min(t.shape[0], self._pen_rows), min(t.shape[1], W)
        out[:r, :c] = t[:r, :c]
        self.gen._note_prefill_shape(1, W, f"pen_{kind}")
        return out

    def _penalize_logits(self, logits):
        """Run Penalties1D over tile-aligned (pen_rows) logits and slice back
        to the serving batch rows."""
        vlocal = logits.shape[-1]
        rows = logits.shape[2]
        x = logits
        if rows < self._pen_rows:
            x = ttnn.pad(x, [(0, 0), (0, 0), (0, self._pen_rows - rows), (0, 0)], value=0.0)
        x = self._pen.decode_forward(x, self._pen_params, self._pen_accum)
        if rows < self._pen_rows:
            x = ttnn.slice(x, (0, 0, 0, 0), (1, 1, rows, vlocal))
        return x

    def _apply_penalties_and_sample(self, logits_t, prompt_tokens, output_tokens, sampling_params):
        """On-device penalties (shared Penalties1D) + the same Sampling1D
        sampler, run eagerly against the model-trace logits. History masks are
        re-initialized each penalized step from vLLM's authoritative
        prompt/output history (penalized steps are never overlapped, so the
        host history is fresh)."""
        self._ensure_penalty_state()
        gen = self.gen
        self._write_penalty_params(
            [float(x) for x in sampling_params.presence_penalty],
            [float(x) for x in sampling_params.frequency_penalty],
            [float(x) for x in sampling_params.repetition_penalty],
        )
        pt_b = self._bucket_tokens(prompt_tokens, "prompt")
        ot = torch.as_tensor(output_tokens, dtype=torch.int64) if output_tokens is not None else None
        has_output = ot is not None and bool((ot != -1).any())
        ot_b = self._bucket_tokens(ot, "out") if has_output else None
        self._pen_params.prompt_mask = ttnn.mul(
            self._pen_params.prompt_mask, 0, output_tensor=self._pen_params.prompt_mask
        )
        if pt_b is not None:
            self._pen.init_prompt_penalties(self._pen_params, self._pen_accum, pt_b)
        self._pen.reset_output_tokens(self._pen_accum, ot_b)
        penalized = self._penalize_logits(logits_t)
        self.model.sample_device(
            penalized,
            k=gen._k_dev,
            p=gen._p_dev,
            temp=gen._temp_dev,
            seeds=gen._seed_dev,
            tt_out_tok=gen.tok_dev,
        )
        gen.counters["penalized_steps"] += 1

    def _remap_mamba_slots(self, remap):
        """Row-condense remap: per-slot recurrent state follows the request.
        Gather conv/SSM state along the batch dim (programs compiled during
        warmup phase 1) and copy back into the persistent buffers the decode
        trace reads/updates."""
        for layer in self.model.mamba_layers:
            mixer = layer.mixer
            for t in (mixer.conv_state, mixer.ssm_state):
                shape = t.shape
                parts = [ttnn.slice(t, (int(s), 0, 0, 0), (int(s) + 1, shape[1], shape[2], shape[3])) for s in remap]
                g = parts[0] if len(parts) == 1 else ttnn.concat(parts, dim=0)
                ttnn.copy(g, t)
                if len(parts) > 1:
                    ttnn.deallocate(g)
                for p in parts:
                    ttnn.deallocate(p)
        self.gen.counters["state_slot_remaps"] += 1

    # ------------------------------------------------------------------
    # Async decode split: deferred read + host formatting
    # ------------------------------------------------------------------

    def read_decode_output(self, tt_out, async_read=False):
        if async_read:
            host = tt_out.cpu(blocking=False)
            event = ttnn.record_event(self.mesh, 0)
            return host, [event]
        return tt_out.cpu(blocking=True)

    def process_decode_output_host(self, tt_out, is_tokens=False):
        if is_tokens:
            tok = _shard0_to_torch(tt_out).reshape(-1)[: self.B]
            return tok.to(torch.int32)
        # Host-sampling mode: vocab-sharded logits -> (B, 1, vocab) float32.
        parts = [ttnn.to_torch(s).float() for s in ttnn.get_device_tensors(tt_out)]
        logits = torch.cat(parts, dim=-1).reshape(-1, self.model.vocab)
        return logits[: self.B].reshape(self.B, 1, self.model.vocab)
