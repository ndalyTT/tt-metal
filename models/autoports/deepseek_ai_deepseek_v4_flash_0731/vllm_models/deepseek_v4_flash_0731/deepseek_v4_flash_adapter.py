"""vLLM TT plugin bridge for the qualified QuietBox2 deployment.

The plugin discovers this bundle through EXTRA_MODELS_DIR and registers
TTDeepseekV4ForCausalLM without requiring a vllm-tt-plugin source change.
The underlying model owns its heterogeneous paged caches; vLLM owns request
admission and supplies tokens/positions, but its uniform block table is not a
device-cache allocation contract for this model.

This first production policy is deliberately batch-one and on-device-sampling
only. Those constraints match the capacity/quality qualification and prevent
the bridge from silently advertising an untested scheduling mode.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import torch
from vllm.v1.kv_cache_interface import FullAttentionSpec, KVCacheSpec

import ttnn
from models.autoports.deepseek_ai_deepseek_v4_flash_0731.tt.generator import Generator
from models.autoports.deepseek_ai_deepseek_v4_flash_0731.tt.model import (
    FULL_LAYER_INDICES,
    QUIETBOX2_CONTEXT,
    STREAMING_PREFILL_BLOCK_SIZE,
    DeepSeekV4FlashModel,
)
from models.autoports.deepseek_ai_deepseek_v4_flash_0731.tt.multichip_decoder import (
    QUIETBOX2_SELECTIVE_BFP4_POLICY,
    TARGET_MESH_SHAPE,
)

CHECKPOINT_ENV = "DEEPSEEK_V4_FLASH_HF_MODEL"
SUPPORTED_OPTIMIZATIONS = (None, "performance", "accuracy")
PROGRAM_CACHE_PROMPT_SHAPES = 1


def _single_value(value: Any, *, name: str) -> int:
    tensor = torch.as_tensor(value).reshape(-1)
    if tensor.numel() != 1:
        raise ValueError(f"{name} requires one active request, got {tensor.numel()}")
    return int(tensor[0].item())


def _prefill_start_position(value: Any) -> int:
    """Return the plugin's one start position for the qualified batch-one request."""

    if value is None:
        return 0
    return _single_value(value, name="prefill start_pos")


def _checkpoint_path(hf_config: Any) -> Path:
    configured = os.environ.get(CHECKPOINT_ENV)
    candidate = configured or getattr(hf_config, "_name_or_path", None)
    if not candidate:
        raise ValueError(f"set {CHECKPOINT_ENV} to the local DeepSeek-V4-Flash-0731 checkpoint")
    path = Path(candidate).expanduser().resolve()
    if not (path / "config.json").is_file():
        raise ValueError(f"DeepSeek checkpoint is missing config.json: {path}")
    return path


class DeepseekV4ForCausalLM:
    """Batch-one vLLM facade around the all-resident mixed-BFP2 generator."""

    model_capabilities = {
        "supports_prefix_caching": False,
        "supports_async_decode": False,
        "supports_sample_on_device": True,
    }

    def __init__(self, model: DeepSeekV4FlashModel) -> None:
        self.model = model
        self.generator = Generator(model, default_sampling_mode="device")
        self._token_buffer: ttnn.Tensor | None = None
        self._active_position: int | None = None
        self._has_request = False
        self._kv_cache_contract: dict[str, Any] | None = None
        self._program_cache_prompt_lengths: set[int] = set()

    @classmethod
    def get_max_tokens_all_users(
        cls,
        *,
        max_model_len: int | None = None,
        max_num_seqs: int | None = None,
        tt_data_parallel: int = 1,
        **_: Any,
    ) -> int:
        if max_model_len is not None and int(max_model_len) != QUIETBOX2_CONTEXT:
            raise ValueError(
                "DeepSeek-V4-Flash QuietBox2 vLLM deployment requires "
                f"max_model_len={QUIETBOX2_CONTEXT}, got {max_model_len}"
            )
        if max_num_seqs is not None and int(max_num_seqs) != 1:
            raise ValueError("DeepSeek-V4-Flash QuietBox2 vLLM deployment requires max_num_seqs=1")
        if int(tt_data_parallel) != 1:
            raise ValueError("DeepSeek-V4-Flash uses the full mesh as TP4; vLLM DP must be 1")
        return QUIETBOX2_CONTEXT

    @classmethod
    def get_kv_cache_spec(cls, vllm_config: Any) -> dict[str, KVCacheSpec]:
        """Publish only the scheduler's logical block-table contract.

        DeepSeek V4 mixes sliding, compressed, and heavily compressed
        attention while the TT model owns those heterogeneous physical cache
        banks.  vLLM still needs one logical block table for batch-one request
        admission.  A uniform sentinel spec supplies that table without asking
        the plugin's generic MLA path to infer or allocate duplicate caches.
        The shape is intentionally scheduler-only; ``allocate_kv_cache`` below
        records it and returns the already-resident model-owned cache contract.
        """

        model_config = vllm_config.model_config
        cache_config = vllm_config.cache_config
        parallel_config = vllm_config.parallel_config
        return {
            "model_owned_cache": FullAttentionSpec(
                block_size=int(cache_config.block_size),
                num_kv_heads=int(model_config.get_num_kv_heads(parallel_config)),
                head_size=int(model_config.get_head_size()),
                dtype=model_config.dtype,
                sliding_window=None,
            )
        }

    @classmethod
    def initialize_vllm_model(
        cls,
        hf_config: Any,
        mesh_device: ttnn.MeshDevice,
        max_batch_size: int,
        max_seq_len: int,
        tt_data_parallel: int = 1,
        optimizations: str | None = None,
        **_: Any,
    ) -> "DeepseekV4ForCausalLM":
        if tuple(mesh_device.shape) != TARGET_MESH_SHAPE or mesh_device.get_num_devices() != 4:
            raise ValueError(
                "DeepSeek-V4-Flash requires the complete 4x1 QuietBox2 mesh, "
                f"got shape={tuple(mesh_device.shape)} devices={mesh_device.get_num_devices()}"
            )
        if int(max_batch_size) != 1:
            raise ValueError(f"qualified deployment requires max_batch_size=1, got {max_batch_size}")
        if int(max_seq_len) != QUIETBOX2_CONTEXT:
            raise ValueError(f"qualified deployment requires max_seq_len={QUIETBOX2_CONTEXT}, got {max_seq_len}")
        if int(tt_data_parallel) != 1:
            raise ValueError("qualified deployment uses internal TP4 and vLLM data parallel size 1")
        if optimizations not in SUPPORTED_OPTIMIZATIONS:
            raise ValueError(f"unsupported optimizations={optimizations!r}; expected one of {SUPPORTED_OPTIMIZATIONS}")
        model = DeepSeekV4FlashModel.from_checkpoint(
            _checkpoint_path(hf_config),
            mesh_device,
            max_context=QUIETBOX2_CONTEXT,
            max_batch_size=1,
            layer_indices=FULL_LAYER_INDICES,
            deployment_mode=QUIETBOX2_SELECTIVE_BFP4_POLICY,
        )
        return cls(model)

    @property
    def cache_path(self) -> None:
        # The model is constructed from local official safetensors and owns the
        # resulting TT tensors; no second vLLM weight-cache path is used.
        return None

    def allocate_kv_cache(self, kv_cache_shape: Any, dtype: Any, num_layers: int):
        """Accept vLLM's scheduler contract without allocating duplicate cache.

        The model already owns all local/compressed/indexer cache banks at the
        exact 131,072-token deployment context. The returned object is opaque
        to the plugin and is handed back to this bridge on every call.
        """

        if int(num_layers) != len(FULL_LAYER_INDICES):
            raise ValueError(f"vLLM requested {num_layers} cache layers; expected {len(FULL_LAYER_INDICES)}")
        self._kv_cache_contract = {
            "scheduler_shape": tuple(int(value) for value in kv_cache_shape),
            "scheduler_dtype": dtype,
            "model_owned": True,
            "max_context": QUIETBOX2_CONTEXT,
        }
        return self._kv_cache_contract

    def warmup_model_prefill(self, **_: Any) -> None:
        # The first real prompt compiles its exact ISL shape. Generic plugin
        # warmup would duplicate a full 43-layer pass and cannot cover all ISLs.
        return None

    def warmup_model_decode(self, **_: Any) -> None:
        # Decode capture is initialized from the first sampled prefill token so
        # token/position/sampler state all have production addresses.
        return None

    @staticmethod
    def _require_device_sampling(sampling_params: Any) -> None:
        if sampling_params is None:
            raise ValueError(
                "DeepSeek-V4-Flash vLLM bridge requires a device-sampling-compatible request; "
                "structured output, min_tokens, and host-only logits processors are unsupported"
            )

    @staticmethod
    def _validate_slot(values: Any, *, name: str) -> None:
        if values is None:
            return
        values = torch.as_tensor(values).reshape(-1)
        if values.numel() != 1 or int(values[0].item()) != 0:
            raise ValueError(f"{name} must identify the only qualified slot 0")

    def _reset_for_new_request(self) -> None:
        """Release request-local traces without zeroing the model-owned cache.

        A fresh prefill overwrites every KV position that the new request can
        read, so zeroing the full 131K cache here only adds request-boundary
        latency. Program-cache lifetime is managed separately because its
        all-gather semaphores have a different, bounded resource contract.
        """

        self.generator.release_decode_trace()
        self._token_buffer = None
        self._active_position = None
        self._has_request = False

    def _reserve_program_cache_for_prompt(self, prompt_len: int) -> None:
        """Bound shape-specific all-gather semaphores without long-prompt clears.

        Each distinct exact prefill length retains one 2 KiB-aligned global
        semaphore allocation while its program remains cached. Long prompts
        execute only fixed 128-token blocks, so all qualified benchmark and
        Terminal-Bench requests reuse shape 128 in the server's working 2 KiB
        L1_SMALL region. Exact short prompts clear only when switching shapes.
        """

        prefill_shape = min(prompt_len, STREAMING_PREFILL_BLOCK_SIZE)
        if prefill_shape in self._program_cache_prompt_lengths:
            return
        if len(self._program_cache_prompt_lengths) >= PROGRAM_CACHE_PROMPT_SHAPES:
            self.model.mesh_device.clear_program_cache()
            self._program_cache_prompt_lengths.clear()
        self._program_cache_prompt_lengths.add(prefill_shape)

    def prefill_forward(
        self,
        *,
        tokens: torch.Tensor,
        prompt_lens: list[int],
        sampling_params: Any = None,
        start_pos: Any = None,
        empty_slots: Any = None,
        **_: Any,
    ) -> torch.Tensor:
        self._require_device_sampling(sampling_params)
        if tokens.ndim != 2 or tokens.shape[0] != 1:
            raise ValueError(f"prefill requires tokens shaped [1, S], got {tuple(tokens.shape)}")
        if len(prompt_lens) != 1:
            raise ValueError(f"prefill requires one prompt length, got {prompt_lens}")
        prompt_len = int(prompt_lens[0])
        if not 0 < prompt_len <= QUIETBOX2_CONTEXT:
            raise ValueError(f"prompt length {prompt_len} is outside the deployment context")
        prefill_start = _prefill_start_position(start_pos)
        self._validate_slot(empty_slots, name="empty_slots")

        # vllm-tt-plugin 0.1.0 classifies a normal running decode as prefill:
        # its continuation test compares num_computed_tokens with the complete
        # prompt-plus-output history, which is always one token ahead. Preserve
        # the plugin checkout unchanged, but recognize only that exact
        # sequential one-token shape and route it into the already-qualified
        # traced decode path. A real chunk/prefix continuation remains closed.
        if prefill_start != 0:
            if not self._has_request or self._active_position is None:
                raise ValueError("nonzero prefill start requires an active request")
            if prefill_start != self._active_position:
                raise ValueError(
                    f"non-sequential prefill continuation {prefill_start}; expected {self._active_position}"
                )
            if prompt_len != prefill_start + 1:
                raise ValueError(
                    "prefix caching/chunked prefill is not supported; "
                    "only the plugin's one-token sequential decode continuation is accepted"
                )
            return self.decode_forward(
                tokens=tokens[0, prefill_start:prompt_len],
                start_pos=torch.tensor([prefill_start], dtype=torch.int32),
                sampling_params=sampling_params,
            )

        if self._has_request:
            self._reset_for_new_request()
        self._reserve_program_cache_for_prompt(prompt_len)
        self.generator.set_sampling_params(sampling_params)
        prompt = tokens[0, :prompt_len].to(torch.int64)
        state = self.generator.prepare_prefill(
            prompt,
            prompt_lengths=[prompt_len],
            slot_ids=[0],
        )
        logits = self.generator.prefill_forward(state)
        token, self._token_buffer = self.generator.sample_prefill(
            logits,
            prompt_token_ids=prompt,
            slot=0,
            sampling_mode="device",
        )
        self._active_position = prompt_len
        self._has_request = True
        return torch.tensor([token], dtype=torch.int64)

    def decode_forward(
        self,
        *,
        tokens: torch.Tensor,
        start_pos: Any,
        sampling_params: Any = None,
        slot_remap: Any = None,
        read_from_device: bool = True,
        **_: Any,
    ) -> torch.Tensor:
        del read_from_device
        self._require_device_sampling(sampling_params)
        if not self._has_request or self._token_buffer is None:
            raise RuntimeError("decode requires a successful prefill for the active request")
        if tokens.numel() != 1:
            raise ValueError(f"decode requires one token, got shape {tuple(tokens.shape)}")
        self._validate_slot(slot_remap, name="slot_remap")
        position = _single_value(start_pos, name="start_pos")
        if position != self._active_position:
            raise ValueError(f"non-sequential decode position {position}; expected {self._active_position}")
        if self.generator.decode_state is None:
            self.generator.prepare_decode_trace(
                self._token_buffer,
                current_position=position,
                slot=0,
                sampling_mode="device",
                page_table_version="model-owned-identity",
            )
        token = self.generator.decode_trace_step(read_token=True)
        assert token is not None
        self._active_position = position + 1
        return torch.tensor([token], dtype=torch.int64)

    def read_decode_output(self, tt_out: torch.Tensor, async_read: bool = False):
        if not isinstance(tt_out, torch.Tensor):
            raise TypeError(f"expected host token tensor, got {type(tt_out)}")
        return (tt_out, []) if async_read else tt_out
