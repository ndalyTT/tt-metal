"""Full autoregressive TTNN model for DeepSeek-V4-Flash-0731.

The production path is deliberately narrow: a complete four-p300c tensor-
parallel mesh, the evidence-selected :class:`MultichipDecoder` for every
backbone layer, BF16 replicated residual streams between layers, BFP8 paged
caches, and a vocab-sharded terminal projection.  There is no layer streaming,
single-device, replicated-weight, or host-compute fallback in this module.

The stock-precision, 1M-context model cannot physically fit this target.
:func:`estimate_full_model_capacity` records that exact lower bound and
``from_checkpoint`` fails before loading stock weights.  QuietBox2 production
admission preserves all 43 layers, batch one, the exact 131,072-token benchmark
context, routed down/shared experts in BFP4_B, and two shared RoPE variants.
The vLLM-selected policy retains routed gate/up in BFP4_B for eight
sensitivity-selected layers and uses BFP2_B for the other 35.  The older
all-BFP2 policy remains explicit for reproducibility.  Reduced-layer
construction remains probe-only and is rejected by the production generator.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping, Sequence

import torch
from loguru import logger

import ttnn
from models.common.lightweightmodule import LightweightModule
from models.common.modules.embedding.embedding_1d import Embedding1D, Embedding1DConfig
from models.common.modules.lazy_weight import LazyWeight
from models.common.modules.lm_head.lm_head_1d import LMHead1D, LMHead1DConfig

from ..checkpoint import CheckpointIndex, LayerCheckpoint
from ..config import DeepSeekV4FlashConfig, physical_row_lut
from .functional_decoder import BatchedPrefillPlan, PagedTensor, PrefillPlan
from .multichip_decoder import (
    CCL_NUM_LINKS,
    QUIETBOX2_MIXED_BFP2_POLICY,
    QUIETBOX2_SELECTIVE_BFP4_LAYERS,
    QUIETBOX2_SELECTIVE_BFP4_POLICY,
    STOCK_PRECISION_POLICY,
    TARGET_MESH_SHAPE,
    TP_AXIS,
    TP_DEGREE,
    MultichipDecoder,
    multichip_cache_bytes,
)
from .optimized_decoder import streamwise_hc_collapse

# These are the selected-layout figures audited in
# doc/multichip_decoder/capacity_weights.csv.  They include the current
# per-layer RoPE residency and every accepted duplicate decode layout.
USABLE_P300C_DRAM_BYTES_PER_DEVICE = 33_910_295_552
FULL_DECODER_WEIGHT_BYTES_PER_DEVICE = 53_167_682_048
QUIETBOX2_CONTEXT = 131_072
STREAMING_PREFILL_BLOCK_SIZE = 128
# HCA and CSA workspaces change shape as the logical context grows. TTNN's
# program cache therefore gains context-specific entries even though the input
# block itself stays fixed at 128 tokens. Bound those entries before they can
# consume the selected policy's runtime DRAM margin. Clearing every 64 blocks
# limits one cache epoch to 8,192 prompt tokens.
STREAMING_PREFILL_PROGRAM_CACHE_BLOCKS = 64
QUIETBOX2_QUANTIZED_WEIGHTS_EXCLUDING_ROPE_PER_DEVICE = 30_082_144_768
QUIETBOX2_SHARED_ROPE_BYTES_PER_DEVICE = 67_110_912
QUIETBOX2_QUANTIZED_DECODER_WEIGHT_BYTES_PER_DEVICE = (
    QUIETBOX2_QUANTIZED_WEIGHTS_EXCLUDING_ROPE_PER_DEVICE + QUIETBOX2_SHARED_ROPE_BYTES_PER_DEVICE
)
QUIETBOX2_BFP4_UPGRADE_BYTES_PER_LAYER_PER_DEVICE = 268_435_456
QUIETBOX2_SELECTIVE_BFP4_DECODER_WEIGHT_BYTES_PER_DEVICE = (
    QUIETBOX2_QUANTIZED_DECODER_WEIGHT_BYTES_PER_DEVICE
    + len(QUIETBOX2_SELECTIVE_BFP4_LAYERS) * QUIETBOX2_BFP4_UPGRADE_BYTES_PER_LAYER_PER_DEVICE
)
FULL_DECODE_CONSTANT_BYTES_PER_DEVICE = 45_545_632
EMBEDDING_BYTES_PER_DEVICE = 264_765_440
LM_HEAD_BYTES_PER_DEVICE = 264_765_440
FINAL_NORM_BYTES_PER_DEVICE = 262_144
HYPER_HEAD_BYTES_PER_DEVICE = 2_105_344
TERMINAL_WEIGHT_BYTES_PER_DEVICE = (
    EMBEDDING_BYTES_PER_DEVICE + LM_HEAD_BYTES_PER_DEVICE + FINAL_NORM_BYTES_PER_DEVICE + HYPER_HEAD_BYTES_PER_DEVICE
)

FULL_LAYER_INDICES = tuple(range(DeepSeekV4FlashConfig().num_hidden_layers))
REPRESENTATIVE_LAYER_INDICES = (0, 2, 3, 4)
LM_HEAD_LOCAL_SPLIT_COLUMNS = 8192
EXPERIMENTAL_POLICY_ENV_PREFIX = "DSV4_"


def _prefill_execution_length(prompt_length: int) -> int:
    """Round long prompts to the fixed streaming-block shape."""

    if not 1 <= prompt_length <= QUIETBOX2_CONTEXT:
        raise ValueError(f"prompt length {prompt_length} outside deployment context")
    if prompt_length <= STREAMING_PREFILL_BLOCK_SIZE:
        return prompt_length
    return (
        (prompt_length + STREAMING_PREFILL_BLOCK_SIZE - 1)
        // STREAMING_PREFILL_BLOCK_SIZE
        * STREAMING_PREFILL_BLOCK_SIZE
    )


def _should_clear_streaming_program_cache(completed_blocks: int, total_blocks: int) -> bool:
    """Return whether a nonterminal streaming-prefill cache epoch is complete."""

    if not 1 <= completed_blocks <= total_blocks:
        raise ValueError(f"completed blocks {completed_blocks} outside [1, {total_blocks}]")
    return (
        completed_blocks < total_blocks
        and completed_blocks % STREAMING_PREFILL_PROGRAM_CACHE_BLOCKS == 0
    )


def active_experimental_policy_overrides() -> tuple[str, ...]:
    """Return decoder experiment selectors that would change deployment policy."""

    return tuple(sorted(name for name in os.environ if name.startswith(EXPERIMENTAL_POLICY_ENV_PREFIX)))


def require_locked_deployment_policy() -> None:
    """Fail closed when an experiment selector could alter the qualified graph."""

    overrides = active_experimental_policy_overrides()
    if overrides:
        raise RuntimeError(
            "DeepSeek-V4-Flash full-model deployment requires the qualified no-override policy; "
            f"unset experimental environment variables: {', '.join(overrides)}"
        )


def require_selected_decoder_policy(
    layers: Sequence[MultichipDecoder],
    *,
    deployment_mode: str = STOCK_PRECISION_POLICY,
    moe_compute_profile: str = "lofi",
    dense_compute_profile: str = "lofi",
) -> None:
    """Validate immutable layer provenance before accepting a direct model build."""

    expected = {
        "optimization_profile": "optimized",
        "ccl_dtype": "bf16",
        "topology": "grouped_o_a_split_shared_dram",
        "qr_projection": "separate",
        "residual_layout": "replicated",
        "attention_ccl_placement": "post_matmul_allreduce",
        "moe_projection": "packed",
        "deployment_precision": deployment_mode,
        "moe_compute_profile": moe_compute_profile,
        "dense_compute_profile": dense_compute_profile,
    }
    failures = []
    for position, layer in enumerate(layers):
        overrides = tuple(getattr(layer, "experimental_policy_overrides", ()))
        actual = {
            "optimization_profile": getattr(getattr(layer, "optimization_policy", None), "name", None),
            "ccl_dtype": getattr(layer, "ccl_dtype", None),
            "topology": getattr(layer, "topology_experiment", None),
            "qr_projection": getattr(layer, "qr_projection_experiment", None),
            "residual_layout": getattr(layer, "residual_layout", None),
            "attention_ccl_placement": getattr(layer, "attention_ccl_placement", None),
            "moe_projection": getattr(getattr(layer, "moe", None), "projection_experiment", None),
            "deployment_precision": getattr(layer, "deployment_precision", None),
            "moe_compute_profile": getattr(layer, "moe_compute_profile", None),
            "dense_compute_profile": getattr(layer, "dense_compute_profile", None),
        }
        if overrides or actual != expected:
            failures.append(f"layer[{position}] overrides={overrides} policy={actual}")
    if failures:
        raise RuntimeError(
            "DeepSeek-V4-Flash full-model layers do not match the qualified immutable decoder policy: "
            + "; ".join(failures)
        )


class FullModelCapacityError(RuntimeError):
    """Raised when the selected all-resident full model cannot fit target DRAM."""


@dataclass(frozen=True)
class FullModelCapacity:
    """Exact selected-layout capacity estimate for one TP rank."""

    usable_bytes_per_device: int
    decoder_weight_bytes_per_device: int
    kv_cache_bytes_per_device: int
    decode_constant_bytes_per_device: int
    terminal_weight_bytes_per_device: int
    required_bytes_per_device: int
    over_budget_bytes_per_device: int
    max_context: int
    max_batch_size: int
    layer_count: int
    deployment_mode: str

    @property
    def fits(self) -> bool:
        return self.over_budget_bytes_per_device <= 0


def estimate_full_model_capacity(
    *,
    config: DeepSeekV4FlashConfig | None = None,
    max_context: int | None = None,
    max_batch_size: int = 1,
    deployment_mode: str = STOCK_PRECISION_POLICY,
) -> FullModelCapacity:
    """Return the selected full-stack lower bound without touching a device.

    Decoder weights and constants are the checked exact full-context values.
    Cache bytes are recomputed from the implementation's physical page geometry
    for the requested context and multiplied by independent batch lanes.
    Activations, trace buffers, sampler state, scratch, and allocator slack are
    intentionally excluded, so a failure is a hard physical impossibility.
    """

    c = DeepSeekV4FlashConfig() if config is None else config
    c.validate()
    quietbox_policies = {
        QUIETBOX2_MIXED_BFP2_POLICY,
        QUIETBOX2_SELECTIVE_BFP4_POLICY,
    }
    if deployment_mode not in {STOCK_PRECISION_POLICY, *quietbox_policies}:
        raise ValueError(f"unknown deployment mode {deployment_mode!r}")
    default_context = QUIETBOX2_CONTEXT if deployment_mode in quietbox_policies else c.max_position_embeddings
    context = default_context if max_context is None else int(max_context)
    if not 1 <= context <= c.max_position_embeddings:
        raise ValueError(f"max_context must be in [1, {c.max_position_embeddings}], got {context}")
    if max_batch_size <= 0:
        raise ValueError(f"max_batch_size must be positive, got {max_batch_size}")
    cache = sum(multichip_cache_bytes(c, layer_idx, context) for layer_idx in FULL_LAYER_INDICES)
    cache *= max_batch_size
    if deployment_mode == QUIETBOX2_MIXED_BFP2_POLICY:
        decoder_weights = QUIETBOX2_QUANTIZED_DECODER_WEIGHT_BYTES_PER_DEVICE
    elif deployment_mode == QUIETBOX2_SELECTIVE_BFP4_POLICY:
        decoder_weights = QUIETBOX2_SELECTIVE_BFP4_DECODER_WEIGHT_BYTES_PER_DEVICE
    else:
        decoder_weights = FULL_DECODER_WEIGHT_BYTES_PER_DEVICE
    required = decoder_weights + cache + FULL_DECODE_CONSTANT_BYTES_PER_DEVICE + TERMINAL_WEIGHT_BYTES_PER_DEVICE
    return FullModelCapacity(
        usable_bytes_per_device=USABLE_P300C_DRAM_BYTES_PER_DEVICE,
        decoder_weight_bytes_per_device=decoder_weights,
        kv_cache_bytes_per_device=cache,
        decode_constant_bytes_per_device=FULL_DECODE_CONSTANT_BYTES_PER_DEVICE,
        terminal_weight_bytes_per_device=TERMINAL_WEIGHT_BYTES_PER_DEVICE,
        required_bytes_per_device=required,
        over_budget_bytes_per_device=required - USABLE_P300C_DRAM_BYTES_PER_DEVICE,
        max_context=context,
        max_batch_size=max_batch_size,
        layer_count=c.num_hidden_layers,
        deployment_mode=deployment_mode,
    )


@dataclass(frozen=True)
class TerminalHostWeights:
    embedding: torch.Tensor
    hyper_head_fn: torch.Tensor
    hyper_head_base: torch.Tensor
    hyper_head_scale: torch.Tensor
    final_norm: torch.Tensor
    lm_head: torch.Tensor


def load_terminal_weights(checkpoint_root: str | Path, config: DeepSeekV4FlashConfig) -> TerminalHostWeights:
    """Read and validate the six non-decoder tensors in the base HF path."""

    index = CheckpointIndex.open(checkpoint_root)
    keys = ("embed.weight", "hc_head_fn", "hc_head_base", "hc_head_scale", "norm.weight", "head.weight")
    raw = index.read_many(keys)
    expected = {
        "embed.weight": (config.vocab_size, config.hidden_size),
        "hc_head_fn": (config.hc_mult, config.hc_width),
        "hc_head_base": (config.hc_mult,),
        "hc_head_scale": (1,),
        "norm.weight": (config.hidden_size,),
        "head.weight": (config.vocab_size, config.hidden_size),
    }
    mismatches = [
        f"{key}: {tuple(raw[key].shape)} != {shape}"
        for key, shape in expected.items()
        if tuple(raw[key].shape) != shape
    ]
    if mismatches:
        raise ValueError("invalid full-model checkpoint tensors: " + "; ".join(mismatches))
    return TerminalHostWeights(
        embedding=raw["embed.weight"].to(torch.bfloat16),
        hyper_head_fn=raw["hc_head_fn"].to(torch.float32),
        hyper_head_base=raw["hc_head_base"].to(torch.float32),
        hyper_head_scale=raw["hc_head_scale"].to(torch.float32),
        final_norm=raw["norm.weight"].to(torch.bfloat16),
        lm_head=raw["head.weight"].to(torch.bfloat16),
    )


@dataclass(frozen=True)
class PrefillLaneState:
    """Prompt state for one slot; long uploads are padded but execution is exact."""

    slot: int
    prompt_length: int
    token_ids: ttnn.Tensor
    layer_plans: tuple[PrefillPlan, ...]
    position_ids: ttnn.Tensor | None = None

    @property
    def uses_streaming_blocks(self) -> bool:
        return self.position_ids is not None


@dataclass(frozen=True)
class FullModelPrefillState:
    """Prepared mixed-prompt state; inactive slots have no lane entry."""

    lanes: tuple[PrefillLaneState, ...]
    max_batch_size: int

    @property
    def active_slots(self) -> tuple[int, ...]:
        return tuple(lane.slot for lane in self.lanes)


@dataclass
class FullModelDecodeTrace:
    trace_id: int
    logits: ttnn.Tensor

    def execute(self, mesh_device: ttnn.MeshDevice, *, blocking: bool = False) -> ttnn.Tensor:
        ttnn.execute_trace(mesh_device, self.trace_id, cq_id=0, blocking=blocking)
        return self.logits

    def release(self, mesh_device: ttnn.MeshDevice) -> None:
        ttnn.release_trace(mesh_device, self.trace_id)


def _lm_head_lazy_splits(
    host_weight: torch.Tensor,
    *,
    mesh_device: ttnn.MeshDevice,
    config: DeepSeekV4FlashConfig,
) -> list[LazyWeight]:
    """Build common LMHead1D weights in rank-local contiguous vocab order."""

    if config.vocab_size % TP_DEGREE:
        raise ValueError("vocabulary must divide the fixed TP degree")
    local_width = config.vocab_size // TP_DEGREE
    sizes = [LM_HEAD_LOCAL_SPLIT_COLUMNS] * (local_width // LM_HEAD_LOCAL_SPLIT_COLUMNS)
    if sum(sizes) < local_width:
        sizes.append(local_width - sum(sizes))
    transposed = host_weight.transpose(0, 1).contiguous()
    result: list[LazyWeight] = []
    offset = 0
    mapper = ttnn.MeshMapperConfig(
        placements=[ttnn.PlacementShard(-1)],
        mesh_shape_override=ttnn.MeshShape([TP_DEGREE]),
    )
    for split_idx, width in enumerate(sizes):
        per_rank = [
            transposed[:, rank * local_width + offset : rank * local_width + offset + width]
            for rank in range(TP_DEGREE)
        ]
        combined = torch.cat(per_rank, dim=-1).unsqueeze(0).unsqueeze(0)
        result.append(
            LazyWeight(
                source=combined,
                dtype=ttnn.bfloat16,
                device=mesh_device,
                mesh_mapper_config=mapper,
                layout=ttnn.TILE_LAYOUT,
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
                cache_dir_weight_name=None,
            )
        )
        offset += width
    if offset != local_width:
        raise RuntimeError(f"LM-head split coverage {offset} != local vocabulary {local_width}")
    return result


class DeepSeekV4FlashModel(LightweightModule):
    """Full HF autoregressive path around selected four-device decoder layers."""

    def __init__(
        self,
        *,
        mesh_device: ttnn.MeshDevice,
        config: DeepSeekV4FlashConfig,
        layers: Sequence[MultichipDecoder],
        layer_indices: Sequence[int],
        terminal: TerminalHostWeights,
        max_context: int,
        max_batch_size: int,
        reduced_probe: bool,
        deployment_mode: str = STOCK_PRECISION_POLICY,
        moe_compute_profile: str = "lofi",
        dense_compute_profile: str = "lofi",
    ) -> None:
        super().__init__()
        require_locked_deployment_policy()
        if (moe_compute_profile != "lofi" or dense_compute_profile != "lofi") and not reduced_probe:
            raise ValueError("non-default compute profiles are admitted only for explicit reduced probes")
        require_selected_decoder_policy(
            layers,
            deployment_mode=deployment_mode,
            moe_compute_profile=moe_compute_profile,
            dense_compute_profile=dense_compute_profile,
        )
        if tuple(mesh_device.shape) != TARGET_MESH_SHAPE or mesh_device.get_num_devices() != TP_DEGREE:
            raise ValueError(
                f"full model requires the selected {TARGET_MESH_SHAPE} mesh, got "
                f"shape={tuple(mesh_device.shape)} devices={mesh_device.get_num_devices()}"
            )
        self.mesh_device = mesh_device
        self.config = config
        self.layers = tuple(layers)
        self.layer_indices = tuple(int(index) for index in layer_indices)
        self.max_context = int(max_context)
        self.max_batch_size = int(max_batch_size)
        self.reduced_probe = bool(reduced_probe)
        self.deployment_mode = deployment_mode
        self.moe_compute_profile = moe_compute_profile
        self.dense_compute_profile = dense_compute_profile
        self.vocab_size = config.vocab_size
        self.padded_vocab_size = config.vocab_size
        self.num_devices = TP_DEGREE
        self.residual_layout = "replicated_bf16_hc4"
        self.cache_dtype = "bfloat8_b"
        self.activation_dtype = "bfloat16"
        self.ccl_dtype = "bfloat16"

        embed_source = terminal.embedding.unsqueeze(0).unsqueeze(0)
        embed_lazy = LazyWeight(
            source=embed_source,
            dtype=ttnn.bfloat16,
            device=mesh_device,
            mesh_mapper_config=ttnn.MeshMapperConfig(
                placements=[ttnn.PlacementShard(-1)],
                mesh_shape_override=ttnn.MeshShape([TP_DEGREE]),
            ),
            layout=ttnn.ROW_MAJOR_LAYOUT,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            cache_dir_weight_name=None,
        )
        self.embedding = Embedding1D.from_config(
            Embedding1DConfig(
                weights=embed_lazy,
                mesh_device=mesh_device,
                weights_dtype=ttnn.bfloat16,
                weights_memcfg=ttnn.DRAM_MEMORY_CONFIG,
                output_memcfg=ttnn.DRAM_MEMORY_CONFIG,
            )
        )
        self.lm_head = LMHead1D.from_config(
            LMHead1DConfig(
                output_weights=_lm_head_lazy_splits(terminal.lm_head, mesh_device=mesh_device, config=config),
                mesh_device=mesh_device,
                dim=config.hidden_size,
                max_batch_size=max_batch_size,
                lm_head_dtype=ttnn.bfloat16,
                output_memcfg=ttnn.DRAM_MEMORY_CONFIG,
            )
        )
        self.hyper_head_fn = ttnn.from_torch(
            terminal.hyper_head_fn.transpose(0, 1).contiguous(),
            device=mesh_device,
            mesh_mapper=ttnn.ReplicateTensorToMesh(mesh_device),
            dtype=ttnn.float32,
            layout=ttnn.TILE_LAYOUT,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )
        self.hyper_head_base = ttnn.from_torch(
            terminal.hyper_head_base.reshape(1, 1, 1, -1),
            device=mesh_device,
            mesh_mapper=ttnn.ReplicateTensorToMesh(mesh_device),
            dtype=ttnn.float32,
            layout=ttnn.TILE_LAYOUT,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )
        self.hyper_head_scale = ttnn.from_torch(
            terminal.hyper_head_scale.reshape(1, 1, 1, -1),
            device=mesh_device,
            mesh_mapper=ttnn.ReplicateTensorToMesh(mesh_device),
            dtype=ttnn.float32,
            layout=ttnn.TILE_LAYOUT,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )
        self.final_norm = ttnn.from_torch(
            terminal.final_norm.reshape(1, 1, 1, -1),
            device=mesh_device,
            mesh_mapper=ttnn.ReplicateTensorToMesh(mesh_device),
            dtype=ttnn.bfloat16,
            layout=ttnn.TILE_LAYOUT,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )
        self.terminal_compute_kernel_config = ttnn.init_device_compute_kernel_config(
            mesh_device.arch(),
            math_fidelity=ttnn.MathFidelity.HiFi4,
            math_approx_mode=False,
            fp32_dest_acc_en=True,
            packer_l1_acc=True,
        )

    @classmethod
    def from_checkpoint(
        cls,
        checkpoint_root: str | Path,
        mesh_device: ttnn.MeshDevice,
        *,
        config: DeepSeekV4FlashConfig | None = None,
        max_context: int | None = None,
        max_batch_size: int = 1,
        layer_indices: Sequence[int] | None = None,
        allow_reduced_probe: bool = False,
        deployment_mode: str = STOCK_PRECISION_POLICY,
        moe_compute_profile: str = "lofi",
        dense_compute_profile: str = "lofi",
    ) -> "DeepSeekV4FlashModel":
        """Construct the all-resident model or an explicitly scoped probe.

        Production construction always means all 43 layers at the logical
        context fixed by the selected deployment policy.  It has no capacity
        bypass: failing the exact lower bound must never turn into implicit
        streaming or a smaller advertised model.
        """

        require_locked_deployment_policy()
        c = DeepSeekV4FlashConfig() if config is None else config
        c.validate()
        quietbox_policies = {
            QUIETBOX2_MIXED_BFP2_POLICY,
            QUIETBOX2_SELECTIVE_BFP4_POLICY,
        }
        if deployment_mode not in {STOCK_PRECISION_POLICY, *quietbox_policies}:
            raise ValueError(f"unknown deployment mode {deployment_mode!r}")
        default_context = QUIETBOX2_CONTEXT if deployment_mode in quietbox_policies else c.max_position_embeddings
        context = default_context if max_context is None else int(max_context)
        indices = FULL_LAYER_INDICES if layer_indices is None else tuple(int(i) for i in layer_indices)
        if not indices or len(set(indices)) != len(indices) or any(i not in FULL_LAYER_INDICES for i in indices):
            raise ValueError(f"invalid layer_indices {indices}")
        if deployment_mode in quietbox_policies:
            reduced = indices != FULL_LAYER_INDICES or context != QUIETBOX2_CONTEXT or max_batch_size != 1
            if reduced and not allow_reduced_probe:
                raise ValueError(
                    f"{deployment_mode} is qualified only for all 43 layers, "
                    f"context={QUIETBOX2_CONTEXT}, and max_batch_size=1"
                )
        else:
            reduced = indices != FULL_LAYER_INDICES or context != c.max_position_embeddings
        if (moe_compute_profile != "lofi" or dense_compute_profile != "lofi") and not (
            reduced and allow_reduced_probe
        ):
            raise ValueError("non-default compute profiles are admitted only for explicit reduced probes")
        if deployment_mode == STOCK_PRECISION_POLICY and reduced and not allow_reduced_probe:
            raise ValueError(
                "reduced layers/context are permitted only for explicit representative-layer probes; "
                "production must preserve all 43 layers and the 1048576-token context"
            )
        if not reduced:
            capacity = estimate_full_model_capacity(
                config=c,
                max_context=context,
                max_batch_size=max_batch_size,
                deployment_mode=deployment_mode,
            )
            if not capacity.fits:
                raise FullModelCapacityError(
                    "selected all-resident TP4 full model has a hard p300c DRAM deficit: "
                    f"required={capacity.required_bytes_per_device} B/device, "
                    f"usable={capacity.usable_bytes_per_device} B/device, "
                    f"over={capacity.over_budget_bytes_per_device} B/device; this excludes activations, "
                    "sampler/trace buffers, scratch, and allocator slack"
                )

        terminal = load_terminal_weights(checkpoint_root, c)
        layers = []
        shared_rope: dict[bool, tuple[ttnn.Tensor, ttnn.Tensor, ttnn.Tensor]] = {}
        for layer_idx in indices:
            checkpoint = LayerCheckpoint(checkpoint_root, layer_idx, c)
            state, w1, w2, w3 = checkpoint.materialize()
            from .functional_decoder import HostLayerWeights

            rope_kind = bool(c.layer_kind(layer_idx).compress_ratio)
            layer = MultichipDecoder(
                mesh_device,
                layer_idx,
                HostLayerWeights(state, w1, w2, w3),
                config=c,
                max_context=context,
                max_batch_size=max_batch_size,
                weights_dtype=ttnn.bfloat16,
                optimization_profile="optimized",
                deployment_precision=deployment_mode,
                moe_compute_profile=moe_compute_profile,
                dense_compute_profile=dense_compute_profile,
                shared_rope=shared_rope.get(rope_kind),
            )
            layers.append(layer)
            shared_rope.setdefault(rope_kind, (layer.rope_cos, layer.rope_sin, layer.rope_trans))
            del checkpoint, state, w1, w2, w3
        return cls(
            mesh_device=mesh_device,
            config=c,
            layers=layers,
            layer_indices=indices,
            terminal=terminal,
            max_context=context,
            max_batch_size=max_batch_size,
            reduced_probe=reduced,
            deployment_mode=deployment_mode,
            moe_compute_profile=moe_compute_profile,
            dense_compute_profile=dense_compute_profile,
        )

    def _decoder_lane(self, layer: MultichipDecoder, slot: int) -> MultichipDecoder:
        if not 0 <= slot < self.max_batch_size:
            raise ValueError(f"slot {slot} outside [0, {self.max_batch_size})")
        return layer if not layer._batch_lanes else layer._batch_lanes[slot]

    def _upload_token_ids(self, token_ids: torch.Tensor) -> ttnn.Tensor:
        return ttnn.from_torch(
            token_ids.to(torch.uint32).reshape(1, 1, 1, -1),
            device=self.mesh_device,
            mesh_mapper=ttnn.ReplicateTensorToMesh(self.mesh_device),
            dtype=ttnn.uint32,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )

    def _upload_position_ids(self, prompt_length: int) -> ttnn.Tensor:
        return ttnn.from_torch(
            torch.arange(prompt_length, dtype=torch.int32).reshape(1, -1),
            device=self.mesh_device,
            mesh_mapper=ttnn.ReplicateTensorToMesh(self.mesh_device),
            dtype=ttnn.int32,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )

    def embed_tokens(self, token_ids: ttnn.Tensor) -> ttnn.Tensor:
        """Vocab-sharded lookup followed by the one required TP all-gather."""

        hidden_shard = self.embedding.forward(token_ids)
        hidden = ttnn.all_gather(
            hidden_shard,
            dim=-1,
            num_links=CCL_NUM_LINKS,
            topology=ttnn.Topology.Ring,
            cluster_axis=TP_AXIS,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )
        seq_len = hidden.shape[-2]
        hidden = ttnn.reshape(hidden, [1, seq_len, 1, self.config.hidden_size])
        return ttnn.repeat(hidden, [1, 1, self.config.hc_mult, 1])

    def prepare_prefill(
        self,
        token_ids: torch.Tensor,
        *,
        prompt_lengths: Sequence[int] | None = None,
        slot_ids: Sequence[int] | None = None,
        query_chunk_size: int = 32,
    ) -> FullModelPrefillState:
        """Own padding removal and build exact plans for mixed prompt lengths."""

        if token_ids.ndim == 1:
            token_ids = token_ids.reshape(1, -1)
        if token_ids.ndim != 2:
            raise ValueError(f"token_ids must be [batch, padded_seq], got {tuple(token_ids.shape)}")
        batch = token_ids.shape[0]
        lengths = tuple(
            int(value) for value in ([token_ids.shape[1]] * batch if prompt_lengths is None else prompt_lengths)
        )
        slots = tuple(int(value) for value in (range(batch) if slot_ids is None else slot_ids))
        if len(lengths) != batch or len(slots) != batch:
            raise ValueError("prompt_lengths and slot_ids must match token_ids batch")
        if len(set(slots)) != len(slots):
            raise ValueError("slot_ids must be unique")
        lanes = []
        for row, (length, slot) in enumerate(zip(lengths, slots)):
            if not 1 <= length <= token_ids.shape[1] or length > self.max_context:
                raise ValueError(f"prompt length {length} outside supplied/allocated bounds")
            exact = token_ids[row, :length].contiguous()
            execution_length = _prefill_execution_length(length)
            execution_tokens = torch.nn.functional.pad(exact, (0, execution_length - length))
            uploaded_ids = self._upload_token_ids(execution_tokens)
            if length > STREAMING_PREFILL_BLOCK_SIZE:
                # A full-context PrefillPlan owns O(layers * sequence) device
                # index tensors and the decoder's one-shot graph owns
                # O(sequence) residual streams.  Stream one HCA-aligned block
                # through every layer instead.  Each layer then carries its
                # causal state only in the already-resident paged caches.
                lanes.append(
                    PrefillLaneState(
                        slot,
                        length,
                        uploaded_ids,
                        (),
                        self._upload_position_ids(execution_length),
                    )
                )
                continue
            plans = []
            for layer in self.layers:
                plan = self._decoder_lane(layer, slot).prepare_prefill(
                    length,
                    exact,
                    query_chunk_size=query_chunk_size,
                )
                if isinstance(plan, BatchedPrefillPlan):
                    raise RuntimeError("fixed-slot prefill must resolve to a single cache lane")
                plans.append(plan)
            lanes.append(PrefillLaneState(slot, length, uploaded_ids, tuple(plans)))
        return FullModelPrefillState(tuple(lanes), self.max_batch_size)

    def _hyper_head(self, streams: ttnn.Tensor) -> ttnn.Tensor:
        c = self.config
        seq_len = streams.shape[1]
        flat = ttnn.reshape(streams, [1, 1, seq_len, c.hc_width])
        flat = ttnn.rms_norm(ttnn.typecast(flat, ttnn.float32), epsilon=c.rms_norm_eps)
        mixes = ttnn.linear(
            flat,
            self.hyper_head_fn,
            dtype=ttnn.float32,
            compute_kernel_config=self.terminal_compute_kernel_config,
        )
        pre_logits = ttnn.add(ttnn.mul(mixes, self.hyper_head_scale), self.hyper_head_base)
        pre = ttnn.add(
            pre_logits,
            c.hc_eps,
            input_tensor_a_activations=[ttnn.UnaryOpType.SIGMOID],
        )
        collapsed = streamwise_hc_collapse(
            streams,
            pre,
            seq=seq_len,
            hc_mult=c.hc_mult,
            hidden_size=c.hidden_size,
        )
        return ttnn.reshape(ttnn.typecast(collapsed, ttnn.bfloat16), [1, 1, seq_len, c.hidden_size])

    def terminal_logits(self, streams: ttnn.Tensor, *, last_token_only: bool) -> ttnn.Tensor:
        hidden = self._hyper_head(streams)
        if last_token_only:
            seq_len = hidden.shape[-2]
            hidden = ttnn.slice(hidden, [0, 0, seq_len - 1, 0], [1, 1, seq_len, self.config.hidden_size])
        hidden = ttnn.rms_norm(hidden, weight=self.final_norm, epsilon=self.config.rms_norm_eps)
        return self.lm_head.forward(hidden)

    def prefill_forward(
        self,
        state: FullModelPrefillState,
        *,
        return_all_logits: bool = False,
        capture_last_token_by_layer: dict[int, torch.Tensor] | None = None,
    ) -> ttnn.Tensor:
        """Run exact unpadded prompts and return vocab-sharded logits by active slot."""

        if capture_last_token_by_layer is not None and len(state.lanes) != 1:
            raise ValueError("diagnostic layer capture requires exactly one prefill lane")

        def capture(key: int, hidden: ttnn.Tensor) -> None:
            if capture_last_token_by_layer is None:
                return
            seq_len = hidden.shape[1]
            last_token = ttnn.slice(
                hidden,
                [0, seq_len - 1, 0, 0],
                [1, seq_len, hidden.shape[2], hidden.shape[3]],
            )
            local_tensors = ttnn.get_device_tensors(last_token) or (last_token,)
            host = ttnn.to_torch(local_tensors[0])
            capture_last_token_by_layer[key] = host[:, -1].detach().float().cpu().clone()
            ttnn.deallocate(last_token)

        logits_by_slot = {}
        for lane in state.lanes:
            if lane.uses_streaming_blocks:
                if capture_last_token_by_layer is not None:
                    raise ValueError("diagnostic layer capture requires a prompt of at most 128 tokens")
                if return_all_logits:
                    raise ValueError("streaming prefill retains only the terminal prompt block")
                hidden = None
                execution_length = int(lane.token_ids.shape[-1])
                total_blocks = execution_length // STREAMING_PREFILL_BLOCK_SIZE
                for start in range(0, execution_length, STREAMING_PREFILL_BLOCK_SIZE):
                    end = min(execution_length, start + STREAMING_PREFILL_BLOCK_SIZE)
                    valid_seq_len = min(
                        end - start,
                        max(0, lane.prompt_length - start),
                    )
                    if valid_seq_len <= 0:
                        raise RuntimeError("streaming prefill produced an empty padded block")
                    token_block = ttnn.slice(
                        lane.token_ids,
                        [0, 0, 0, start],
                        [1, 1, 1, end],
                    )
                    input_ids = ttnn.reshape(token_block, [1, end - start])
                    position_ids = ttnn.slice(lane.position_ids, [0, start], [1, end])
                    hidden = self.embed_tokens(token_block)
                    for layer in self.layers:
                        previous = hidden
                        hidden = self._decoder_lane(layer, lane.slot).prefill_forward_block(
                            hidden,
                            input_ids,
                            position_ids,
                            block_start=start,
                            valid_seq_len=valid_seq_len,
                        )
                        ttnn.deallocate(previous)
                    ttnn.deallocate(position_ids)
                    ttnn.deallocate(input_ids)
                    ttnn.deallocate(token_block)
                    if end != execution_length:
                        ttnn.deallocate(hidden)
                        hidden = None
                    completed_blocks = end // STREAMING_PREFILL_BLOCK_SIZE
                    if _should_clear_streaming_program_cache(completed_blocks, total_blocks):
                        # Every live request tensor from this block has been
                        # released, and decode capture has not started yet.
                        # Synchronize before invalidating cached programs so
                        # no queued command still references their resources.
                        ttnn.synchronize_device(self.mesh_device)
                        before = ttnn.get_memory_view(self.mesh_device, ttnn.BufferType.DRAM)
                        entries_before = self.mesh_device.num_program_cache_entries()
                        self.mesh_device.clear_program_cache()
                        after = ttnn.get_memory_view(self.mesh_device, ttnn.BufferType.DRAM)
                        logger.info(
                            "DeepSeek streaming prefill bounded program cache at {} tokens: "
                            "entries {} -> {}, DRAM free {:.3f} -> {:.3f} GiB",
                            end,
                            entries_before,
                            self.mesh_device.num_program_cache_entries(),
                            before.total_bytes_free_per_bank * before.num_banks / 2**30,
                            after.total_bytes_free_per_bank * after.num_banks / 2**30,
                        )
                if hidden is None:
                    raise RuntimeError("streaming prefill produced no terminal block")
                if lane.prompt_length != execution_length:
                    terminal_offset = (lane.prompt_length - 1) % STREAMING_PREFILL_BLOCK_SIZE
                    terminal_hidden = ttnn.slice(
                        hidden,
                        [0, terminal_offset, 0, 0],
                        [1, terminal_offset + 1, self.config.hc_mult, self.config.hidden_size],
                    )
                    ttnn.deallocate(hidden)
                    hidden = terminal_hidden
            else:
                hidden = self.embed_tokens(lane.token_ids)
                capture(-1, hidden)
                for layer_idx, layer, plan in zip(self.layer_indices, self.layers, lane.layer_plans, strict=True):
                    hidden = self._decoder_lane(layer, lane.slot).prefill_forward(hidden, plan)
                    capture(layer_idx, hidden)
            logits_by_slot[lane.slot] = self.terminal_logits(hidden, last_token_only=not return_all_logits)
        if not logits_by_slot:
            raise ValueError("prefill has no active lanes")
        if return_all_logits:
            if len(logits_by_slot) > 1:
                raise ValueError("mixed-length all-logits output is ragged; request per-lane output")
            return next(iter(logits_by_slot.values()))

        # Last-token logits use fixed batch rows: row N always belongs to slot
        # N, and inactive rows are explicit zeros.  The generator pads this to
        # the common sampler's 32-row tile without changing slot identity.
        template = next(iter(logits_by_slot.values()))
        inactive = ttnn.zeros_like(template)
        rows = [logits_by_slot.get(slot, inactive) for slot in range(self.max_batch_size)]
        return rows[0] if len(rows) == 1 else ttnn.concat(rows, dim=2)

    def decode_forward(
        self,
        token_ids: ttnn.Tensor,
        current_pos: ttnn.Tensor,
        *,
        slot: int = 0,
        increment_position: bool = True,
        capture_last_token_by_layer: dict[int, torch.Tensor] | None = None,
    ) -> ttnn.Tensor:
        """One low-level decode step with explicit token, position, and cache slot."""

        def capture(key: int, hidden: ttnn.Tensor) -> None:
            if capture_last_token_by_layer is None:
                return
            local_tensors = ttnn.get_device_tensors(hidden) or (hidden,)
            host = ttnn.to_torch(local_tensors[0])
            capture_last_token_by_layer[key] = host[:, -1].detach().float().cpu().clone()

        # The common sampler's persistent output contract is [1, 1, 1, 32]
        # with fixed batch slots on the last axis.  Slice exactly one slot
        # before embedding; a scalar direct-decode input is valid only for
        # slot zero.
        if token_ids.shape[-1] > 1:
            token_ids = ttnn.slice(token_ids, [0, 0, 0, slot], [1, 1, 1, slot + 1])
        elif slot:
            raise ValueError("a scalar decode token input can address only slot zero")
        decoder_token_ids = ttnn.reshape(token_ids, [1, 1])
        hidden = self.embed_tokens(token_ids)
        capture(-1, hidden)
        for layer_idx, layer in zip(self.layer_indices, self.layers, strict=True):
            decoder = self._decoder_lane(layer, slot)
            hidden = decoder.decode_forward(hidden, decoder_token_ids, current_pos)
            capture(layer_idx, hidden)
        logits = self.terminal_logits(hidden, last_token_only=True)
        if logits.shape[-2] != 1:
            raise RuntimeError(f"decode terminal path must produce one logical row, got {logits.shape[-2]}")
        logits = ttnn.pad(logits, [(0, 0), (0, 0), (slot, 31 - slot), (0, 0)], 0.0)
        if increment_position:
            ttnn.plus_one(current_pos, skip_negative_entries=True)
        return logits

    def capture_decode_trace(
        self,
        token_ids: ttnn.Tensor,
        current_pos: ttnn.Tensor,
        *,
        slot: int = 0,
    ) -> FullModelDecodeTrace:
        """Capture the model graph only; sampling owns a separate trace."""

        trace_id = ttnn.begin_trace_capture(self.mesh_device, cq_id=0)
        try:
            logits = self.decode_forward(token_ids, current_pos, slot=slot, increment_position=True)
        except BaseException:
            ttnn.end_trace_capture(self.mesh_device, trace_id, cq_id=0)
            ttnn.release_trace(self.mesh_device, trace_id)
            raise
        ttnn.end_trace_capture(self.mesh_device, trace_id, cq_id=0)
        return FullModelDecodeTrace(trace_id, logits)

    def cache_state(self) -> dict[int, dict[int, Mapping[str, PagedTensor | None]]]:
        """Expose explicit fixed-slot cache and page-table handles to serving."""

        result: dict[int, dict[int, Mapping[str, PagedTensor | None]]] = {}
        names = (
            "local",
            "compressed",
            "compressor_kv",
            "compressor_score",
            "indexer",
            "indexer_compressor_kv",
            "indexer_compressor_score",
        )
        for layer_idx, layer in zip(self.layer_indices, self.layers):
            per_slot = {}
            for slot in range(self.max_batch_size):
                cache = self._decoder_lane(layer, slot).cache
                per_slot[slot] = {name: getattr(cache, name) for name in names}
            result[layer_idx] = per_slot
        return result

    def update_page_tables(
        self,
        updates: Mapping[tuple[int, int, str], Sequence[int]],
    ) -> int:
        """Refresh persistent trace-visible page tables in place.

        Keys are ``(layer_idx, slot, cache_bank)``.  Aliased compressor banks
        are copied once.  The cache storage never moves, so captured model
        traces remain valid and observe the changed mapping on their next
        replay.  The return value is the exact number of host-to-device metadata
        copies (page table plus row LUT for every rank).
        """

        state = self.cache_state()
        copied: set[int] = set()
        writes = 0
        for (layer_idx, slot, bank), values in updates.items():
            try:
                paged = state[int(layer_idx)][int(slot)][str(bank)]
            except KeyError as exc:
                raise KeyError(f"unknown cache page-table target {(layer_idx, slot, bank)}") from exc
            if paged is None:
                raise ValueError(f"cache bank {(layer_idx, slot, bank)} is absent for this layer kind")
            identity = id(paged)
            table = tuple(int(value) for value in values)
            if len(table) != len(paged.host_page_table):
                raise ValueError(
                    f"page table {(layer_idx, slot, bank)} has {len(table)} entries, "
                    f"expected {len(paged.host_page_table)}"
                )
            physical_pages = paged.rows // self.config.page_size
            if any(value < 0 or value >= physical_pages for value in table):
                raise ValueError(
                    f"page table {(layer_idx, slot, bank)} references storage outside {physical_pages} pages"
                )
            if identity in copied:
                if table != tuple(paged.host_page_table):
                    raise ValueError("conflicting updates were supplied for aliased cache banks")
                continue
            host_page_table = ttnn.from_torch(
                torch.tensor(table, dtype=torch.int32).reshape(1, -1),
                dtype=ttnn.int32,
                layout=ttnn.ROW_MAJOR_LAYOUT,
            )
            host_row_lut = ttnn.from_torch(
                # MultichipDecoder inherits the optimized/fused cache path,
                # whose gather contract stores the LUT as [1, rows].  Keep
                # the host replacement identical to that persistent shape so
                # it can be copied in place without invalidating a trace.
                torch.tensor(physical_row_lut(table, self.config.page_size), dtype=torch.int32).reshape(1, -1),
                dtype=ttnn.int32,
                layout=ttnn.ROW_MAJOR_LAYOUT,
            )
            local_page_tables = ttnn.get_device_tensors(paged.page_table) or (paged.page_table,)
            local_row_luts = ttnn.get_device_tensors(paged.row_lut) or (paged.row_lut,)
            if len(local_page_tables) != len(local_row_luts):
                raise RuntimeError("replicated page-table and row-LUT rank counts differ")
            for local_page_table, local_row_lut in zip(local_page_tables, local_row_luts):
                ttnn.copy_host_to_device_tensor(host_page_table, local_page_table)
                ttnn.copy_host_to_device_tensor(host_row_lut, local_row_lut)
            paged.host_page_table = table
            copied.add(identity)
            writes += 2 * len(local_page_tables)
        return writes

    def gather_logits_for_host(self, logits: ttnn.Tensor) -> torch.Tensor:
        """Explicit compatibility boundary; never used by optimized token-out."""

        gathered = ttnn.all_gather(
            logits,
            dim=3,
            num_links=CCL_NUM_LINKS,
            topology=ttnn.Topology.Ring,
            cluster_axis=TP_AXIS,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )
        return ttnn.to_torch(ttnn.untilize(gathered), mesh_composer=ttnn.ConcatMeshToTensor(self.mesh_device, dim=0))[
            0, 0, :, : self.vocab_size
        ]


__all__ = [
    "active_experimental_policy_overrides",
    "DeepSeekV4FlashModel",
    "FullModelCapacity",
    "FullModelCapacityError",
    "FullModelDecodeTrace",
    "FullModelPrefillState",
    "QUIETBOX2_CONTEXT",
    "QUIETBOX2_SELECTIVE_BFP4_DECODER_WEIGHT_BYTES_PER_DEVICE",
    "QUIETBOX2_QUANTIZED_DECODER_WEIGHT_BYTES_PER_DEVICE",
    "REPRESENTATIVE_LAYER_INDICES",
    "estimate_full_model_capacity",
    "load_terminal_weights",
    "require_locked_deployment_policy",
    "require_selected_decoder_policy",
]
