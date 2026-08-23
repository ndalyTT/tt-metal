"""Four-device tensor-parallel DeepSeek-V4-Flash decoder.

The implementation keeps :class:`OptimizedDecoder` as its numerical and
per-device program baseline.  Layer inputs/outputs, mHC, routing, the single KV
head, and page metadata are replicated.  Query heads, grouped output rank, and
every active expert's intermediate dimension are split four ways; row-parallel
attention and MoE outputs are reduced once per sublayer.

Only the complete p300c QuietBox mesh is supported.  Keeping one explicit
topology avoids runtime fallback among unmeasured mesh configurations.
"""

from __future__ import annotations

import copy
import math
import os
from dataclasses import dataclass
from typing import Mapping, Sequence

import torch

import ttnn
from models.common.lightweightmodule import LightweightModule

from ..config import AttentionKind, DeepSeekV4FlashConfig
from .functional_decoder import ATTENTION_MASK_VALUE, HostLayerWeights, PrefillPlan, _round_up
from .optimized_decoder import (
    DecoderCache,
    DecodeTrace,
    OptimizedDecoder,
    PagedTensor,
    _optimized_sparse_program,
    optimization_policy,
)

TARGET_MESH_SHAPE = (4, 1)
TP_DEGREE = 4
TP_AXIS = 0
CCL_NUM_LINKS = 2
INDEXER_SEQUENCE_AXIS = 1
CACHE_BFP8_TILE_BYTES = 1088


@dataclass(frozen=True)
class MultichipStrategy:
    """Static, testable contract for the only supported hardware path."""

    mesh_shape: tuple[int, int] = TARGET_MESH_SHAPE
    tp_degree: int = TP_DEGREE
    tp_axis: int = TP_AXIS
    ccl_num_links: int = CCL_NUM_LINKS
    topology: str = "ring"
    residual: str = "replicated"
    kv_cache: str = "replicated_single_kv_head"
    experts: str = "top6_intermediate_tensor_parallel"


MULTICHIP_STRATEGY = MultichipStrategy()


def tensor_parallel_shapes(
    config: DeepSeekV4FlashConfig | None = None,
) -> dict[str, tuple[tuple[int, ...], tuple[int, ...]]]:
    """Return global/local shapes for every material tensor-parallel axis."""

    c = DeepSeekV4FlashConfig() if config is None else config
    if c.num_attention_heads % TP_DEGREE or c.o_groups % TP_DEGREE or c.moe_intermediate_size % TP_DEGREE:
        raise ValueError("attention heads, output groups, and MoE intermediate width must divide TP exactly")
    return {
        "q_b_weight": ((c.q_lora_rank, c.attention_width), (c.q_lora_rank, c.attention_width // TP_DEGREE)),
        "query": (
            (1, c.num_attention_heads, 1, c.head_dim),
            (1, c.num_attention_heads // TP_DEGREE, 1, c.head_dim),
        ),
        "o_a_weight": (
            (1, c.o_groups, c.grouped_attention_width, c.o_lora_rank),
            (1, c.o_groups // TP_DEGREE, c.grouped_attention_width, c.o_lora_rank),
        ),
        "o_b_weight": (
            (c.o_groups * c.o_lora_rank, c.hidden_size),
            (c.o_groups * c.o_lora_rank // TP_DEGREE, c.hidden_size),
        ),
        "expert_gate_up_weight": (
            (c.num_experts, c.hidden_size, c.moe_intermediate_size),
            (c.num_experts, c.hidden_size, c.moe_intermediate_size // TP_DEGREE),
        ),
        "expert_gate_up_packed_weight": (
            (1, c.num_experts, c.hidden_size, 2 * c.moe_intermediate_size),
            (1, c.num_experts, c.hidden_size, 2 * c.moe_intermediate_size // TP_DEGREE),
        ),
        "expert_down_weight": (
            (c.num_experts, c.moe_intermediate_size, c.hidden_size),
            (c.num_experts, c.moe_intermediate_size // TP_DEGREE, c.hidden_size),
        ),
        "shared_gate_up_weight": (
            (c.hidden_size, c.moe_intermediate_size),
            (c.hidden_size, c.moe_intermediate_size // TP_DEGREE),
        ),
        "shared_gate_up_packed_weight": (
            (c.hidden_size, 2 * c.moe_intermediate_size),
            (c.hidden_size, 2 * c.moe_intermediate_size // TP_DEGREE),
        ),
        "shared_down_weight": (
            (c.moe_intermediate_size, c.hidden_size),
            (c.moe_intermediate_size // TP_DEGREE, c.hidden_size),
        ),
    }


def multichip_cache_shapes(
    config: DeepSeekV4FlashConfig,
    layer_idx: int,
    max_context: int,
) -> dict[str, tuple[int, int, int] | None]:
    """Return ``(physical pages, logical pages, width)`` for each cache bank.

    The compressed banks remain lossless and one-to-one.  Only state whose
    lifetime is bounded by the attention/compressor window aliases physical
    pages.  One extra physical page is required because a non-aligned window
    can straddle both end pages (128 live rows therefore touch five 32-row
    pages).
    """

    if max_context <= 0:
        raise ValueError(f"max_context must be positive, got {max_context}")
    kind = config.layer_kind(layer_idx)
    page = config.page_size
    logical_pages = math.ceil(max_context / page)

    def ring_pages(live_rows: int) -> int:
        return min(logical_pages, math.ceil(live_rows / page) + 1)

    shapes: dict[str, tuple[int, int, int] | None] = {
        "local": (ring_pages(config.sliding_window), logical_pages, config.head_dim),
        "compressed": None,
        "compressor": None,
        "indexer": None,
    }
    if not kind.compress_ratio:
        return shapes

    compressed_pages = math.ceil(math.ceil(max_context / kind.compress_ratio) / page)
    shapes["compressed"] = (compressed_pages, compressed_pages, config.head_dim)
    raw_rows = 2 * kind.compress_ratio if kind.attention is AttentionKind.CSA else kind.compress_ratio
    if kind.attention is AttentionKind.CSA:
        # Ratio-4 attention and indexer compressors both have a two-wide KV
        # projection and a matching two-wide score projection.
        compressor_width = 4 * config.head_dim + 4 * config.index_head_dim
        shapes["indexer"] = (compressed_pages + 1, compressed_pages + 1, config.index_head_dim)
    else:
        compressor_width = 2 * config.head_dim
    shapes["compressor"] = (ring_pages(raw_rows), logical_pages, compressor_width)
    return shapes


def multichip_cache_bytes(
    config: DeepSeekV4FlashConfig,
    layer_idx: int,
    max_context: int,
) -> int:
    """Conservative per-device BFP8 cache bytes, including device metadata."""

    total = 0
    for shape in multichip_cache_shapes(config, layer_idx, max_context).values():
        if shape is None:
            continue
        physical_pages, logical_pages, width = shape
        elements = physical_pages * config.page_size * width
        if elements % 1024:
            raise ValueError(f"cache tensor is not tile aligned: {shape}")
        total += elements // 1024 * CACHE_BFP8_TILE_BYTES
        # Both immutable page table and physical-row LUT are resident int32
        # row-major tensors.  Round each row to the 32-byte DRAM alignment.
        total += _round_up(logical_pages * 4, 32)
        total += _round_up(logical_pages * config.page_size * 4, 32)
    return total


def multichip_stack_cache_bytes(
    config: DeepSeekV4FlashConfig | None = None,
    max_context: int | None = None,
) -> int:
    """Exact planned cache allocation for all decoder layers on one rank."""

    c = DeepSeekV4FlashConfig() if config is None else config
    context = c.max_position_embeddings if max_context is None else max_context
    return sum(multichip_cache_bytes(c, layer_idx, context) for layer_idx in range(c.num_hidden_layers))


def _cyclic_permutation(
    permutation: Sequence[int] | None,
    *,
    logical_pages: int,
    physical_pages: int,
) -> tuple[int, ...] | None:
    """Normalize identity/reverse logical page permutations onto a page ring."""

    if permutation is None:
        return None
    values = tuple(int(value) for value in permutation)
    if len(values) == physical_pages and sorted(values) == list(range(physical_pages)):
        return values
    if len(values) != logical_pages or sorted(values) != list(range(logical_pages)):
        raise ValueError(
            "cyclic cache permutation must permute either every logical page "
            f"({logical_pages}) or every physical ring page ({physical_pages})"
        )
    residues = tuple(value % physical_pages for value in values)
    cycle = residues[:physical_pages]
    if sorted(cycle) != list(range(physical_pages)) or any(
        value != cycle[index % physical_pages] for index, value in enumerate(residues)
    ):
        raise ValueError("logical cache permutation is not representable by the bounded physical page ring")
    return cycle


def _flat_shard_mapper(mesh_device: ttnn.MeshDevice, dim: int):
    """Map one tensor dimension over all four ranks of the logical 4x1 ring."""

    return ttnn.create_mesh_mapper(
        mesh_device,
        ttnn.MeshMapperConfig(
            placements=[ttnn.PlacementShard(dim)],
            mesh_shape_override=ttnn.MeshShape([TP_DEGREE]),
        ),
    )


def _all_reduce_partial(tensor: ttnn.Tensor) -> ttnn.Tensor:
    """Turn a row-parallel partial into the replicated layer-boundary value."""

    return ttnn.all_reduce(
        tensor,
        num_links=CCL_NUM_LINKS,
        topology=ttnn.Topology.Ring,
        cluster_axis=TP_AXIS,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )


class MultichipDeepSeekSparseMoE:
    """Active top-6 MoE with every selected expert split on its inner width."""

    def __init__(
        self,
        mesh_device: ttnn.MeshDevice,
        expert_w1: torch.Tensor,
        expert_w2: torch.Tensor,
        expert_w3: torch.Tensor,
        shared_w1: torch.Tensor,
        shared_w2: torch.Tensor,
        shared_w3: torch.Tensor,
        *,
        hidden_size: int,
        intermediate_size: int,
        num_experts: int,
        top_k: int,
        limit: float,
        weights_dtype: ttnn.DataType = ttnn.bfloat4_b,
    ) -> None:
        if intermediate_size % TP_DEGREE:
            raise ValueError(f"expert width {intermediate_size} must be divisible by TP={TP_DEGREE}")
        expected_gate = (num_experts, intermediate_size, hidden_size)
        expected_down = (num_experts, hidden_size, intermediate_size)
        if tuple(expert_w1.shape) != expected_gate or tuple(expert_w3.shape) != expected_gate:
            raise ValueError(f"routed gate/up shapes must both be {expected_gate}")
        if tuple(expert_w2.shape) != expected_down:
            raise ValueError(f"routed down shape must be {expected_down}")

        self.mesh_device = mesh_device
        self.hidden_size = hidden_size
        self.intermediate_size = intermediate_size
        self.local_intermediate_size = intermediate_size // TP_DEGREE
        self.num_experts = num_experts
        self.top_k = top_k
        self.limit = limit
        self.compute_kernel_config = ttnn.init_device_compute_kernel_config(
            mesh_device.arch(),
            math_fidelity=ttnn.MathFidelity.LoFi,
            math_approx_mode=False,
            fp32_dest_acc_en=False,
            packer_l1_acc=True,
        )

        def upload(weight: torch.Tensor, shard_dim: int) -> ttnn.Tensor:
            return ttnn.from_torch(
                weight.contiguous(),
                device=mesh_device,
                mesh_mapper=_flat_shard_mapper(mesh_device, shard_dim),
                dtype=weights_dtype,
                layout=ttnn.TILE_LAYOUT,
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
            )

        # sparse_matmul consumes [1,E,K,N].  Arrange gate/up as four adjacent
        # rank blocks before sharding so one fused projection gives each rank
        # [gate_r, up_r], rather than assigning whole gate/up halves to ranks.
        routed_gate = expert_w1.transpose(-2, -1)
        routed_up = expert_w3.transpose(-2, -1)
        routed_gate_up = torch.cat(
            [
                torch.cat((gate_chunk, up_chunk), dim=-1)
                for gate_chunk, up_chunk in zip(
                    routed_gate.chunk(TP_DEGREE, dim=-1),
                    routed_up.chunk(TP_DEGREE, dim=-1),
                    strict=True,
                )
            ],
            dim=-1,
        )
        self.routed_gate_up = upload(routed_gate_up.unsqueeze(0), -1)
        self.routed_down = upload(expert_w2.transpose(-2, -1).unsqueeze(0), -2)
        shared_gate = shared_w1.transpose(-2, -1)
        shared_up = shared_w3.transpose(-2, -1)
        shared_gate_up = torch.cat(
            [
                torch.cat((gate_chunk, up_chunk), dim=-1)
                for gate_chunk, up_chunk in zip(
                    shared_gate.chunk(TP_DEGREE, dim=-1),
                    shared_up.chunk(TP_DEGREE, dim=-1),
                    strict=True,
                )
            ],
            dim=-1,
        )
        self.shared_gate_up = upload(shared_gate_up, -1)
        self.shared_down = upload(shared_w2.transpose(-2, -1), -2)

        self.gate_up_program = _optimized_sparse_program(
            k=hidden_size,
            n=2 * self.local_intermediate_size,
            grid=(8, 2),
            in0_block_w=16,
            out_subblock_w=2,
        )
        self.down_program = _optimized_sparse_program(
            k=self.local_intermediate_size,
            n=hidden_size,
            grid=(8, 4),
            in0_block_w=16,
            out_subblock_w=4,
        )
        self.sparsity = ttnn.ones(
            [1, 1, 1, num_experts],
            dtype=ttnn.bfloat16,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            device=mesh_device,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )
        self._shared_dram_programs: dict[str, ttnn.MatmulMultiCoreReuseMultiCastDRAMShardedProgramConfig] = {}
        self._shared_input_memories: dict[str, ttnn.MemoryConfig] = {}
        self._shared_interleaved_weights: dict[str, ttnn.Tensor] = {}
        self.use_shared_dram_sharding = False

    def configure_shared_dram_sharding(self) -> None:
        """Screen exact eight-bank shared-expert decode projections.

        The optimized baseline's 64-output-core helper cannot represent the
        TP-local 1024-wide gate/up result (its ``per_core_N`` becomes zero).
        This TP-specific form keeps the weight split exact across Blackhole's
        eight DRAM banks while separately choosing the legal output geometry.
        It is enabled only by the model-local topology A/B until measured.
        """

        dram_size = self.mesh_device.dram_grid_size()
        dram_cores = dram_size.x * dram_size.y
        if dram_cores != 8:
            raise ValueError(f"shared DRAM-sharded A/B requires eight DRAM banks, got {dram_cores}")
        dram_grid = ttnn.CoreRangeSet(
            {
                ttnn.CoreRange(
                    ttnn.CoreCoord(0, 0),
                    ttnn.CoreCoord(dram_size.x - 1, dram_size.y - 1),
                )
            }
        )
        worker_grid = ttnn.num_cores_to_corerangeset(
            dram_cores,
            self.mesh_device.compute_with_storage_grid_size(),
            row_wise=True,
        )
        for attribute, in0_block_w, per_core_n in (
            ("shared_gate_up", 16, 1),
            ("shared_down", 2, 2),
        ):
            weight = getattr(self, attribute)
            k, n = tuple(weight.shape)[-2:]
            if k % dram_cores or n % (32 * dram_cores):
                raise ValueError(f"{attribute} shape {(k, n)} cannot shard exactly over eight DRAM banks")
            weight_memory = ttnn.MemoryConfig(
                ttnn.TensorMemoryLayout.WIDTH_SHARDED,
                ttnn.BufferType.DRAM,
                ttnn.ShardSpec(
                    dram_grid,
                    (k, n // dram_cores),
                    ttnn.ShardOrientation.ROW_MAJOR,
                ),
            )
            self._shared_interleaved_weights[attribute] = weight
            setattr(self, attribute, ttnn.to_memory_config(weight, weight_memory))
            self._shared_dram_programs[attribute] = ttnn.MatmulMultiCoreReuseMultiCastDRAMShardedProgramConfig(
                in0_block_w=in0_block_w,
                per_core_M=1,
                per_core_N=per_core_n,
                fused_activation=None,
            )
            self._shared_input_memories[attribute] = ttnn.create_sharded_memory_config_(
                shape=(32, k // dram_cores),
                core_grid=worker_grid,
                strategy=ttnn.ShardStrategy.WIDTH,
                orientation=ttnn.ShardOrientation.ROW_MAJOR,
                use_height_and_width_as_shard_shape=True,
            )

    def _shared_linear(self, value: ttnn.Tensor, attribute: str) -> ttnn.Tensor:
        if not self.use_shared_dram_sharding or attribute not in self._shared_dram_programs:
            return ttnn.linear(
                value,
                self._shared_interleaved_weights.get(attribute, getattr(self, attribute)),
                dtype=ttnn.bfloat16,
                memory_config=ttnn.L1_MEMORY_CONFIG,
                compute_kernel_config=self.compute_kernel_config,
            )
        shape = tuple(value.shape)
        rows = math.prod(shape[:-1])
        k, n = tuple(getattr(self, attribute).shape)[-2:]
        flat = value if shape[:-2] == (1, 1) else ttnn.reshape(value, [1, 1, rows, k])
        sharded = ttnn.to_memory_config(flat, self._shared_input_memories[attribute])
        output = ttnn.linear(
            sharded,
            getattr(self, attribute),
            program_config=self._shared_dram_programs[attribute],
            memory_config=ttnn.L1_WIDTH_SHARDED_MEMORY_CONFIG,
            dtype=ttnn.bfloat16,
            compute_kernel_config=self.compute_kernel_config,
        )
        output = ttnn.sharded_to_interleaved(output, ttnn.L1_MEMORY_CONFIG)
        result_shape = (*shape[:-1], n)
        return output if tuple(output.shape) == result_shape else ttnn.reshape(output, result_shape)

    def _swiglu(self, gate: ttnn.Tensor, up: ttnn.Tensor) -> ttnn.Tensor:
        gate = ttnn.clamp(gate, min=None, max=self.limit, output_tensor=gate)
        up = ttnn.clamp(up, min=-self.limit, max=self.limit, output_tensor=up)
        return ttnn.mul(gate, up, input_tensor_a_activations=[ttnn.UnaryOpType.SILU])

    def _sparse_projection(
        self,
        token: ttnn.Tensor,
        weight: ttnn.Tensor,
        indices: ttnn.Tensor,
        program_config: ttnn.MatmulMultiCoreReuseMultiCast1DProgramConfig,
        *,
        input_a_sparse: bool = False,
    ) -> ttnn.Tensor:
        return ttnn.sparse_matmul(
            token,
            weight,
            sparsity=self.sparsity,
            indices=indices,
            is_input_a_sparse=input_a_sparse,
            is_input_b_sparse=True,
            program_config=program_config,
            memory_config=ttnn.L1_MEMORY_CONFIG,
            output_tile=ttnn.Tile([32, 32]),
            dtype=ttnn.bfloat16,
            compute_kernel_config=self.compute_kernel_config,
        )

    def forward(
        self,
        hidden_states: ttnn.Tensor,
        selected_experts: ttnn.Tensor,
        routing_weights: ttnn.Tensor,
    ) -> ttnn.Tensor:
        seq = hidden_states.shape[2]
        if tuple(hidden_states.shape) != (1, 1, seq, self.hidden_size) or not 1 <= seq <= 32:
            raise ValueError(f"MoE input must be [1,1,S,{self.hidden_size}] with 1 <= S <= 32")
        expected_routing = (1, 1, seq, self.top_k)
        if tuple(selected_experts.shape) != expected_routing or tuple(routing_weights.shape) != expected_routing:
            raise ValueError(f"selected experts and weights must both be {expected_routing}")

        hidden_l1 = ttnn.to_memory_config(hidden_states, ttnn.L1_MEMORY_CONFIG)
        routed_tokens = []
        for token_idx in range(seq):
            token = ttnn.slice(
                hidden_l1,
                [0, 0, token_idx, 0],
                [1, 1, token_idx + 1, self.hidden_size],
            )
            indices = ttnn.slice(
                selected_experts,
                [0, 0, token_idx, 0],
                [1, 1, token_idx + 1, self.top_k],
            )
            indices = ttnn.to_layout(
                ttnn.reshape(indices, [1, 1, 1, self.top_k]),
                ttnn.ROW_MAJOR_LAYOUT,
            )
            gate_up = self._sparse_projection(token, self.routed_gate_up, indices, self.gate_up_program)
            gate_up = ttnn.reshape(gate_up, (self.top_k, 1, 2 * self.local_intermediate_size))
            gate = ttnn.slice(gate_up, [0, 0, 0], [self.top_k, 1, self.local_intermediate_size])
            up = ttnn.slice(
                gate_up,
                [0, 0, self.local_intermediate_size],
                [self.top_k, 1, 2 * self.local_intermediate_size],
            )
            activated = ttnn.reshape(
                self._swiglu(gate, up),
                (1, self.top_k, 1, self.local_intermediate_size),
            )
            routed = self._sparse_projection(
                activated,
                self.routed_down,
                indices,
                self.down_program,
                input_a_sparse=True,
            )
            routed = ttnn.reshape(routed, (self.top_k, 1, self.hidden_size))
            token_weights = ttnn.slice(
                routing_weights,
                [0, 0, token_idx, 0],
                [1, 1, token_idx + 1, self.top_k],
            )
            routed_tokens.append(
                ttnn.matmul(
                    ttnn.reshape(token_weights, (1, 1, 1, self.top_k)),
                    ttnn.reshape(routed, (1, 1, self.top_k, self.hidden_size)),
                    dtype=ttnn.bfloat16,
                    memory_config=ttnn.L1_MEMORY_CONFIG,
                    compute_kernel_config=self.compute_kernel_config,
                )
            )
        routed = routed_tokens[0] if len(routed_tokens) == 1 else ttnn.concat(routed_tokens, dim=2)

        shared_gate_up = self._shared_linear(hidden_l1, "shared_gate_up")
        shared_gate = ttnn.slice(
            shared_gate_up,
            [0, 0, 0, 0],
            [1, 1, seq, self.local_intermediate_size],
        )
        shared_up = ttnn.slice(
            shared_gate_up,
            [0, 0, 0, self.local_intermediate_size],
            [1, 1, seq, 2 * self.local_intermediate_size],
        )
        shared = self._swiglu(shared_gate, shared_up)
        shared = self._shared_linear(shared, "shared_down")
        # The decoder concatenates all 32-token chunk partials before issuing
        # the single sublayer collective.  Keeping the reduction out of this
        # method avoids 256 tiny CCLs at the advertised S=8192 prefill length.
        return ttnn.add(routed, shared)


class MultichipDecoder(OptimizedDecoder):
    """Optimized decoder with a fixed four-device tensor-parallel graph."""

    def __init__(
        self,
        mesh_device: ttnn.MeshDevice,
        layer_idx: int,
        host_weights: HostLayerWeights,
        *,
        config: DeepSeekV4FlashConfig | None = None,
        max_context: int | None = None,
        local_page_permutation: Sequence[int] | None = None,
        compressed_page_permutation: Sequence[int] | None = None,
        weights_dtype: ttnn.DataType = ttnn.bfloat16,
        max_batch_size: int = 1,
        optimization_profile: str | None = None,
    ) -> None:
        profile = optimization_profile or os.environ.get("DSV4_OPT_PROFILE", "optimized")
        if profile != "optimized":
            raise ValueError(
                "multichip decoder is qualified only against the optimized single-chip profile, " f"got {profile!r}"
            )
        if weights_dtype != ttnn.bfloat16:
            raise ValueError("multichip decoder requires the optimized baseline's BF16 stable-weight upload")
        self.optimization_policy = optimization_policy(profile)
        self._sinkhorn_iters = self.optimization_policy.sinkhorn_iters

        # FunctionalDecoder's constructor intentionally gates on a 1x1 mesh.
        # Reproduce its stable initialization contract here and call the same
        # virtual upload/cache/MoE helpers, rather than weakening that baseline.
        LightweightModule.__init__(self)
        self.mesh_device = mesh_device
        self.config = DeepSeekV4FlashConfig() if config is None else config
        self.config.validate()
        self.layer_idx = layer_idx
        self.kind = self.config.layer_kind(layer_idx)
        if tuple(mesh_device.shape) != TARGET_MESH_SHAPE or mesh_device.get_num_devices() != TP_DEGREE:
            raise ValueError(
                f"multichip decoder requires the complete {TARGET_MESH_SHAPE} four-device mesh, "
                f"got shape={tuple(mesh_device.shape)} devices={mesh_device.get_num_devices()}"
            )
        if max_batch_size <= 0:
            raise ValueError(f"max_batch_size must be positive, got {max_batch_size}")
        self.max_batch_size = max_batch_size
        self.max_context = self.config.max_position_embeddings if max_context is None else max_context
        self.geometry = self.config.cache_geometry(layer_idx, self.max_context)
        self.weights_dtype = weights_dtype
        self._mapper = ttnn.ReplicateTensorToMesh(mesh_device)
        self._prefix = f"layers.{layer_idx}"
        self.compute_kernel_config = ttnn.init_device_compute_kernel_config(
            mesh_device.arch(),
            math_fidelity=ttnn.MathFidelity.HiFi4,
            math_approx_mode=False,
            fp32_dest_acc_en=True,
            packer_l1_acc=True,
        )

        # Hardware A/B selected the combined exact-shape program: two B=1
        # decode O-A rows plus eight-bank shared-expert projections.  Retain the
        # environment selector only to reproduce the rejected alternatives.
        self.topology_experiment = os.environ.get(
            "DSV4_MULTICHIP_TOPOLOGY_EXPERIMENT",
            "grouped_o_a_split_shared_dram",
        )
        if self.topology_experiment not in {
            "current",
            "shared_dram_sharded",
            "grouped_o_a_split",
            "grouped_o_a_split_shared_dram",
        }:
            raise ValueError(f"unknown multichip topology experiment {self.topology_experiment!r}")
        self._grouped_o_a_split_weights: tuple[ttnn.Tensor, ...] = ()
        self._grouped_o_a_split_input_memory: ttnn.MemoryConfig | None = None
        self._grouped_o_a_split_program: ttnn.MatmulMultiCoreReuseMultiCastDRAMShardedProgramConfig | None = None

        self._upload_dense_weights(host_weights.tensors)
        self._upload_rope()
        self.cache = self._allocate_cache(local_page_permutation, compressed_page_permutation)
        self.moe = self._build_moe(host_weights)
        if self.topology_experiment in {"shared_dram_sharded", "grouped_o_a_split_shared_dram"}:
            self.moe.configure_shared_dram_sharding()
        self._decode_constants()
        self._batch_lanes: tuple[MultichipDecoder, ...] = ()
        if max_batch_size > 1:
            lanes = []
            for lane_idx in range(max_batch_size):
                lane = copy.copy(self)
                lane.max_batch_size = 1
                lane._batch_lanes = ()
                if lane_idx:
                    lane.cache = lane._allocate_cache(local_page_permutation, compressed_page_permutation)
                    lane._decode_constants()
                lanes.append(lane)
            self._batch_lanes = tuple(lanes)

        self.dense_compute_kernel_config = ttnn.init_device_compute_kernel_config(
            mesh_device.arch(),
            math_fidelity=ttnn.MathFidelity.LoFi,
            math_approx_mode=False,
            fp32_dest_acc_en=False,
            packer_l1_acc=True,
        )
        compact_guards: dict[int, ttnn.Tensor] = {}
        for decoder in (self, *self._batch_lanes):
            decoder.dense_compute_kernel_config = self.dense_compute_kernel_config
            decoder._sinkhorn_iters = self.optimization_policy.sinkhorn_iters
            if decoder.decode_index_guard is None or decoder.cache.indexer is None:
                continue
            guard_dtype = decoder.cache.indexer.tensor.dtype
            if decoder.decode_index_guard.dtype == guard_dtype:
                continue
            old_guard = decoder.decode_index_guard
            compact_guard = compact_guards.get(id(old_guard))
            if compact_guard is None:
                compact_guard = ttnn.typecast(old_guard, guard_dtype)
                compact_guards[id(old_guard)] = compact_guard
                ttnn.deallocate(old_guard)
            decoder.decode_index_guard = compact_guard

    def _tp_tensor(
        self,
        tensor: torch.Tensor,
        *,
        shard_dim: int,
        dtype: ttnn.DataType,
    ) -> ttnn.Tensor:
        return ttnn.from_torch(
            tensor.contiguous(),
            device=self.mesh_device,
            mesh_mapper=_flat_shard_mapper(self.mesh_device, shard_dim),
            dtype=dtype,
            layout=ttnn.TILE_LAYOUT,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )

    def _forget_optimized_weight(self, weight: ttnn.Tensor | None) -> None:
        if weight is None:
            return
        weight_id = id(weight)
        interleaved = self._dram_interleaved_weights.pop(weight_id, None)
        self._dram_linear_weight_ids.discard(weight_id)
        self._dram_linear_roles.pop(weight_id, None)
        self._optimized_dense_weight_ids.discard(weight_id)
        ttnn.deallocate(weight)
        if interleaved is not None and interleaved is not weight:
            ttnn.deallocate(interleaved)

    def _configure_tp_dram_linear(self, attribute: str, role: str) -> None:
        """Adapt the optimized decode DRAM program to a rank-local dense row."""

        weight = getattr(self, attribute)
        k, n = weight.shape[-2], weight.shape[-1]
        dram_grid = self.mesh_device.dram_grid_size()
        dram_cores = dram_grid.x
        grid = ttnn.CoreRangeSet(
            {ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(dram_grid.x - 1, dram_grid.y - 1))}
        )
        shard_width = math.ceil(n / (32 * dram_cores)) * 32
        memory = ttnn.MemoryConfig(
            ttnn.TensorMemoryLayout.WIDTH_SHARDED,
            ttnn.BufferType.DRAM,
            ttnn.ShardSpec(grid, (k, shard_width), ttnn.ShardOrientation.ROW_MAJOR),
        )
        sharded = ttnn.to_memory_config(weight, memory)
        setattr(self, attribute, sharded)
        self._dram_linear_weight_ids.add(id(sharded))
        self._dram_interleaved_weights[id(sharded)] = weight
        self._dram_linear_roles[id(sharded)] = role
        self._optimized_dense_weight_ids.add(id(sharded))

    def _upload_dense_weights(self, state: Mapping[str, torch.Tensor]) -> None:
        """Keep optimized replicated projections and replace material TP rows."""

        super()._upload_dense_weights(state)
        p = self._prefix
        dense_dtype = ttnn.bfloat4_b

        # CSA's optimized single-chip path packs Q-B and index-Q.  Q-B is
        # head-parallel here while the independent indexer stays replicated,
        # so the packed QR tensor is intentionally split at load time.
        if self._packed_qr_projection is not None:
            self._forget_optimized_weight(self._packed_qr_projection)
            self._packed_qr_projection = None
            self._packed_qr_projection_ranges = {}
        else:
            self._forget_optimized_weight(self.q_b)
        self.q_b = self._tp_tensor(
            state[f"{p}.attn.wq_b.weight"].transpose(0, 1),
            shard_dim=-1,
            dtype=dense_dtype,
        )
        self._optimized_dense_weight_ids.add(id(self.q_b))
        if self.kind.attention is AttentionKind.CSA:
            # The old index_q object was deallocated when the packed QR weight
            # was formed.  Upload the folded single-chip value independently.
            self.index_q = self._weight(state[f"{p}.attn.indexer.wq_b.weight"], dtype=dense_dtype)
            self._optimized_dense_weight_ids.add(id(self.index_q))

        old_grouped = self.o_a
        grouped_interleaved = self._grouped_output_interleaved_weight
        self._forget_optimized_weight(old_grouped)
        if grouped_interleaved is not None and grouped_interleaved is not old_grouped:
            ttnn.deallocate(grouped_interleaved)
        self._grouped_output_interleaved_weight = None
        self._grouped_output_input_memory = None
        self._grouped_output_output_memory = None
        self._grouped_output_program = None
        wo_a = state[f"{p}.attn.wo_a.weight"].reshape(
            self.config.o_groups,
            self.config.o_lora_rank,
            self.config.grouped_attention_width,
        )
        self.o_a = self._tp_tensor(wo_a.transpose(-2, -1).unsqueeze(0), shard_dim=1, dtype=dense_dtype)
        self._optimized_dense_weight_ids.add(id(self.o_a))
        if self.topology_experiment in {"grouped_o_a_split", "grouped_o_a_split_shared_dram"}:
            self._configure_grouped_o_a_split(wo_a, dense_dtype)

        self._forget_optimized_weight(self.o_b)
        self.o_b = self._tp_tensor(
            state[f"{p}.attn.wo_b.weight"].transpose(0, 1),
            shard_dim=-2,
            dtype=dense_dtype,
        )
        self._optimized_dense_weight_ids.add(id(self.o_b))
        self._configure_tp_dram_linear("q_b", "q_b")
        self._configure_tp_dram_linear("o_b", "o_b")

        ttnn.deallocate(self.attention_sink)
        self.attention_sink = self._tp_tensor(
            state[f"{p}.attn.attn_sink"].reshape(1, -1, 1, 1),
            shard_dim=1,
            dtype=ttnn.bfloat16,
        )

    def _configure_grouped_o_a_split(self, wo_a: torch.Tensor, dtype: ttnn.DataType) -> None:
        """Create two exact B=1 DRAM-sharded O-A rows per TP rank for A/B."""

        dram_size = self.mesh_device.dram_grid_size()
        dram_cores = dram_size.x * dram_size.y
        if dram_cores != 8:
            raise ValueError(f"grouped O-A split A/B requires eight DRAM banks, got {dram_cores}")
        dram_grid = ttnn.CoreRangeSet(
            {
                ttnn.CoreRange(
                    ttnn.CoreCoord(0, 0),
                    ttnn.CoreCoord(dram_size.x - 1, dram_size.y - 1),
                )
            }
        )
        weights = []
        for local_group in range(self.config.o_groups // TP_DEGREE):
            # Contiguous TP chunks are pairs: rank r owns groups 2r and 2r+1.
            group_row = wo_a[local_group::2].transpose(-2, -1).unsqueeze(0)
            weight = self._tp_tensor(group_row, shard_dim=1, dtype=dtype)
            memory = ttnn.MemoryConfig(
                ttnn.TensorMemoryLayout.WIDTH_SHARDED,
                ttnn.BufferType.DRAM,
                ttnn.ShardSpec(
                    dram_grid,
                    (weight.shape[-2], weight.shape[-1] // dram_cores),
                    ttnn.ShardOrientation.ROW_MAJOR,
                ),
            )
            weights.append(ttnn.to_memory_config(weight, memory))
        self._grouped_o_a_split_weights = tuple(weights)
        worker_grid = ttnn.num_cores_to_corerangeset(
            dram_cores,
            self.mesh_device.compute_with_storage_grid_size(),
            row_wise=True,
        )
        self._grouped_o_a_split_input_memory = ttnn.create_sharded_memory_config_(
            shape=(32, self.config.grouped_attention_width // dram_cores),
            core_grid=worker_grid,
            strategy=ttnn.ShardStrategy.WIDTH,
            orientation=ttnn.ShardOrientation.ROW_MAJOR,
            use_height_and_width_as_shard_shape=True,
        )
        self._grouped_o_a_split_program = ttnn.MatmulMultiCoreReuseMultiCastDRAMShardedProgramConfig(
            in0_block_w=16,
            per_core_M=1,
            per_core_N=1,
            fused_activation=None,
        )

    def _build_moe(self, host: HostLayerWeights) -> MultichipDeepSeekSparseMoE:
        p = self._prefix
        return MultichipDeepSeekSparseMoE(
            self.mesh_device,
            host.expert_w1,
            host.expert_w2,
            host.expert_w3,
            host.tensors[f"{p}.ffn.shared_experts.w1.weight"],
            host.tensors[f"{p}.ffn.shared_experts.w2.weight"],
            host.tensors[f"{p}.ffn.shared_experts.w3.weight"],
            hidden_size=self.config.hidden_size,
            intermediate_size=self.config.moe_intermediate_size,
            num_experts=self.config.num_experts,
            top_k=self.config.num_experts_per_tok,
            limit=self.config.swiglu_limit,
            weights_dtype=ttnn.bfloat4_b,
        )

    def _allocate_cache(
        self,
        local_permutation: Sequence[int] | None,
        compressed_permutation: Sequence[int] | None,
    ) -> DecoderCache:
        """Allocate stack-feasible replicated cache banks.

        Local attention and raw compressor histories are bounded page rings;
        compressed attention/index banks remain full-context and one-to-one.
        The same layout is used on every TP rank because the model has one KV
        head and sharding it would turn each token into another collective.
        """

        shapes = multichip_cache_shapes(self.config, self.layer_idx, self.max_context)
        local_physical, local_logical, local_width = shapes["local"]
        local = self._page_tensor(
            local_physical,
            local_logical,
            local_width,
            cyclic=True,
            permutation=_cyclic_permutation(
                local_permutation,
                logical_pages=local_logical,
                physical_pages=local_physical,
            ),
        )
        compressed_shape = shapes["compressed"]
        if compressed_shape is None:
            return DecoderCache(self.max_context, local, None, None, None, None, None, None)

        compressed_physical, compressed_logical, compressed_width = compressed_shape
        compressed = self._page_tensor(
            compressed_physical,
            compressed_logical,
            compressed_width,
            cyclic=False,
            permutation=compressed_permutation,
        )
        compressor_shape = shapes["compressor"]
        if compressor_shape is None:
            raise RuntimeError("compressed attention cache is missing its compressor history")
        compressor_physical, compressor_logical, compressor_width = compressor_shape
        compressor = self._page_tensor(
            compressor_physical,
            compressor_logical,
            compressor_width,
            cyclic=True,
            permutation=None,
        )
        indexer_shape = shapes["indexer"]
        if indexer_shape is None:
            return DecoderCache(
                self.max_context,
                local,
                compressed,
                compressor,
                compressor,
                None,
                None,
                None,
            )

        indexer_physical, indexer_logical, indexer_width = indexer_shape
        indexer = self._page_tensor(
            indexer_physical,
            indexer_logical,
            indexer_width,
            cyclic=False,
            permutation=None,
        )
        return DecoderCache(
            self.max_context,
            local,
            compressed,
            compressor,
            compressor,
            indexer,
            compressor,
            compressor,
        )

    def _moe_forward(self, x: ttnn.Tensor, input_ids: ttnn.Tensor) -> ttnn.Tensor:
        """Reduce once after all rank-local active-expert chunks are joined."""

        self.moe.use_shared_dram_sharding = bool(self.moe._shared_dram_programs) and x.shape[2] == 1
        try:
            return _all_reduce_partial(super()._moe_forward(x, input_ids))
        finally:
            self.moe.use_shared_dram_sharding = False

    def _paged_update(self, cache: PagedTensor, value: ttnn.Tensor, position: ttnn.Tensor) -> None:
        """Update full caches normally and bounded histories through TTNN's ring mode."""

        logical_rows = len(cache.host_page_table) * self.config.page_size
        if cache.rows >= logical_rows:
            return super()._paged_update(cache, value, position)

        padded = ttnn.pad(value, [(0, 0), (0, 0), (0, 31), (0, 0)], 0.0)
        shard = ttnn.ShardSpec(
            ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(0, 0))}),
            [32, value.shape[-1]],
            ttnn.ShardOrientation.ROW_MAJOR,
        )
        memory = ttnn.MemoryConfig(ttnn.TensorMemoryLayout.HEIGHT_SHARDED, ttnn.BufferType.L1, shard)
        padded = ttnn.to_memory_config(padded, memory)
        ttnn.experimental.paged_update_cache(
            cache.tensor,
            padded,
            update_idxs_tensor=position,
            page_table=cache.page_table,
            cache_position_modulo=cache.rows,
        )

    def _project_q_kv(
        self,
        x: ttnn.Tensor,
        positions: ttnn.Tensor,
    ) -> tuple[ttnn.Tensor, ttnn.Tensor, ttnn.Tensor, tuple[ttnn.Tensor, ttnn.Tensor]]:
        """Run optimized shared projections and form 16 complete local Q heads."""

        c = self.config
        cos, sin = self._rope_values(positions)
        if self._packed_attention_projection is None:
            q_a = self._optimized_linear(x, self.q_a)
            kv_projected = self._optimized_linear(x, self.kv)
            self._fused_attention_projections = {}
            if self.kind.compress_ratio:
                self._fused_attention_projections.update(
                    {
                        (id(self.comp_kv), id(self.comp_gate)): self._optimized_linear(x, self.comp_kv),
                        (id(self.comp_gate), id(self.comp_kv)): self._optimized_linear(x, self.comp_gate),
                    }
                )
            if self.kind.attention is AttentionKind.CSA:
                self._fused_attention_projections.update(
                    {
                        (id(self.index_comp_kv), id(self.index_comp_gate)): self._optimized_linear(
                            x, self.index_comp_kv
                        ),
                        (id(self.index_comp_gate), id(self.index_comp_kv)): self._optimized_linear(
                            x, self.index_comp_gate
                        ),
                    }
                )
                self._fused_index_weight_projection = self._optimized_linear(x, self.index_weight)
        else:
            packed = self._optimized_linear(x, self._packed_attention_projection)
            q_a = self._packed_projection(packed, self.q_a)
            kv_projected = self._packed_projection(packed, self.kv)
            self._fused_attention_projections = {}
            if self.kind.compress_ratio:
                self._fused_attention_projections.update(
                    {
                        key: self._packed_projection(packed, projection)
                        for key, projection in (
                            ((id(self.comp_kv), id(self.comp_gate)), self.comp_kv),
                            ((id(self.comp_gate), id(self.comp_kv)), self.comp_gate),
                        )
                    }
                )
            if self.kind.attention is AttentionKind.CSA:
                self._fused_attention_projections.update(
                    {
                        (id(self.index_comp_kv), id(self.index_comp_gate)): self._packed_projection(
                            packed, self.index_comp_kv
                        ),
                        (id(self.index_comp_gate), id(self.index_comp_kv)): self._packed_projection(
                            packed, self.index_comp_gate
                        ),
                    }
                )
                self._fused_index_weight_projection = self._packed_projection(packed, self.index_weight)

        carry_q_norm = (
            self.optimization_policy.carry_q_norm_shard
            and x.shape[2] == 1
            and self.kind.attention is not AttentionKind.CSA
        )
        qr = self._optimized_rms_norm(
            q_a,
            weight=self.q_a_norm,
            epsilon=c.rms_norm_eps,
            core_cap=(self.optimization_policy.dram_attention_input_cores if carry_q_norm else None),
            return_sharded=carry_q_norm,
        )
        q_projected = self._optimized_linear(qr, self.q_b)
        self._fused_index_q_projection = (
            self._optimized_linear(qr, self.index_q) if self.kind.attention is AttentionKind.CSA else None
        )
        local_heads = c.num_attention_heads // TP_DEGREE
        q = ttnn.reshape(q_projected, [1, x.shape[2], local_heads, c.head_dim])
        q = ttnn.permute(q, (0, 2, 1, 3))
        q = self._optimized_rms_norm(q, epsilon=c.rms_norm_eps)
        q = self._rope(q, cos, sin)
        kv = self._optimized_rms_norm(kv_projected, weight=self.kv_norm, epsilon=c.rms_norm_eps)
        kv = self._rope(ttnn.reshape(kv, [1, 1, x.shape[2], c.head_dim]), cos, sin)
        return qr, q, kv, (cos, sin)

    def _gathered_attention(
        self,
        q: ttnn.Tensor,
        bank: ttnn.Tensor,
        indices: ttnn.Tensor,
        mask: ttnn.Tensor,
    ) -> ttnn.Tensor:
        """Apply sink-aware attention independently to each rank's 16 heads."""

        q_len = q.shape[2]
        padded_k = _round_up(indices.shape[-1], 128)
        if padded_k != indices.shape[-1]:
            padding = padded_k - indices.shape[-1]
            indices = ttnn.pad(indices, [(0, 0), (0, padding)], 0)
            mask = ttnn.pad(mask, [(0, 0), (0, 0), (0, 0), (0, padding)], -65504.0)
        mask = ttnn.to_layout(mask, ttnn.TILE_LAYOUT)
        gathered = ttnn.embedding(ttnn.typecast(indices, ttnn.uint32), bank, layout=ttnn.TILE_LAYOUT)
        gathered = ttnn.reshape(gathered, [q_len, 1, indices.shape[-1], self.config.head_dim])
        if q_len == 1:
            return ttnn.transformer.scaled_dot_product_attention(
                q,
                gathered,
                gathered,
                attn_mask=mask,
                is_causal=False,
                scale=self.config.head_dim**-0.5,
                attention_sink=self.attention_sink,
                program_config=ttnn.SDPAProgramConfig(
                    compute_with_storage_grid_size=self.mesh_device.compute_with_storage_grid_size(),
                    q_chunk_size=32,
                    k_chunk_size=128,
                    exp_approx_mode=False,
                ),
                compute_kernel_config=self.compute_kernel_config,
            )

        q_batched = ttnn.permute(q, (0, 2, 1, 3))
        logits = ttnn.matmul(
            q_batched,
            ttnn.permute(gathered, (1, 0, 3, 2)),
            dtype=ttnn.bfloat16,
            compute_kernel_config=self.compute_kernel_config,
        )
        logits = ttnn.add(ttnn.mul(logits, self.config.head_dim**-0.5), ttnn.permute(mask, (1, 0, 2, 3)))
        sink = ttnn.repeat(ttnn.permute(self.attention_sink, (0, 2, 1, 3)), [1, q_len, 1, 1])
        probabilities = ttnn.softmax(
            ttnn.concat([logits, sink], dim=-1),
            dim=-1,
            compute_kernel_config=self.compute_kernel_config,
            numeric_stable=True,
        )
        probabilities = ttnn.slice(
            probabilities,
            [0, 0, 0, 0],
            [1, q_len, self.config.num_attention_heads // TP_DEGREE, indices.shape[-1]],
        )
        out = ttnn.matmul(
            probabilities,
            ttnn.permute(gathered, (1, 0, 2, 3)),
            dtype=ttnn.bfloat16,
            compute_kernel_config=self.compute_kernel_config,
        )
        return ttnn.permute(out, (0, 2, 1, 3))

    def _indexer_topk(
        self,
        q: ttnn.Tensor,
        weights: ttnn.Tensor,
        index_bank: ttnn.Tensor,
        valid_entries: ttnn.Tensor,
        ordinals: ttnn.Tensor | None = None,
    ) -> tuple[ttnn.Tensor, ttnn.Tensor]:
        """Score replicated CSA inputs without treating TP ranks as sequence ranks."""

        cfg = ttnn.IndexerScoreProgramConfig(q_chunk_size=32, k_chunk_size=64, head_group_size=0)
        q_len = q.shape[2]
        if q_len < 32:
            q = ttnn.pad(q, [(0, 0), (0, 0), (0, 32 - q_len), (0, 0)], 0.0)
            weights = ttnn.pad(weights, [(0, 0), (0, 0), (0, 32 - q_len), (0, 0)], 0.0)
            valid_entries = ttnn.pad(valid_entries, [(0, 32 - q_len), (0, 0)], 0)
        logits = ttnn.experimental.indexer_score_dsa(
            q,
            index_bank,
            weights,
            chunk_start_idx=index_bank.shape[2] - 32,
            program_config=cfg,
            # Axis 0 is tensor parallel, while axis 1 has extent one.  Naming
            # the latter as SP keeps every replicated TP rank at causal rank
            # zero instead of applying the op's default whole-mesh Sq stride.
            seq_shard_axes=[INDEXER_SEQUENCE_AXIS],
        )
        if ordinals is None:
            ordinals = ttnn.arange(0, index_bank.shape[2], 1, device=self.mesh_device, dtype=ttnn.int32)
            ordinals = ttnn.reshape(ordinals, [1, index_bank.shape[2]])
        ordinals = ttnn.reshape(ordinals, [1, 1, 1, index_bank.shape[2]])
        limits = ttnn.reshape(valid_entries, [1, 1, 32, 1])
        valid = ttnn.lt(ordinals, limits)
        logits = ttnn.where(valid, logits, float("-inf"))
        indices = ttnn.experimental.topk_large_indices(
            logits,
            k=self.config.index_topk,
            valid_length=index_bank.shape[2],
        )
        selected_limits = ttnn.repeat(
            ttnn.reshape(valid_entries, [1, 1, 32, 1]),
            [1, 1, 1, self.config.index_topk],
        )
        selected_limits = ttnn.typecast(selected_limits, ttnn.uint32)
        selected_valid = ttnn.lt(indices, selected_limits)
        selected_mask = ttnn.where(selected_valid, 0.0, ATTENTION_MASK_VALUE)
        selected_mask = ttnn.typecast(selected_mask, ttnn.bfloat16)
        selected_mask = ttnn.permute(selected_mask, (2, 1, 0, 3))
        selected_mask = ttnn.slice(
            selected_mask,
            [0, 0, 0, 0],
            [q_len, 1, 1, self.config.index_topk],
        )
        return (
            ttnn.slice(indices, [0, 0, 0, 0], [1, 1, q_len, self.config.index_topk]),
            selected_mask,
        )

    def _attention_prefill(self, x: ttnn.Tensor, plan: PrefillPlan) -> ttnn.Tensor:
        """Preserve optimized paged prefill with a rank-local Q-head slice."""

        c = self.config
        qr, q, kv, rope = self._project_q_kv(x, plan.position_ids)
        compressed = index_entries = index_bank = None
        if self.kind.compress_ratio and plan.seq_len >= self.kind.compress_ratio:
            compressed = self._compress_prefill(
                x,
                plan.position_ids,
                self.comp_kv,
                self.comp_gate,
                self.comp_ape,
                self.comp_norm,
                c.head_dim,
                rotate_hadamard=False,
            )
        if self.kind.attention is AttentionKind.CSA and plan.seq_len >= self.kind.compress_ratio:
            index_entries = self._compress_prefill(
                x,
                plan.position_ids,
                self.index_comp_kv,
                self.index_comp_gate,
                self.index_comp_ape,
                self.index_comp_norm,
                c.index_head_dim,
                rotate_hadamard=True,
            )
            score_rows = _round_up(max(c.index_topk, index_entries.shape[2]), 32)
            score_pad = score_rows - index_entries.shape[2] + 32
            guard = ttnn.zeros(
                [1, 1, score_pad, c.index_head_dim],
                dtype=ttnn.bfloat16,
                layout=ttnn.TILE_LAYOUT,
                device=self.mesh_device,
            )
            index_bank = ttnn.concat([index_entries, guard], dim=2)
        self._fill_prefill_cache(kv, compressed, index_entries, plan)
        if self.kind.compress_ratio:
            self._fill_raw_prefill_state(
                x,
                plan.position_ids,
                self.comp_kv,
                self.comp_gate,
                self.comp_ape,
                self.cache.compressor_kv,
                self.cache.compressor_score,
                plan,
            )
        if self.kind.attention is AttentionKind.CSA:
            self._fill_raw_prefill_state(
                x,
                plan.position_ids,
                self.index_comp_kv,
                self.index_comp_gate,
                self.index_comp_ape,
                self.cache.indexer_compressor_kv,
                self.cache.indexer_compressor_score,
                plan,
            )

        bank = ttnn.reshape(kv, [plan.seq_len, c.head_dim])
        if compressed is not None:
            bank = ttnn.concat([bank, ttnn.reshape(compressed, [compressed.shape[2], c.head_dim])], dim=0)
        outputs = []
        local_heads = c.num_attention_heads // TP_DEGREE
        for chunk in plan.chunks:
            q_chunk = ttnn.slice(q, [0, 0, chunk.start, 0], [1, local_heads, chunk.end, c.head_dim])
            indices = chunk.local_indices
            mask = chunk.local_mask
            if self.kind.attention is AttentionKind.HCA:
                if chunk.compressed_indices is not None:
                    indices = ttnn.concat([indices, chunk.compressed_indices], dim=-1)
                    mask = ttnn.concat([mask, chunk.compressed_mask], dim=-1)
            elif self.kind.attention is AttentionKind.CSA and index_bank is not None:
                if self._fused_index_q_projection is None:
                    raise RuntimeError("CSA index query escaped the fused QR projection")
                idx_q = ttnn.slice(
                    self._fused_index_q_projection,
                    [0, 0, chunk.start, 0],
                    [1, 1, chunk.end, c.index_n_heads * c.index_head_dim],
                )
                idx_q = ttnn.reshape(idx_q, [1, chunk.end - chunk.start, c.index_n_heads, c.index_head_dim])
                idx_q = ttnn.permute(idx_q, (0, 2, 1, 3))
                cos = ttnn.slice(rope[0], [0, 0, chunk.start, 0], [1, 1, chunk.end, c.rope_head_dim])
                sin = ttnn.slice(rope[1], [0, 0, chunk.start, 0], [1, 1, chunk.end, c.rope_head_dim])
                idx_q = self._rope(idx_q, cos, sin)
                idx_q = ttnn.matmul(idx_q, self.index_hadamard)
                idx_w = ttnn.slice(
                    self._fused_index_weight_projection,
                    [0, 0, chunk.start, 0],
                    [1, 1, chunk.end, c.index_n_heads],
                )
                idx_w = ttnn.permute(idx_w, (0, 3, 2, 1))
                topk, topk_mask = self._indexer_topk(idx_q, idx_w, index_bank, chunk.compressed_counts)
                topk = ttnn.reshape(topk, [chunk.end - chunk.start, c.index_topk])
                flat_topk_mask = ttnn.reshape(topk_mask, [chunk.end - chunk.start, c.index_topk])
                topk = ttnn.typecast(topk, ttnn.int32)
                topk_valid = ttnn.typecast(ttnn.eq(flat_topk_mask, 0.0), ttnn.int32)
                topk = ttnn.add(ttnn.mul(topk, topk_valid), plan.seq_len)
                indices = ttnn.concat([indices, topk], dim=-1)
                mask = ttnn.concat([mask, topk_mask], dim=-1)
            outputs.append(self._gathered_attention(q_chunk, bank, indices, mask))
        attention = outputs[0] if len(outputs) == 1 else ttnn.concat(outputs, dim=2)
        attention = self._rope(attention, *rope, inverse=True)
        return self._grouped_output_projection(attention, plan.seq_len)

    def _grouped_output_projection(self, attention: ttnn.Tensor, seq_len: int) -> ttnn.Tensor:
        """Run local O groups and reduce the row-parallel O-B result."""

        c = self.config
        local_groups = c.o_groups // TP_DEGREE
        grouped = ttnn.permute(attention, (0, 2, 1, 3))
        grouped = ttnn.reshape(grouped, [1, seq_len, local_groups, c.grouped_attention_width])
        grouped = ttnn.permute(grouped, (0, 2, 1, 3))
        if self._grouped_o_a_split_weights and seq_len == 1:
            assert self._grouped_o_a_split_input_memory is not None
            assert self._grouped_o_a_split_program is not None
            outputs = []
            for local_group, weight in enumerate(self._grouped_o_a_split_weights):
                group = ttnn.slice(
                    grouped,
                    [0, local_group, 0, 0],
                    [1, local_group + 1, seq_len, c.grouped_attention_width],
                )
                group = ttnn.to_memory_config(group, self._grouped_o_a_split_input_memory)
                output = ttnn.matmul(
                    group,
                    weight,
                    program_config=self._grouped_o_a_split_program,
                    memory_config=ttnn.L1_WIDTH_SHARDED_MEMORY_CONFIG,
                    dtype=ttnn.bfloat16,
                    compute_kernel_config=self.dense_compute_kernel_config,
                )
                outputs.append(ttnn.sharded_to_interleaved(output, ttnn.L1_MEMORY_CONFIG))
            projected = ttnn.concat(outputs, dim=1)
        else:
            projected = ttnn.matmul(
                grouped,
                self.o_a,
                dtype=ttnn.bfloat16,
                compute_kernel_config=self.dense_compute_kernel_config,
            )
        projected = ttnn.permute(projected, (0, 2, 1, 3))
        projected = ttnn.reshape(projected, [1, 1, seq_len, local_groups * c.o_lora_rank])
        partial = self._optimized_linear(projected, self.o_b)
        return _all_reduce_partial(partial)


__all__ = [
    "CACHE_BFP8_TILE_BYTES",
    "CCL_NUM_LINKS",
    "DecodeTrace",
    "INDEXER_SEQUENCE_AXIS",
    "MULTICHIP_STRATEGY",
    "MultichipDecoder",
    "MultichipDeepSeekSparseMoE",
    "MultichipStrategy",
    "PagedTensor",
    "TARGET_MESH_SHAPE",
    "TP_AXIS",
    "TP_DEGREE",
    "multichip_cache_bytes",
    "multichip_cache_shapes",
    "multichip_stack_cache_bytes",
    "tensor_parallel_shapes",
]
