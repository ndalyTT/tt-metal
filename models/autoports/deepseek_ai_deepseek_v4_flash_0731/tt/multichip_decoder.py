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
from .functional_decoder import (
    ATTENTION_MASK_VALUE,
    HCA_CACHE_GATHER_CHUNK_ROWS,
    HostLayerWeights,
    PrefillPlan,
    _round_up,
)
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
STOCK_PRECISION_POLICY = "stock"
QUIETBOX2_MIXED_BFP2_POLICY = "quietbox2_mixed_bfp2"
QUIETBOX2_SELECTIVE_BFP4_POLICY = "quietbox2_selective_bfp4"
QUIETBOX2_SELECTIVE_BFP4_LAYERS = frozenset({2, 27, 29, 32, 34, 36, 41, 42})
SUPPORTED_PRECISION_POLICIES = (
    STOCK_PRECISION_POLICY,
    QUIETBOX2_MIXED_BFP2_POLICY,
    QUIETBOX2_SELECTIVE_BFP4_POLICY,
)
MOE_COMPUTE_PROFILES = ("lofi", "lofi_fp32", "hifi2", "hifi2_fp32")
DENSE_COMPUTE_PROFILES = ("lofi", "hifi2", "hifi4")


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


def _contiguous_page_runs(physical_pages: Sequence[int]) -> tuple[tuple[int, int], ...]:
    """Return half-open runs that never cross a physical page discontinuity."""

    pages = tuple(int(page) for page in physical_pages)
    if not pages:
        return ()
    runs = []
    start = 0
    for index in range(1, len(pages)):
        if pages[index] != pages[index - 1] + 1:
            runs.append((start, index))
            start = index
    runs.append((start, len(pages)))
    return tuple(runs)


def _flat_shard_mapper(mesh_device: ttnn.MeshDevice, dim: int):
    """Map one tensor dimension over all four ranks of the logical 4x1 ring."""

    return ttnn.create_mesh_mapper(
        mesh_device,
        ttnn.MeshMapperConfig(
            placements=[ttnn.PlacementShard(dim)],
            mesh_shape_override=ttnn.MeshShape([TP_DEGREE]),
        ),
    )


class _PersistentDecodeAllReduce:
    """Caller-owned exact-shape decode all-reduce buffers and semaphore."""

    def __init__(self, mesh_device: ttnn.MeshDevice) -> None:
        grid = ttnn.num_cores_to_corerangeset(
            64,
            mesh_device.compute_with_storage_grid_size(),
            row_wise=True,
        )
        self.input_memory = ttnn.MemoryConfig(
            ttnn.TensorMemoryLayout.WIDTH_SHARDED,
            ttnn.BufferType.L1,
            ttnn.ShardSpec(grid, [32, 64], ttnn.ShardOrientation.ROW_MAJOR),
        )
        self.output_memory = self.input_memory
        intermediate_memory = ttnn.MemoryConfig(
            ttnn.TensorMemoryLayout.WIDTH_SHARDED,
            ttnn.BufferType.L1,
            ttnn.ShardSpec(grid, [32, 256], ttnn.ShardOrientation.ROW_MAJOR),
        )
        self.buffer = ttnn.from_torch(
            torch.zeros((1, 1, 1, 4 * 4096), dtype=torch.bfloat16),
            device=mesh_device,
            mesh_mapper=ttnn.ReplicateTensorToMesh(mesh_device),
            dtype=ttnn.bfloat16,
            layout=ttnn.TILE_LAYOUT,
            memory_config=intermediate_memory,
        )
        self.semaphore = ttnn.create_global_semaphore(mesh_device, grid, 0)
        self.mesh_device = mesh_device

    def __call__(self, tensor: ttnn.Tensor) -> ttnn.Tensor:
        sharded = ttnn.to_memory_config(tensor, self.input_memory)
        reduced = ttnn.experimental.all_reduce_async(
            sharded,
            self.buffer,
            cluster_axis=TP_AXIS,
            mesh_device=self.mesh_device,
            multi_device_global_semaphore=self.semaphore,
            dtype=ttnn.bfloat16,
            memory_config=self.output_memory,
            topology=ttnn.Topology.Ring,
            num_links=CCL_NUM_LINKS,
        )
        return ttnn.sharded_to_interleaved(reduced, ttnn.DRAM_MEMORY_CONFIG)


class _FusedDecodeMatmulAllReduce:
    """Exact O-B matmul+reduce-scatter, followed by the required replication gather.

    This is the fused-CCL placement A/B.  Its persistent buffers and semaphore
    ownership follow the production Blackhole MMRS contract; the all-gather is
    retained because the current public/inter-layer residual contract is
    replicated.
    """

    def __init__(self, mesh_device: ttnn.MeshDevice, *, k: int, n: int) -> None:
        grid = (8, 6)
        worker_cores = ttnn.CoreRangeSet(
            {ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(grid[0] - 1, grid[1] - 1))}
        )
        self.program = ttnn.MatmulMultiCoreReuseMultiCastProgramConfig(
            compute_with_storage_grid_size=grid,
            in0_block_w=min(4, max(1, (k // 32) // grid[0])),
            out_subblock_h=1,
            out_subblock_w=1,
            per_core_M=1,
            per_core_N=math.ceil(n / 32 / grid[0]),
            out_block_w=max(1, math.ceil(n / 32 / grid[0]) // 2),
            transpose_mcast=False,
            fused_activation=None,
            fuse_batch=False,
            allowed_worker_cores=worker_cores,
        )

        def buffer(width: int) -> ttnn.Tensor:
            return ttnn.from_torch(
                torch.zeros((1, 1, 1, width), dtype=torch.bfloat16),
                device=mesh_device,
                mesh_mapper=ttnn.ReplicateTensorToMesh(mesh_device),
                dtype=ttnn.bfloat16,
                layout=ttnn.TILE_LAYOUT,
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
            )

        self.intermediate = buffer(n)
        self.output = buffer(n // TP_DEGREE)
        semaphore_grid = ttnn.CoreRangeSet(
            {
                ttnn.CoreRange(
                    ttnn.CoreCoord(0, 0),
                    ttnn.CoreCoord(
                        mesh_device.compute_with_storage_grid_size().x - 1,
                        mesh_device.compute_with_storage_grid_size().y - 1,
                    ),
                )
            }
        )
        self.rs_semaphores = [ttnn.create_global_semaphore(mesh_device, semaphore_grid, 0) for _ in range(3)]
        self.barrier = ttnn.create_global_semaphore(mesh_device, semaphore_grid, 0)
        self.num_links = int(os.environ.get("DSV4_MMRS_LINKS", "1"))
        if self.num_links not in {1, 2}:
            raise ValueError(f"MMRS link experiment must use one or two links, got {self.num_links}")

    def __call__(
        self,
        activation: ttnn.Tensor,
        weight: ttnn.Tensor,
        compute_kernel_config: ttnn.DeviceComputeKernelConfig,
        *,
        gather_output: bool = True,
    ) -> ttnn.Tensor:
        _, fractured = ttnn.experimental.matmul_reduce_scatter_async(
            activation,
            weight,
            persistent_intermediate_buffer=self.intermediate,
            persistent_output_buffer=self.output,
            dim=3,
            multi_device_global_semaphore=self.rs_semaphores,
            reduce_scatter_core_grid_offset=(0, 6),
            barrier_semaphore=self.barrier,
            num_links=self.num_links,
            memory_config_rs=ttnn.DRAM_MEMORY_CONFIG,
            topology=ttnn.Topology.Ring,
            subdevice_id=None,
            memory_config_mm=ttnn.DRAM_MEMORY_CONFIG,
            program_config=self.program,
            compute_kernel_config=compute_kernel_config,
        )
        if not gather_output:
            return fractured
        return ttnn.all_gather(
            fractured,
            dim=3,
            num_links=CCL_NUM_LINKS,
            topology=ttnn.Topology.Ring,
            cluster_axis=TP_AXIS,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )


def _all_reduce_partial(
    tensor: ttnn.Tensor,
    persistent_decode: _PersistentDecodeAllReduce | None = None,
    *,
    ccl_dtype: str = "bf16",
) -> ttnn.Tensor:
    """Turn a row-parallel partial into the replicated layer-boundary value."""

    if ccl_dtype not in {"bf16", "bfp8"}:
        raise ValueError(f"unknown multichip CCL dtype experiment {ccl_dtype!r}")
    if persistent_decode is not None and tensor.shape[2] == 1:
        if ccl_dtype != "bf16":
            raise ValueError("persistent decode CCL and reduced CCL dtype experiments must be isolated")
        return persistent_decode(tensor)
    partial = ttnn.typecast(tensor, ttnn.bfloat8_b) if ccl_dtype == "bfp8" else tensor
    reduced = ttnn.all_reduce(
        partial,
        num_links=CCL_NUM_LINKS,
        topology=ttnn.Topology.Ring,
        cluster_axis=TP_AXIS,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )
    return ttnn.typecast(reduced, ttnn.bfloat16) if ccl_dtype == "bfp8" else reduced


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
        routed_gate_up_dtype: ttnn.DataType | None = None,
        compute_profile: str = "lofi",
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
        self.weights_dtype = weights_dtype
        self.routed_gate_up_dtype = weights_dtype if routed_gate_up_dtype is None else routed_gate_up_dtype
        if compute_profile not in MOE_COMPUTE_PROFILES:
            raise ValueError(f"unknown multichip MoE compute profile {compute_profile!r}")
        self.compute_profile = compute_profile
        if self.weights_dtype != ttnn.bfloat4_b:
            raise ValueError(f"routed down and shared experts require BFLOAT4_B, got {self.weights_dtype}")
        if self.routed_gate_up_dtype not in {ttnn.bfloat2_b, ttnn.bfloat4_b}:
            raise ValueError(
                "routed gate/up experts require BFLOAT2_B or BFLOAT4_B, " f"got {self.routed_gate_up_dtype}"
            )
        self.projection_experiment = os.environ.get("DSV4_MULTICHIP_MOE_PROJECTION", "packed")
        if self.projection_experiment not in {"packed", "separate"}:
            raise ValueError(f"unknown multichip MoE projection experiment {self.projection_experiment!r}")
        self.compute_kernel_config = ttnn.init_device_compute_kernel_config(
            mesh_device.arch(),
            math_fidelity={
                "lofi": ttnn.MathFidelity.LoFi,
                "lofi_fp32": ttnn.MathFidelity.LoFi,
                "hifi2": ttnn.MathFidelity.HiFi2,
                "hifi2_fp32": ttnn.MathFidelity.HiFi2,
            }[compute_profile],
            math_approx_mode=False,
            fp32_dest_acc_en=compute_profile.endswith("_fp32"),
            packer_l1_acc=True,
        )

        def upload(weight: torch.Tensor, shard_dim: int, dtype: ttnn.DataType) -> ttnn.Tensor:
            return ttnn.from_torch(
                weight.contiguous(),
                device=mesh_device,
                mesh_mapper=_flat_shard_mapper(mesh_device, shard_dim),
                dtype=dtype,
                layout=ttnn.TILE_LAYOUT,
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
            )

        # sparse_matmul consumes [1,E,K,N].  Arrange gate/up as four adjacent
        # rank blocks before sharding so one fused projection gives each rank
        # [gate_r, up_r], rather than assigning whole gate/up halves to ranks.
        routed_gate = expert_w1.transpose(-2, -1)
        routed_up = expert_w3.transpose(-2, -1)
        routed_gate_chunks = routed_gate.chunk(TP_DEGREE, dim=-1)
        routed_up_chunks = routed_up.chunk(TP_DEGREE, dim=-1)
        if self.projection_experiment == "packed":
            routed_gate_up = torch.cat(
                [
                    torch.cat((gate_chunk, up_chunk), dim=-1)
                    for gate_chunk, up_chunk in zip(routed_gate_chunks, routed_up_chunks, strict=True)
                ],
                dim=-1,
            )
            self.routed_gate_up = upload(routed_gate_up.unsqueeze(0), -1, self.routed_gate_up_dtype)
            self.routed_gate = None
            self.routed_up = None
        else:
            self.routed_gate_up = None
            self.routed_gate = upload(routed_gate.unsqueeze(0), -1, self.routed_gate_up_dtype)
            self.routed_up = upload(routed_up.unsqueeze(0), -1, self.routed_gate_up_dtype)
        self.routed_down = upload(expert_w2.transpose(-2, -1).unsqueeze(0), -2, self.weights_dtype)
        shared_gate = shared_w1.transpose(-2, -1)
        shared_up = shared_w3.transpose(-2, -1)
        shared_gate_chunks = shared_gate.chunk(TP_DEGREE, dim=-1)
        shared_up_chunks = shared_up.chunk(TP_DEGREE, dim=-1)
        if self.projection_experiment == "packed":
            shared_gate_up = torch.cat(
                [
                    torch.cat((gate_chunk, up_chunk), dim=-1)
                    for gate_chunk, up_chunk in zip(shared_gate_chunks, shared_up_chunks, strict=True)
                ],
                dim=-1,
            )
            self.shared_gate_up = upload(shared_gate_up, -1, self.weights_dtype)
            self.shared_gate = None
            self.shared_up = None
        else:
            self.shared_gate_up = None
            self.shared_gate = upload(shared_gate, -1, self.weights_dtype)
            self.shared_up = upload(shared_up, -1, self.weights_dtype)
        self.shared_down = upload(shared_w2.transpose(-2, -1), -2, self.weights_dtype)

        gate_grid = (8, int(os.environ.get("DSV4_ROUTED_GATE_GRID_Y", "2")))
        gate_block = int(os.environ.get("DSV4_ROUTED_GATE_BLOCK", "16"))
        gate_subblock_default = "2" if self.projection_experiment == "packed" else "1"
        self.gate_up_program = _optimized_sparse_program(
            k=hidden_size,
            n=(2 if self.projection_experiment == "packed" else 1) * self.local_intermediate_size,
            grid=gate_grid,
            in0_block_w=gate_block,
            out_subblock_w=int(os.environ.get("DSV4_ROUTED_GATE_SUBBLOCK", gate_subblock_default)),
        )
        down_grid = (8, int(os.environ.get("DSV4_ROUTED_DOWN_GRID_Y", "4")))
        self.down_program = _optimized_sparse_program(
            k=self.local_intermediate_size,
            n=hidden_size,
            grid=down_grid,
            in0_block_w=int(os.environ.get("DSV4_ROUTED_DOWN_BLOCK", "16")),
            out_subblock_w=int(os.environ.get("DSV4_ROUTED_DOWN_SUBBLOCK", "4")),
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
        # The optimized multichip pass selected four wider K shards.  It keeps
        # the exact eight-bank weight distribution but halves worker fanout
        # and wins decode without changing the prefill path.
        shared_down_input_cores = int(os.environ.get("DSV4_SHARED_DOWN_INPUT_CORES", "4"))
        shared_down_block = int(os.environ.get("DSV4_SHARED_DOWN_BLOCK", "4"))
        gate_attributes = (
            [("shared_gate_up", dram_cores, 16, 1)]
            if self.projection_experiment == "packed"
            else [("shared_gate", dram_cores, 16, 1), ("shared_up", dram_cores, 16, 1)]
        )
        for attribute, input_cores, in0_block_w, per_core_n in (
            *gate_attributes,
            ("shared_down", shared_down_input_cores, shared_down_block, 2),
        ):
            weight = getattr(self, attribute)
            k, n = tuple(weight.shape)[-2:]
            if k % dram_cores or n % (32 * dram_cores):
                raise ValueError(f"{attribute} shape {(k, n)} cannot shard exactly over eight DRAM banks")
            if k % (32 * input_cores) or (k // (32 * input_cores)) % in0_block_w:
                raise ValueError(
                    f"{attribute} K tiles {k // 32} cannot use {input_cores} input cores and block {in0_block_w}"
                )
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
            worker_grid = ttnn.num_cores_to_corerangeset(
                input_cores,
                self.mesh_device.compute_with_storage_grid_size(),
                row_wise=True,
            )
            self._shared_input_memories[attribute] = ttnn.create_sharded_memory_config_(
                shape=(32, k // input_cores),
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
            if self.projection_experiment == "packed":
                gate_up = self._sparse_projection(token, self.routed_gate_up, indices, self.gate_up_program)
                gate_up = ttnn.reshape(gate_up, (self.top_k, 1, 2 * self.local_intermediate_size))
                gate = ttnn.slice(gate_up, [0, 0, 0], [self.top_k, 1, self.local_intermediate_size])
                up = ttnn.slice(
                    gate_up,
                    [0, 0, self.local_intermediate_size],
                    [self.top_k, 1, 2 * self.local_intermediate_size],
                )
            else:
                gate = ttnn.reshape(
                    self._sparse_projection(token, self.routed_gate, indices, self.gate_up_program),
                    (self.top_k, 1, self.local_intermediate_size),
                )
                up = ttnn.reshape(
                    self._sparse_projection(token, self.routed_up, indices, self.gate_up_program),
                    (self.top_k, 1, self.local_intermediate_size),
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

        if self.projection_experiment == "packed":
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
        else:
            shared_gate = self._shared_linear(hidden_l1, "shared_gate")
            shared_up = self._shared_linear(hidden_l1, "shared_up")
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
        deployment_precision: str = STOCK_PRECISION_POLICY,
        moe_compute_profile: str = "lofi",
        dense_compute_profile: str = "lofi",
        shared_rope: tuple[ttnn.Tensor, ttnn.Tensor, ttnn.Tensor] | None = None,
    ) -> None:
        self.experimental_policy_overrides = tuple(sorted(name for name in os.environ if name.startswith("DSV4_")))
        profile = optimization_profile or os.environ.get("DSV4_OPT_PROFILE", "optimized")
        if profile != "optimized":
            raise ValueError(
                "multichip decoder is qualified only against the optimized single-chip profile, " f"got {profile!r}"
            )
        if weights_dtype != ttnn.bfloat16:
            raise ValueError("multichip decoder requires the optimized baseline's BF16 stable-weight upload")
        if deployment_precision not in SUPPORTED_PRECISION_POLICIES:
            raise ValueError(
                f"unknown multichip precision policy {deployment_precision!r}; "
                f"expected one of {SUPPORTED_PRECISION_POLICIES}"
            )
        self.deployment_precision = deployment_precision
        if moe_compute_profile not in MOE_COMPUTE_PROFILES:
            raise ValueError(f"unknown multichip MoE compute profile {moe_compute_profile!r}")
        self.moe_compute_profile = moe_compute_profile
        if dense_compute_profile not in DENSE_COMPUTE_PROFILES:
            raise ValueError(f"unknown multichip dense compute profile {dense_compute_profile!r}")
        self.dense_compute_profile = dense_compute_profile
        self.optimization_policy = optimization_policy(profile)
        self._sinkhorn_iters = self.optimization_policy.sinkhorn_iters
        # A direct reduction of [1, S, 4, H] creates a 64 MiB tile-padded FP32
        # temporary at S=128.  Collapse the four lanes separately so repeated
        # prefills do not require a contiguous 8 MiB block in every DRAM bank.
        self.hc_collapse_strategy = "streamwise_fp32"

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
        self.ccl_dtype = os.environ.get("DSV4_MULTICHIP_CCL_DTYPE", "bf16")
        if self.ccl_dtype not in {"bf16", "bfp8"}:
            raise ValueError(f"unknown multichip CCL dtype experiment {self.ccl_dtype!r}")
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
        self.qr_projection_experiment = os.environ.get("DSV4_MULTICHIP_QR_PROJECTION", "separate")
        if self.qr_projection_experiment not in {"separate", "packed"}:
            raise ValueError(f"unknown multichip QR projection experiment {self.qr_projection_experiment!r}")
        self._tp_packed_qr_projection: ttnn.Tensor | None = None
        self._tp_packed_q_width = 0
        self._attention_decode_all_reduce: _PersistentDecodeAllReduce | None = None
        self._moe_decode_all_reduce: _PersistentDecodeAllReduce | None = None
        self.residual_layout = os.environ.get("DSV4_RESIDUAL_LAYOUT", "replicated")
        if self.residual_layout not in {"replicated", "fractured"}:
            raise ValueError(f"unknown residual layout experiment {self.residual_layout!r}")
        self.attention_ccl_placement = os.environ.get("DSV4_ATTENTION_CCL_PLACEMENT", "post_matmul_allreduce")
        if self.attention_ccl_placement not in {
            "post_matmul_allreduce",
            "fused_mmrs_replicated",
            "fused_mmrs_fractured",
        }:
            raise ValueError(f"unknown attention CCL placement experiment {self.attention_ccl_placement!r}")
        if (self.residual_layout == "fractured") != (self.attention_ccl_placement == "fused_mmrs_fractured"):
            raise ValueError("fractured residual and fused_mmrs_fractured placement must be selected together")
        self._attention_fused_mmrs: _FusedDecodeMatmulAllReduce | None = None
        self._o_b_input_cores_override = (
            int(os.environ["DSV4_O_B_INPUT_CORES"]) if "DSV4_O_B_INPUT_CORES" in os.environ else None
        )
        self._grouped_o_a_split_weights: tuple[ttnn.Tensor, ...] = ()
        self._grouped_o_a_split_input_memory: ttnn.MemoryConfig | None = None
        self._grouped_o_a_split_program: ttnn.MatmulMultiCoreReuseMultiCastDRAMShardedProgramConfig | None = None

        self._upload_dense_weights(host_weights.tensors)
        if shared_rope is None:
            self._upload_rope()
        else:
            self.rope_cos, self.rope_sin, self.rope_trans = shared_rope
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
            math_fidelity={
                "lofi": ttnn.MathFidelity.LoFi,
                "hifi2": ttnn.MathFidelity.HiFi2,
                "hifi4": ttnn.MathFidelity.HiFi4,
            }[dense_compute_profile],
            math_approx_mode=False,
            fp32_dest_acc_en=False,
            packer_l1_acc=True,
        )
        if self.attention_ccl_placement in {"fused_mmrs_replicated", "fused_mmrs_fractured"}:
            self._attention_fused_mmrs = _FusedDecodeMatmulAllReduce(
                mesh_device,
                k=self._dram_interleaved_weights[id(self.o_b)].shape[-2],
                n=self._dram_interleaved_weights[id(self.o_b)].shape[-1],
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

        ccl_mode = os.environ.get("DSV4_MULTICHIP_CCL_MODE", "default")
        if ccl_mode not in {"default", "persistent"}:
            raise ValueError(f"unknown multichip CCL mode experiment {ccl_mode!r}")
        if ccl_mode == "persistent":
            attention_ccl = _PersistentDecodeAllReduce(mesh_device)
            moe_ccl = _PersistentDecodeAllReduce(mesh_device)
            for decoder in (self, *self._batch_lanes):
                decoder._attention_decode_all_reduce = attention_ccl
                decoder._moe_decode_all_reduce = moe_ccl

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

        if self._packed_attention_projection is not None:
            # The generic optimized path first uploads Q-A/KV as BF16 and then
            # device-typecasts those TILE tensors to BFP4 before concatenating
            # them.  Blackhole's device conversion truncates this format and is
            # observably different from the round-to-nearest host BFP packer
            # used by every material TP weight below.  Upload the complete
            # logical [K,N] row directly from host so Q-A/KV use the same
            # source-faithful conversion without changing bytes or topology.
            # Compressed layers append compressor and indexer projections to
            # this row, so retaining only the Q-A/KV prefix would leave their
            # precomputed slice ranges pointing beyond the replacement tensor.
            old_packed = self._packed_attention_projection
            old_packed_width = int(old_packed.shape[-1])
            self._forget_optimized_weight(old_packed)
            packed_host_projections = [
                state[f"{p}.attn.wq_a.weight"].transpose(0, 1),
                state[f"{p}.attn.wkv.weight"].transpose(0, 1),
            ]
            if self.kind.compress_ratio:
                packed_host_projections.extend(
                    (
                        state[f"{p}.attn.compressor.wkv.weight"].transpose(0, 1),
                        state[f"{p}.attn.compressor.wgate.weight"].transpose(0, 1),
                    )
                )
            if self.kind.attention is AttentionKind.CSA:
                index_scale = self.config.index_head_dim**-0.5 * self.config.index_n_heads**-0.5
                packed_host_projections.extend(
                    (
                        state[f"{p}.attn.indexer.compressor.wkv.weight"].transpose(0, 1),
                        state[f"{p}.attn.indexer.compressor.wgate.weight"].transpose(0, 1),
                        (
                            state[f"{p}.attn.indexer.weights_proj.weight"].float() * index_scale
                        ).transpose(0, 1),
                    )
                )
            packed_host = torch.cat(packed_host_projections, dim=-1)
            if packed_host.shape[-1] != old_packed_width:
                raise RuntimeError(
                    f"host-packed attention width {packed_host.shape[-1]} != optimized width {old_packed_width}"
                )
            self._packed_attention_projection = self._to_tt(packed_host, dtype=dense_dtype)
            self._optimized_dense_weight_ids.add(id(self._packed_attention_projection))

        # CSA's optimized single-chip path packs Q-B and index-Q.  Q-B is
        # head-parallel here while the independent indexer stays replicated,
        # so the packed QR tensor is intentionally split at load time.
        if self._packed_qr_projection is not None:
            self._forget_optimized_weight(self._packed_qr_projection)
            self._packed_qr_projection = None
            self._packed_qr_projection_ranges = {}
        else:
            self._forget_optimized_weight(self.q_b)
        q_b_host = state[f"{p}.attn.wq_b.weight"].transpose(0, 1)
        if self.kind.attention is AttentionKind.CSA and self.qr_projection_experiment == "packed":
            # Every rank owns a different Q-B head slice but consumes the same
            # index-Q row.  Arrange four [local Q-B | replicated index-Q]
            # segments on host, then shard the segment axis so one matmul reads
            # QR once per rank and produces both projections.
            index_q_host = state[f"{p}.attn.indexer.wq_b.weight"].transpose(0, 1)
            q_b_chunks = torch.chunk(q_b_host, TP_DEGREE, dim=-1)
            self._tp_packed_q_width = q_b_chunks[0].shape[-1]
            packed_host = torch.cat(
                [torch.cat((q_b_chunk, index_q_host), dim=-1) for q_b_chunk in q_b_chunks],
                dim=-1,
            )
            self.q_b = None
            self.index_q = None
            self._tp_packed_qr_projection = self._tp_tensor(
                packed_host,
                shard_dim=-1,
                dtype=dense_dtype,
            )
            self._optimized_dense_weight_ids.add(id(self._tp_packed_qr_projection))
        else:
            self.q_b = self._tp_tensor(q_b_host, shard_dim=-1, dtype=dense_dtype)
            self._optimized_dense_weight_ids.add(id(self.q_b))
        if self.kind.attention is AttentionKind.CSA and self._tp_packed_qr_projection is None:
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
        if self._tp_packed_qr_projection is None:
            self._configure_tp_dram_linear("q_b", "q_b")
        else:
            self._configure_tp_dram_linear("_tp_packed_qr_projection", "q_b")
        self._configure_tp_dram_linear("o_b", "o_b")

        ttnn.deallocate(self.attention_sink)
        self.attention_sink = self._tp_tensor(
            state[f"{p}.attn.attn_sink"].reshape(1, -1, 1, 1),
            shard_dim=1,
            dtype=ttnn.bfloat16,
        )

        router_dtype = os.environ.get("DSV4_MULTICHIP_ROUTER_DTYPE", "bf16")
        router_tt_dtype = {
            "fp32": None,
            "bf16": ttnn.bfloat16,
            "bfp8": ttnn.bfloat8_b,
        }.get(router_dtype)
        if router_dtype not in {"fp32", "bf16", "bfp8"}:
            raise ValueError(f"unknown multichip router dtype experiment {router_dtype!r}")
        if router_tt_dtype is not None:
            old_gate_weight = self.gate_weight
            self.gate_weight = ttnn.typecast(old_gate_weight, router_tt_dtype)
            ttnn.deallocate(old_gate_weight)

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
            in0_block_w=int(os.environ.get("DSV4_GROUPED_O_A_BLOCK", "16")),
            per_core_M=1,
            per_core_N=1,
            fused_activation=None,
        )

    def _build_moe(self, host: HostLayerWeights) -> MultichipDeepSeekSparseMoE:
        p = self._prefix
        use_bfp2_gate_up = self.deployment_precision == QUIETBOX2_MIXED_BFP2_POLICY or (
            self.deployment_precision == QUIETBOX2_SELECTIVE_BFP4_POLICY
            and self.layer_idx not in QUIETBOX2_SELECTIVE_BFP4_LAYERS
        )
        routed_gate_up_dtype = ttnn.bfloat2_b if use_bfp2_gate_up else ttnn.bfloat4_b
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
            routed_gate_up_dtype=routed_gate_up_dtype,
            compute_profile=self.moe_compute_profile,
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
            partial = super()._moe_forward(x, input_ids)
            if getattr(self, "residual_layout", "replicated") == "fractured" and x.shape[2] == 1:
                return ttnn.reduce_scatter(
                    partial,
                    dim=3,
                    num_links=CCL_NUM_LINKS,
                    topology=ttnn.Topology.Ring,
                    cluster_axis=TP_AXIS,
                    memory_config=ttnn.DRAM_MEMORY_CONFIG,
                )
            persistent = getattr(self, "_moe_decode_all_reduce", None)
            return _all_reduce_partial(partial, persistent, ccl_dtype=self.ccl_dtype)
        finally:
            self.moe.use_shared_dram_sharding = False

    def decode_forward(
        self,
        hidden_streams: ttnn.Tensor,
        input_ids: ttnn.Tensor,
        current_pos: ttnn.Tensor,
    ) -> ttnn.Tensor:
        """Carry the residual-width shard through both mHC residual updates for A/B."""

        if self.residual_layout == "replicated":
            return super().decode_forward(hidden_streams, input_ids, current_pos)
        if self._batch_lanes:
            raise ValueError("fractured residual A/B is defined only for the measured single-lane decode")
        expected = (1, 1, self.config.hc_mult, self.config.hidden_size // TP_DEGREE)
        if tuple(hidden_streams.shape) != expected:
            raise ValueError(f"fractured hidden_streams shape {tuple(hidden_streams.shape)} != {expected}")

        def gather_residual(value: ttnn.Tensor) -> ttnn.Tensor:
            return ttnn.all_gather(
                value,
                dim=3,
                num_links=CCL_NUM_LINKS,
                topology=ttnn.Topology.Ring,
                cluster_axis=TP_AXIS,
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
            )

        def fractured_hc_post(
            output: ttnn.Tensor,
            residual: ttnn.Tensor,
            post: ttnn.Tensor,
            comb: ttnn.Tensor,
        ) -> ttnn.Tensor:
            seq = residual.shape[1]
            mixed = ttnn.matmul(
                comb,
                residual,
                transpose_a=True,
                dtype=ttnn.bfloat16,
                compute_kernel_config=self.compute_kernel_config,
            )
            return ttnn.addcmul(
                mixed,
                ttnn.reshape(output, [1, seq, 1, self.config.hidden_size // TP_DEGREE]),
                ttnn.reshape(post, [1, seq, self.config.hc_mult, 1]),
            )

        residual = hidden_streams
        gathered = gather_residual(residual)
        post, comb, collapsed = self._hc_pre(gathered, self.hc_attn_fn, self.hc_attn_base, self.hc_attn_scale)
        attention = self._attention_decode(
            self._optimized_rms_norm(collapsed, weight=self.attn_norm, epsilon=self.config.rms_norm_eps),
            current_pos,
        )
        residual = fractured_hc_post(attention, residual, post, comb)

        gathered = gather_residual(residual)
        post, comb, collapsed = self._hc_pre(gathered, self.hc_ffn_fn, self.hc_ffn_base, self.hc_ffn_scale)
        moe = self._moe_forward(
            self._optimized_rms_norm(
                collapsed,
                weight=self.ffn_norm,
                epsilon=self.config.rms_norm_eps,
                interleaved_memory=(
                    ttnn.L1_MEMORY_CONFIG if self.optimization_policy.ffn_norm_l1 else ttnn.DRAM_MEMORY_CONFIG
                ),
            ),
            input_ids,
        )
        return fractured_hc_post(moe, residual, post, comb)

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
        if self._tp_packed_qr_projection is None:
            q_projected = self._optimized_linear(qr, self.q_b)
            self._fused_index_q_projection = (
                self._optimized_linear(qr, self.index_q) if self.kind.attention is AttentionKind.CSA else None
            )
        else:
            packed_qr = self._optimized_linear(qr, self._tp_packed_qr_projection)
            q_projected = ttnn.slice(
                packed_qr,
                [0, 0, 0, 0],
                [packed_qr.shape[0], packed_qr.shape[1], packed_qr.shape[2], self._tp_packed_q_width],
            )
            self._fused_index_q_projection = ttnn.slice(
                packed_qr,
                [0, 0, 0, self._tp_packed_q_width],
                [packed_qr.shape[0], packed_qr.shape[1], packed_qr.shape[2], packed_qr.shape[-1]],
            )
        local_heads = c.num_attention_heads // TP_DEGREE
        q = ttnn.reshape(q_projected, [1, x.shape[2], local_heads, c.head_dim])
        q = ttnn.permute(q, (0, 2, 1, 3))
        q = self._optimized_rms_norm(q, epsilon=c.rms_norm_eps)
        q = self._rope(q, cos, sin)
        kv = self._optimized_rms_norm(kv_projected, weight=self.kv_norm, epsilon=c.rms_norm_eps)
        if getattr(self, "_decode_boundary_capture", None) is not None:
            self._capture_prefill_boundary("kv_rank", kv)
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
        self._capture_prefill_boundary("query_rank", qr)
        self._capture_prefill_boundary("query_heads", q)
        self._capture_prefill_boundary("kv_heads", kv)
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
        self._capture_prefill_boundary("attention_heads", attention)
        attention = self._rope(attention, *rope, inverse=True)
        self._capture_prefill_boundary("attention_heads_inverse_rope", attention)
        return self._grouped_output_projection(attention, plan.seq_len)

    def _streaming_fill_page_aligned(
        self,
        cache: PagedTensor,
        value: ttnn.Tensor,
        logical_start: int,
    ) -> None:
        """Fill a page-aligned logical cache interval through its page table."""

        page_size = self.config.page_size
        row_count = int(value.shape[2])
        if logical_start % page_size or row_count % page_size:
            raise ValueError(f"streaming cache fill must be page aligned, got start={logical_start}, rows={row_count}")
        first_page = logical_start // page_size
        page_count = row_count // page_size
        physical_pages = cache.host_page_table[first_page : first_page + page_count]
        # Blackhole paged_fill_cache silently leaves stale pages when one call
        # crosses a cyclic physical wrap (for example [3, 4, 0, 1]).  Keep
        # each call monotonically contiguous while retaining page-sized bulk
        # fills and the exact logical page table.
        for run_start, run_end in _contiguous_page_runs(physical_pages):
            page_table = ttnn.slice(
                cache.page_table,
                [0, first_page + run_start],
                [1, first_page + run_end],
            )
            run_value = (
                value
                if run_start == 0 and run_end == page_count
                else ttnn.slice(
                    value,
                    [0, 0, run_start * page_size, 0],
                    [value.shape[0], value.shape[1], run_end * page_size, value.shape[3]],
                )
            )
            self._paged_fill_cache(cache, run_value, page_table)
            if run_value is not value:
                ttnn.deallocate(run_value)

    def _streaming_raw_plan(
        self,
        input_ids: ttnn.Tensor,
        position_ids: ttnn.Tensor,
        block_start: int,
        valid_seq_len: int,
    ) -> PrefillPlan:
        """Describe the page containing the final real raw-compressor rows."""

        seq_len = int(input_ids.shape[-1])
        if not 1 <= valid_seq_len <= seq_len:
            raise ValueError(f"valid streaming length {valid_seq_len} outside [1, {seq_len}]")
        page_size = self.config.page_size
        fill_length = page_size
        fill_start = ((valid_seq_len - 1) // page_size) * page_size
        logical_start = block_start + fill_start
        if logical_start % page_size:
            raise ValueError(f"raw compressor fill start {logical_start} is not page aligned")
        first_page = logical_start // page_size
        page_count = fill_length // page_size
        compressor_page_table = ttnn.slice(
            self.cache.compressor_kv.page_table,
            [0, first_page],
            [1, first_page + page_count],
        )
        local_page_table = ttnn.slice(
            self.cache.local.page_table,
            [0, block_start // page_size],
            [1, (block_start + seq_len) // page_size],
        )
        return PrefillPlan(
            valid_seq_len,
            position_ids,
            input_ids,
            (),
            local_page_table,
            0,
            seq_len,
            None,
            compressor_page_table,
            fill_start,
            fill_length,
        )

    def _streaming_csa_boundary_entries(
        self,
        block_start: int,
    ) -> tuple[ttnn.Tensor, ttnn.Tensor, ttnn.Tensor] | None:
        """Rebuild CSA's first entry from the previous and current four-token halves."""

        if self.kind.attention is not AttentionKind.CSA or block_start == 0:
            return None
        projections = getattr(self, "_fused_prefill_projections", {})
        try:
            attention_kv, attention_score = projections[(id(self.comp_kv), id(self.comp_gate))]
            index_kv, index_score = projections[(id(self.index_comp_kv), id(self.index_comp_gate))]
        except KeyError as exc:
            raise RuntimeError("CSA boundary repair escaped the fused prefill projections") from exc

        previous_positions = self._to_tt(
            torch.arange(block_start - 4, block_start, dtype=torch.int32).reshape(1, -1),
            dtype=ttnn.int32,
            layout=ttnn.ROW_MAJOR_LAYOUT,
        )
        previous = self._cache_rows(self.cache.compressor_kv, previous_positions)
        current = ttnn.concat(
            [
                ttnn.slice(attention_kv, [0, 0, 0, 0], [1, 1, 4, attention_kv.shape[-1]]),
                ttnn.slice(attention_score, [0, 0, 0, 0], [1, 1, 4, attention_score.shape[-1]]),
                ttnn.slice(index_kv, [0, 0, 0, 0], [1, 1, 4, index_kv.shape[-1]]),
                ttnn.slice(index_score, [0, 0, 0, 0], [1, 1, 4, index_score.shape[-1]]),
            ],
            dim=-1,
        )
        current = ttnn.reshape(current, [1, 4, current.shape[-1]])
        if current.dtype != previous.dtype:
            current = ttnn.typecast(current, previous.dtype)
        raw = ttnn.concat([previous, current], dim=1)
        entry_position = self._to_tt(
            torch.tensor([block_start], dtype=torch.int32),
            dtype=ttnn.int32,
            layout=ttnn.ROW_MAJOR_LAYOUT,
        )
        cos, sin = self._rope_values(entry_position)

        def pool(
            offset: int,
            kv_width: int,
            score_width: int,
            width: int,
            norm: ttnn.Tensor,
            *,
            rotate_hadamard: bool,
        ) -> tuple[ttnn.Tensor, int]:
            history_kv = ttnn.slice(raw, [0, 0, offset], [1, 8, offset + kv_width])
            offset += kv_width
            history_score = ttnn.slice(raw, [0, 0, offset], [1, 8, offset + score_width])
            offset += score_width
            previous_kv = ttnn.slice(history_kv, [0, 0, 0], [1, 4, width])
            current_kv = ttnn.slice(history_kv, [0, 4, width], [1, 8, 2 * width])
            previous_score = ttnn.slice(history_score, [0, 0, 0], [1, 4, width])
            current_score = ttnn.slice(history_score, [0, 4, width], [1, 8, 2 * width])
            history_kv = ttnn.concat([previous_kv, current_kv], dim=1)
            history_score = ttnn.concat([previous_score, current_score], dim=1)
            pooled = ttnn.sum(
                ttnn.mul(history_kv, ttnn.softmax(history_score, dim=1)),
                dim=1,
                keepdim=True,
            )
            pooled = ttnn.rms_norm(
                ttnn.reshape(pooled, [1, 1, 1, width]),
                weight=norm,
                epsilon=self.config.rms_norm_eps,
            )
            pooled = self._rope(pooled, cos, sin)
            if rotate_hadamard:
                pooled = ttnn.matmul(pooled, self.index_hadamard)
            return pooled, offset

        attention_entry, offset = pool(
            0,
            self.comp_kv.shape[-1],
            self.comp_gate.shape[-1],
            self.config.head_dim,
            self.comp_norm,
            rotate_hadamard=False,
        )
        index_entry, offset = pool(
            offset,
            self.index_comp_kv.shape[-1],
            self.index_comp_gate.shape[-1],
            self.config.index_head_dim,
            self.index_comp_norm,
            rotate_hadamard=True,
        )
        if offset != raw.shape[-1]:
            raise RuntimeError(f"CSA boundary repair consumed {offset} of {raw.shape[-1]} packed columns")
        entry = self._to_tt(
            torch.tensor([block_start // self.kind.compress_ratio], dtype=torch.int32),
            dtype=ttnn.int32,
            layout=ttnn.ROW_MAJOR_LAYOUT,
        )
        return attention_entry, index_entry, entry

    def _attention_from_streaming_rows(
        self,
        q: ttnn.Tensor,
        gathered: ttnn.Tensor,
        mask: ttnn.Tensor,
    ) -> ttnn.Tensor:
        """Apply sink-aware attention to a query-specific gathered KV tensor."""

        q_len = int(q.shape[2])
        padded_k = _round_up(int(gathered.shape[2]), 128)
        if padded_k != gathered.shape[2]:
            padding = padded_k - gathered.shape[2]
            gathered = ttnn.pad(gathered, [(0, 0), (0, 0), (0, padding), (0, 0)], 0.0)
            mask = ttnn.pad(mask, [(0, 0), (0, 0), (0, 0), (0, padding)], ATTENTION_MASK_VALUE)
        mask = ttnn.to_layout(mask, ttnn.TILE_LAYOUT)
        q_batched = ttnn.permute(q, (0, 2, 1, 3))
        logits = ttnn.matmul(
            q_batched,
            ttnn.permute(gathered, (1, 0, 3, 2)),
            dtype=ttnn.bfloat16,
            compute_kernel_config=self.compute_kernel_config,
        )
        logits = ttnn.add(
            ttnn.mul(logits, self.config.head_dim**-0.5),
            ttnn.permute(mask, (1, 0, 2, 3)),
        )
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
            [1, q_len, self.config.num_attention_heads // TP_DEGREE, padded_k],
        )
        output = ttnn.matmul(
            probabilities,
            ttnn.permute(gathered, (1, 0, 2, 3)),
            dtype=ttnn.bfloat16,
            compute_kernel_config=self.compute_kernel_config,
        )
        return ttnn.permute(output, (0, 2, 1, 3))

    def _attention_streaming_block(
        self,
        x: ttnn.Tensor,
        input_ids: ttnn.Tensor,
        position_ids: ttnn.Tensor,
        block_start: int,
        valid_seq_len: int,
    ) -> ttnn.Tensor:
        """Run an exact 128-token block with bounded, cache-backed KV banks."""

        c = self.config
        seq_len = int(input_ids.shape[-1])
        if not 1 <= valid_seq_len <= seq_len:
            raise ValueError(f"valid streaming length {valid_seq_len} outside [1, {seq_len}]")
        _, q, kv, rope = self._project_q_kv(x, position_ids)
        streaming_capture = getattr(self, "_streaming_kv_capture", None)

        def capture_streaming_rows(name: str, value: ttnn.Tensor) -> None:
            if streaming_capture is None or block_start != streaming_capture[0]:
                return
            local_tensors = ttnn.get_device_tensors(value) or (value,)
            host = ttnn.to_torch(local_tensors[0])
            streaming_capture[1][name] = host.reshape(-1, c.head_dim).detach().float().cpu().clone()

        capture_streaming_rows("projected_bf16", kv)
        compressed = index_entries = None
        if self.kind.compress_ratio:
            compressed = self._compress_prefill(
                x,
                position_ids,
                self.comp_kv,
                self.comp_gate,
                self.comp_ape,
                self.comp_norm,
                c.head_dim,
                rotate_hadamard=False,
            )
        if self.kind.attention is AttentionKind.CSA:
            index_entries = self._compress_prefill(
                x,
                position_ids,
                self.index_comp_kv,
                self.index_comp_gate,
                self.index_comp_ape,
                self.index_comp_norm,
                c.index_head_dim,
                rotate_hadamard=True,
            )
        boundary_entries = self._streaming_csa_boundary_entries(block_start)

        # Save the previous 128-row tile-aligned window before the cyclic local
        # cache write can reuse their physical pages.  Current-block KV is
        # explicitly converted once to the same cache dtype used by the fill,
        # so attention and later decode observe the identical quantized rows.
        previous_count = min(block_start, c.sliding_window)
        previous_local = None
        if previous_count:
            previous_positions = self._to_tt(
                torch.arange(block_start - previous_count, block_start, dtype=torch.int32).reshape(1, -1),
                dtype=ttnn.int32,
                layout=ttnn.ROW_MAJOR_LAYOUT,
            )
            previous_local = self._cache_rows(self.cache.local, previous_positions)
            previous_local = ttnn.reshape(previous_local, [1, 1, previous_count, c.head_dim])
        cached_kv = (
            kv if kv.dtype == self.cache.local.tensor.dtype else ttnn.typecast(kv, self.cache.local.tensor.dtype)
        )
        capture_streaming_rows("cache_dtype", cached_kv)
        current_local = cached_kv
        if previous_local is not None and current_local.dtype != previous_local.dtype:
            current_local = ttnn.typecast(current_local, previous_local.dtype)
        local_bank = current_local if previous_local is None else ttnn.concat([previous_local, current_local], dim=2)
        local_bank = ttnn.reshape(local_bank, [previous_count + seq_len, c.head_dim])
        local_bank_start = block_start - previous_count
        local_fill_rows = _round_up(valid_seq_len, c.page_size)
        local_fill = ttnn.slice(
            cached_kv,
            [0, 0, 0, 0],
            [cached_kv.shape[0], cached_kv.shape[1], valid_seq_len, cached_kv.shape[3]],
        )
        if local_fill_rows != valid_seq_len:
            local_fill = ttnn.pad(
                local_fill,
                [(0, 0), (0, 0), (0, local_fill_rows - valid_seq_len), (0, 0)],
                0.0,
            )
        self._streaming_fill_page_aligned(self.cache.local, local_fill, block_start)
        if streaming_capture is not None and block_start == streaming_capture[0]:
            capture_positions = self._to_tt(
                torch.arange(block_start, block_start + seq_len, dtype=torch.int32).reshape(1, -1),
                dtype=ttnn.int32,
                layout=ttnn.ROW_MAJOR_LAYOUT,
            )
            readback = self._cache_rows(self.cache.local, capture_positions)
            capture_streaming_rows("readback", readback)
            ttnn.deallocate(readback)
            ttnn.deallocate(capture_positions)
        if self.kind.attention is AttentionKind.HCA:
            entry = self._to_tt(
                torch.tensor([block_start // self.kind.compress_ratio], dtype=torch.int32),
                dtype=ttnn.int32,
                layout=ttnn.ROW_MAJOR_LAYOUT,
            )
            self._paged_update(self.cache.compressed, compressed, entry)
        elif self.kind.attention is AttentionKind.CSA:
            entry_start = block_start // self.kind.compress_ratio
            self._streaming_fill_page_aligned(self.cache.compressed, compressed, entry_start)
            self._streaming_fill_page_aligned(self.cache.indexer, index_entries, entry_start)

        if self.kind.compress_ratio:
            raw_plan = self._streaming_raw_plan(input_ids, position_ids, block_start, valid_seq_len)
            self._fill_raw_prefill_state(
                x,
                position_ids,
                self.comp_kv,
                self.comp_gate,
                self.comp_ape,
                self.cache.compressor_kv,
                self.cache.compressor_score,
                raw_plan,
            )
            if self.kind.attention is AttentionKind.CSA:
                self._fill_raw_prefill_state(
                    x,
                    position_ids,
                    self.index_comp_kv,
                    self.index_comp_gate,
                    self.index_comp_ape,
                    self.cache.indexer_compressor_kv,
                    self.cache.indexer_compressor_score,
                    raw_plan,
                )
        if boundary_entries is not None and valid_seq_len >= self.kind.compress_ratio:
            attention_entry, index_entry, entry = boundary_entries
            self._paged_update(self.cache.compressed, attention_entry, entry)
            self._paged_update(self.cache.indexer, index_entry, entry)

        hca_bank = index_bank = index_ordinals = None
        total_entries = 0
        if self.kind.attention is AttentionKind.HCA:
            total_entries = (block_start + seq_len) // self.kind.compress_ratio
            logical = self._to_tt(
                torch.arange(total_entries, dtype=torch.int32).reshape(1, -1),
                dtype=ttnn.int32,
                layout=ttnn.ROW_MAJOR_LAYOUT,
            )
            hca_bank = self._cache_rows(self.cache.compressed, logical)
        elif self.kind.attention is AttentionKind.CSA:
            total_entries = (block_start + seq_len) // self.kind.compress_ratio
            score_rows = _round_up(max(c.index_topk, total_entries), 32)
            stored_rows = min(score_rows, self.cache.indexer.rows)
            physical_index = ttnn.reshape(
                self.cache.indexer.tensor,
                [1, 1, self.cache.indexer.rows, c.index_head_dim],
            )
            physical_index = ttnn.slice(
                physical_index,
                [0, 0, 0, 0],
                [1, 1, stored_rows, c.index_head_dim],
            )
            guard_rows = score_rows - stored_rows + 32
            guard = ttnn.slice(
                self.decode_index_guard,
                [0, 0, 0, 0],
                [1, 1, guard_rows, c.index_head_dim],
            )
            index_bank = ttnn.concat([physical_index, guard], dim=2)
            index_ordinals = ttnn.slice(
                self.decode_index_ordinals,
                [0, 0],
                [1, score_rows + 32],
            )

        outputs = []
        local_heads = c.num_attention_heads // TP_DEGREE
        offsets = torch.arange(1 - c.sliding_window, 1, dtype=torch.int32).reshape(1, -1)
        for chunk_start in range(0, seq_len, 32):
            chunk_end = chunk_start + 32
            q_chunk = ttnn.slice(q, [0, 0, chunk_start, 0], [1, local_heads, chunk_end, c.head_dim])
            q_positions = torch.arange(
                block_start + chunk_start,
                block_start + chunk_end,
                dtype=torch.int32,
            ).reshape(-1, 1)
            local_indices = q_positions + offsets
            local_valid = local_indices >= 0
            local_indices = local_indices.clamp(min=0)
            local_indices = local_indices - local_bank_start
            local_indices_tt = self._to_tt(
                local_indices,
                dtype=ttnn.int32,
                layout=ttnn.ROW_MAJOR_LAYOUT,
            )
            local_rows = ttnn.embedding(
                ttnn.typecast(local_indices_tt, ttnn.uint32),
                local_bank,
                layout=ttnn.TILE_LAYOUT,
            )
            gathered = ttnn.reshape(local_rows, [32, 1, c.sliding_window, c.head_dim])
            local_mask = torch.zeros_like(local_indices, dtype=torch.float32).masked_fill(
                ~local_valid,
                ATTENTION_MASK_VALUE,
            )
            mask = self._to_tt(
                local_mask.reshape(32, 1, 1, c.sliding_window),
                dtype=ttnn.bfloat16,
            )

            if self.kind.attention is AttentionKind.HCA:
                repeated_hca = ttnn.repeat(
                    ttnn.reshape(hca_bank, [1, 1, total_entries, c.head_dim]),
                    [32, 1, 1, 1],
                )
                counts = torch.div(
                    q_positions.squeeze(1) + 1,
                    self.kind.compress_ratio,
                    rounding_mode="floor",
                )
                ordinals = torch.arange(total_entries, dtype=torch.int32).reshape(1, -1)
                compressed_valid = ordinals < counts.reshape(-1, 1)
                compressed_mask = torch.zeros_like(compressed_valid, dtype=torch.float32).masked_fill(
                    ~compressed_valid,
                    ATTENTION_MASK_VALUE,
                )
                gathered = ttnn.concat([gathered, repeated_hca], dim=2)
                mask = ttnn.concat(
                    [
                        mask,
                        self._to_tt(
                            compressed_mask.reshape(32, 1, 1, total_entries),
                            dtype=ttnn.bfloat16,
                        ),
                    ],
                    dim=-1,
                )
            elif self.kind.attention is AttentionKind.CSA:
                idx_q = ttnn.slice(
                    self._fused_index_q_projection,
                    [0, 0, chunk_start, 0],
                    [1, 1, chunk_end, c.index_n_heads * c.index_head_dim],
                )
                idx_q = ttnn.reshape(idx_q, [1, 32, c.index_n_heads, c.index_head_dim])
                idx_q = ttnn.permute(idx_q, (0, 2, 1, 3))
                cos = ttnn.slice(rope[0], [0, 0, chunk_start, 0], [1, 1, chunk_end, c.rope_head_dim])
                sin = ttnn.slice(rope[1], [0, 0, chunk_start, 0], [1, 1, chunk_end, c.rope_head_dim])
                idx_q = self._rope(idx_q, cos, sin)
                idx_q = ttnn.matmul(idx_q, self.index_hadamard)
                idx_w = ttnn.slice(
                    self._fused_index_weight_projection,
                    [0, 0, chunk_start, 0],
                    [1, 1, chunk_end, c.index_n_heads],
                )
                idx_w = ttnn.permute(idx_w, (0, 3, 2, 1))
                counts = torch.div(
                    q_positions.squeeze(1) + 1,
                    self.kind.compress_ratio,
                    rounding_mode="floor",
                )
                counts_tt = self._to_tt(
                    counts.reshape(-1, 1),
                    dtype=ttnn.int32,
                    layout=ttnn.ROW_MAJOR_LAYOUT,
                )
                topk, topk_mask = self._indexer_topk(
                    idx_q,
                    idx_w,
                    index_bank,
                    counts_tt,
                    ordinals=index_ordinals,
                )
                topk = ttnn.reshape(topk, [32, c.index_topk])
                flat_topk_mask = ttnn.reshape(topk_mask, [32, c.index_topk])
                topk = ttnn.typecast(topk, ttnn.int32)
                topk_valid = ttnn.typecast(ttnn.eq(flat_topk_mask, 0.0), ttnn.int32)
                topk = ttnn.mul(topk, topk_valid)
                flat_topk = ttnn.reshape(topk, [1, 32 * c.index_topk])
                selected_parts = []
                for gather_start in range(0, flat_topk.shape[-1], HCA_CACHE_GATHER_CHUNK_ROWS):
                    gather_end = min(gather_start + HCA_CACHE_GATHER_CHUNK_ROWS, flat_topk.shape[-1])
                    selected_parts.append(
                        self._cache_rows(
                            self.cache.compressed,
                            ttnn.slice(flat_topk, [0, gather_start], [1, gather_end]),
                        )
                    )
                selected = selected_parts[0] if len(selected_parts) == 1 else ttnn.concat(selected_parts, dim=1)
                selected = ttnn.reshape(selected, [32, 1, c.index_topk, c.head_dim])
                gathered = ttnn.concat([gathered, selected], dim=2)
                mask = ttnn.concat([mask, topk_mask], dim=-1)
            outputs.append(self._attention_from_streaming_rows(q_chunk, gathered, mask))

        attention = outputs[0] if len(outputs) == 1 else ttnn.concat(outputs, dim=2)
        attention = self._rope(attention, *rope, inverse=True)
        return self._grouped_output_projection(attention, seq_len)

    def prefill_forward_block(
        self,
        hidden_streams: ttnn.Tensor,
        input_ids: ttnn.Tensor,
        position_ids: ttnn.Tensor,
        *,
        block_start: int | None = None,
        valid_seq_len: int | None = None,
    ) -> ttnn.Tensor:
        """Batch exact cache-backed attention for aligned 128-token prompt blocks."""

        seq_len = int(input_ids.shape[-1])
        valid_seq_len = seq_len if valid_seq_len is None else int(valid_seq_len)
        if not 1 <= valid_seq_len <= seq_len:
            raise ValueError(f"valid streaming length {valid_seq_len} outside [1, {seq_len}]")
        if (
            block_start is None
            or block_start < 0
            or block_start % 128
            or seq_len != 128
            or tuple(position_ids.shape) != (1, seq_len)
            or self.residual_layout != "replicated"
        ):
            return super().prefill_forward_block(
                hidden_streams,
                input_ids,
                position_ids,
                block_start=block_start,
            )
        if block_start + seq_len > self.max_context:
            raise ValueError(
                f"streaming block [{block_start}, {block_start + seq_len}) exceeds context {self.max_context}"
            )
        expected = (1, seq_len, self.config.hc_mult, self.config.hidden_size)
        if tuple(hidden_streams.shape) != expected:
            raise ValueError(f"hidden_streams shape {tuple(hidden_streams.shape)} != {expected}")

        residual = hidden_streams
        post, comb, collapsed = self._hc_pre(residual, self.hc_attn_fn, self.hc_attn_base, self.hc_attn_scale)
        attention = self._attention_streaming_block(
            self._optimized_rms_norm(
                collapsed,
                weight=self.attn_norm,
                epsilon=self.config.rms_norm_eps,
            ),
            input_ids,
            position_ids,
            block_start,
            valid_seq_len,
        )
        streams = self._hc_post(attention, residual, post, comb)
        residual = streams
        post, comb, collapsed = self._hc_pre(residual, self.hc_ffn_fn, self.hc_ffn_base, self.hc_ffn_scale)
        moe = self._moe_forward(
            self._optimized_rms_norm(
                collapsed,
                weight=self.ffn_norm,
                epsilon=self.config.rms_norm_eps,
                interleaved_memory=(
                    ttnn.L1_MEMORY_CONFIG if self.optimization_policy.ffn_norm_l1 else ttnn.DRAM_MEMORY_CONFIG
                ),
            ),
            input_ids,
        )
        return self._hc_post(moe, residual, post, comb)

    def _grouped_output_projection(self, attention: ttnn.Tensor, seq_len: int) -> ttnn.Tensor:
        """Run local O groups and reduce the row-parallel O-B result."""

        c = self.config
        local_groups = c.o_groups // TP_DEGREE
        if self._grouped_o_a_split_weights:
            if seq_len == 1:
                grouped = ttnn.permute(attention, (0, 2, 1, 3))
                grouped = ttnn.reshape(grouped, [1, seq_len, local_groups, c.grouped_attention_width])
                grouped = ttnn.permute(grouped, (0, 2, 1, 3))
                assert self._grouped_o_a_split_input_memory is not None
                assert self._grouped_o_a_split_program is not None
                input_memory = self._grouped_o_a_split_input_memory
                program = self._grouped_o_a_split_program
                group_inputs = [
                    ttnn.slice(
                        grouped,
                        [0, local_group, 0, 0],
                        [1, local_group + 1, seq_len, c.grouped_attention_width],
                    )
                    for local_group in range(local_groups)
                ]
            else:
                local_heads = c.num_attention_heads // TP_DEGREE
                heads_per_group = local_heads // local_groups
                input_memory = None
                program = None
                group_inputs = []
                for local_group in range(local_groups):
                    group = ttnn.slice(
                        attention,
                        [0, local_group * heads_per_group, 0, 0],
                        [1, (local_group + 1) * heads_per_group, seq_len, c.head_dim],
                    )
                    group = ttnn.permute(group, (0, 2, 1, 3))
                    group_inputs.append(ttnn.reshape(group, [1, 1, seq_len, c.grouped_attention_width]))
            outputs = []
            for group, weight in zip(group_inputs, self._grouped_o_a_split_weights, strict=True):
                if seq_len == 1:
                    assert input_memory is not None and program is not None
                    group = ttnn.to_memory_config(group, input_memory)
                    output = ttnn.matmul(
                        group,
                        weight,
                        program_config=program,
                        memory_config=ttnn.L1_WIDTH_SHARDED_MEMORY_CONFIG,
                        dtype=ttnn.bfloat16,
                        compute_kernel_config=self.dense_compute_kernel_config,
                    )
                    outputs.append(ttnn.sharded_to_interleaved(output, ttnn.L1_MEMORY_CONFIG))
                else:
                    interleaved_weight = ttnn.to_memory_config(weight, ttnn.DRAM_MEMORY_CONFIG)
                    outputs.append(
                        ttnn.matmul(
                            group,
                            interleaved_weight,
                            dtype=ttnn.bfloat16,
                            compute_kernel_config=self.dense_compute_kernel_config,
                        )
                    )
                    ttnn.deallocate(interleaved_weight)
            projected = ttnn.concat(outputs, dim=1)
        else:
            grouped = ttnn.permute(attention, (0, 2, 1, 3))
            grouped = ttnn.reshape(grouped, [1, seq_len, local_groups, c.grouped_attention_width])
            grouped = ttnn.permute(grouped, (0, 2, 1, 3))
            projected = ttnn.matmul(
                grouped,
                self.o_a,
                dtype=ttnn.bfloat16,
                compute_kernel_config=self.dense_compute_kernel_config,
            )
        projected = ttnn.permute(projected, (0, 2, 1, 3))
        projected = ttnn.reshape(projected, [1, 1, seq_len, local_groups * c.o_lora_rank])
        self._capture_prefill_boundary("output_lora", projected)
        if self._attention_fused_mmrs is not None and seq_len == 1:
            return self._attention_fused_mmrs(
                projected,
                self._dram_interleaved_weights[id(self.o_b)],
                self.dense_compute_kernel_config,
                gather_output=self.residual_layout == "replicated",
            )
        partial = self._optimized_linear(projected, self.o_b)
        return _all_reduce_partial(
            partial,
            self._attention_decode_all_reduce,
            ccl_dtype=self.ccl_dtype,
        )


__all__ = [
    "CACHE_BFP8_TILE_BYTES",
    "CCL_NUM_LINKS",
    "DecodeTrace",
    "DENSE_COMPUTE_PROFILES",
    "INDEXER_SEQUENCE_AXIS",
    "MULTICHIP_STRATEGY",
    "MOE_COMPUTE_PROFILES",
    "MultichipDecoder",
    "MultichipDeepSeekSparseMoE",
    "MultichipStrategy",
    "PagedTensor",
    "QUIETBOX2_MIXED_BFP2_POLICY",
    "QUIETBOX2_SELECTIVE_BFP4_LAYERS",
    "QUIETBOX2_SELECTIVE_BFP4_POLICY",
    "STOCK_PRECISION_POLICY",
    "SUPPORTED_PRECISION_POLICIES",
    "TARGET_MESH_SHAPE",
    "TP_AXIS",
    "TP_DEGREE",
    "multichip_cache_bytes",
    "multichip_cache_shapes",
    "multichip_stack_cache_bytes",
    "tensor_parallel_shapes",
]
