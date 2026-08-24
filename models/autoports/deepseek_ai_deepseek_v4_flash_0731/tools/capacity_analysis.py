#!/usr/bin/env python3
"""Reproducible QuietBox2 capacity accounting for DeepSeek-V4-Flash-0731.

The selected candidate retains the official checkpoint, all 256 experts, and
the exact architecture. Routed W1/W3 are converted to TT BFP2_B while routed
W2/down and shared experts remain BFP4_B. The runtime context is the longest
requested ISL+OSL (130560+512 = 131072), and the two distinct RoPE table pairs
are shared across layers.

Measured selected-layout values are used for the per-device fit calculation.
This remains a lower bound rather than an allocator fit proof: activations,
trace/sampler state, scratch, program state, and allocator slack are excluded.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

REQUESTED_ISLS = (128, 1024, 4096, 8192, 16384, 32768, 65536, 130560)
DEFAULT_OSL = 512

# QuietBox2 has two p300c cards / four Blackhole ASICs, 32 GB per ASIC.
DEVICE_COUNT = 4
BYTES_PER_DEVICE_DECIMAL = 32_000_000_000
BYTES_PER_DEVICE_BINARY = 32 * 1024**3

# Sizes recorded by the upstream checkpoint indexes at the pinned revisions.
OFFICIAL_CHECKPOINT_BYTES = 166_878_536_440
REAP_K160_CHECKPOINT_BYTES = 107_803_320_952

# Official shards 46-48 are the optional DSpark MTP blocks.
OFFICIAL_MTP_SHARD_BYTES = (3_610_455_184, 3_560_111_960, 3_692_775_244)

# REAP shards 46-48 contain the optional DSpark MTP blocks.  Sizes are the
# x-linked-size values served by Hugging Face at revision ddc04540efda3d2a.
REAP_MTP_SHARD_BYTES = (2_326_148_888, 2_275_805_664, 2_408_468_964)

BACKBONE_LAYERS = 43
MTP_SCOPES = 3
ORIGINAL_EXPERTS = 256
REAP_EXPERTS = 160
HIDDEN_SIZE = 4096
MOE_INTERMEDIATE_SIZE = 2048
EXPERT_PROJECTIONS = 3

MXFP4_BYTES_PER_VALUE = 0.5 + 1.0 / 32.0
BFP4_B_BYTES_PER_VALUE = 0.5 + 1.0 / 16.0
BFP2_B_BYTES_PER_VALUE = 0.25 + 1.0 / 16.0
BFP8_B_EXPANSION_BOUND = 17.0 / 16.0

# Measured selected-layout p300c values from
# doc/multichip_decoder/capacity_weights.csv and tt/model.py.
USABLE_DRAM_PER_DEVICE = 33_910_295_552
STOCK_WEIGHTS_EXCLUDING_ROPE_PER_DEVICE = 41_624_869_376
STOCK_ROUTED_GATE_UP_BFP4_PER_DEVICE = 25_971_130_368
ROUTED_GATE_UP_BFP2_PER_DEVICE = 14_428_405_760
DECODE_CONSTANTS_PER_DEVICE = 45_545_632
TERMINAL_WEIGHTS_PER_DEVICE = 531_898_368
PAGE_SIZE = 32
BFP8_B_TILE_BYTES = 1088

# Official sparse-attention parameters.  The first 43 entries are backbone
# layers; the trailing three correspond to DSpark MTP scopes.
COMPRESS_RATIOS = (
    0,
    0,
    4,
    128,
    4,
    128,
    4,
    128,
    4,
    128,
    4,
    128,
    4,
    128,
    4,
    128,
    4,
    128,
    4,
    128,
    4,
    128,
    4,
    128,
    4,
    128,
    4,
    128,
    4,
    128,
    4,
    128,
    4,
    128,
    4,
    128,
    4,
    128,
    4,
    128,
    4,
    128,
    4,
    0,
    0,
    0,
)
SLIDING_WINDOW = 128
KV_HEAD_DIM = 512
INDEX_HEAD_DIM = 128
KV_ELEMENT_BYTES = 2  # Conservative BF16 cache bound.


def read_index_total(path: Path | None, fallback: int) -> int:
    if path is None:
        return fallback
    with path.open(encoding="utf-8") as handle:
        return int(json.load(handle)["metadata"]["total_size"])


def expert_parameters(scopes: int, experts: int) -> int:
    return scopes * experts * EXPERT_PROJECTIONS * HIDDEN_SIZE * MOE_INTERMEDIATE_SIZE


def target_backbone_weight_bytes(reap_total_bytes: int) -> dict[str, int]:
    mtp_source_bytes = sum(REAP_MTP_SHARD_BYTES)
    backbone_source_bytes = reap_total_bytes - mtp_source_bytes
    routed_params = expert_parameters(BACKBONE_LAYERS, REAP_EXPERTS)
    routed_source_bytes = int(routed_params * MXFP4_BYTES_PER_VALUE)
    nonexpert_source_bytes = backbone_source_bytes - routed_source_bytes
    if nonexpert_source_bytes < 0:
        raise ValueError("checkpoint accounting produced negative non-expert bytes")

    routed_bfp4_bytes = int(routed_params * BFP4_B_BYTES_PER_VALUE)
    conservative_nonexpert_bytes = math.ceil(nonexpert_source_bytes * BFP8_B_EXPANSION_BOUND)
    return {
        "source_backbone_bytes": backbone_source_bytes,
        "routed_expert_parameters": routed_params,
        "source_routed_mxfp4_bytes": routed_source_bytes,
        "source_nonexpert_bytes": nonexpert_source_bytes,
        "target_routed_bfp4_bytes": routed_bfp4_bytes,
        "target_nonexpert_bound_bytes": conservative_nonexpert_bytes,
        "target_total_weight_bound_bytes": routed_bfp4_bytes + conservative_nonexpert_bytes,
    }


def official_backbone_bfp2_weight_bytes(official_total_bytes: int) -> dict[str, int]:
    """Capacity-only alternative retaining all 256 experts at TT BFP2_B."""
    backbone_source_bytes = official_total_bytes - sum(OFFICIAL_MTP_SHARD_BYTES)
    routed_params = expert_parameters(BACKBONE_LAYERS, ORIGINAL_EXPERTS)
    routed_source_bytes = int(routed_params * MXFP4_BYTES_PER_VALUE)
    nonexpert_source_bytes = backbone_source_bytes - routed_source_bytes
    routed_bfp2_bytes = int(routed_params * BFP2_B_BYTES_PER_VALUE)
    conservative_nonexpert_bytes = math.ceil(nonexpert_source_bytes * BFP8_B_EXPANSION_BOUND)
    return {
        "source_backbone_bytes": backbone_source_bytes,
        "routed_expert_parameters": routed_params,
        "source_routed_mxfp4_bytes": routed_source_bytes,
        "source_nonexpert_bytes": nonexpert_source_bytes,
        "target_routed_bfp2_bytes": routed_bfp2_bytes,
        "target_nonexpert_bound_bytes": conservative_nonexpert_bytes,
        "target_total_weight_bound_bytes": routed_bfp2_bytes + conservative_nonexpert_bytes,
    }


def official_backbone_gate_up_bfp2_weight_bytes(official_total_bytes: int) -> dict[str, int]:
    """Checkpoint-index bound for official W1/W3 BFP2 and W2 BFP4 storage."""

    backbone_source_bytes = official_total_bytes - sum(OFFICIAL_MTP_SHARD_BYTES)
    projection_params = BACKBONE_LAYERS * ORIGINAL_EXPERTS * HIDDEN_SIZE * MOE_INTERMEDIATE_SIZE
    routed_source_bytes = int(3 * projection_params * MXFP4_BYTES_PER_VALUE)
    nonexpert_source_bytes = backbone_source_bytes - routed_source_bytes
    gate_up_bfp2_bytes = int(2 * projection_params * BFP2_B_BYTES_PER_VALUE)
    down_bfp4_bytes = int(projection_params * BFP4_B_BYTES_PER_VALUE)
    conservative_nonexpert_bytes = math.ceil(nonexpert_source_bytes * BFP8_B_EXPANSION_BOUND)
    return {
        "source_backbone_bytes": backbone_source_bytes,
        "routed_projection_parameters": projection_params,
        "source_routed_mxfp4_bytes": routed_source_bytes,
        "source_nonexpert_bytes": nonexpert_source_bytes,
        "target_gate_up_bfp2_bytes": gate_up_bfp2_bytes,
        "target_down_bfp4_bytes": down_bfp4_bytes,
        "target_nonexpert_bound_bytes": conservative_nonexpert_bytes,
        "target_total_weight_bound_bytes": gate_up_bfp2_bytes + down_bfp4_bytes + conservative_nonexpert_bytes,
    }


def kv_cache_bound_bytes(sequence_length: int) -> int:
    """BF16 bound for target-model attention and indexer caches, batch size 1."""
    cache_elements = 0
    for ratio in COMPRESS_RATIOS[:BACKBONE_LAYERS]:
        positions = SLIDING_WINDOW
        if ratio:
            positions += math.ceil(sequence_length / ratio)
        cache_elements += positions * KV_HEAD_DIM
        if ratio == 4:
            cache_elements += math.ceil(sequence_length / ratio) * INDEX_HEAD_DIM
    return cache_elements * KV_ELEMENT_BYTES


def _round_up(value: int, alignment: int) -> int:
    return (value + alignment - 1) // alignment * alignment


def tt_cache_bytes_per_device(sequence_length: int) -> int:
    """Exact selected replicated BFP8 cache plus metadata for all 43 layers."""

    logical_pages = math.ceil(sequence_length / PAGE_SIZE)

    def bank_bytes(physical_pages: int, bank_logical_pages: int, width: int) -> int:
        elements = physical_pages * PAGE_SIZE * width
        if elements % 1024:
            raise ValueError("cache bank must be tile aligned")
        payload = elements // 1024 * BFP8_B_TILE_BYTES
        page_table = _round_up(bank_logical_pages * 4, 32)
        row_lut = _round_up(bank_logical_pages * PAGE_SIZE * 4, 32)
        return payload + page_table + row_lut

    def ring_pages(live_rows: int) -> int:
        return min(logical_pages, math.ceil(live_rows / PAGE_SIZE) + 1)

    total = 0
    for ratio in COMPRESS_RATIOS[:BACKBONE_LAYERS]:
        total += bank_bytes(ring_pages(SLIDING_WINDOW), logical_pages, KV_HEAD_DIM)
        if not ratio:
            continue
        compressed_pages = math.ceil(math.ceil(sequence_length / ratio) / PAGE_SIZE)
        total += bank_bytes(compressed_pages, compressed_pages, KV_HEAD_DIM)
        raw_rows = 2 * ratio if ratio == 4 else ratio
        compressor_width = 4 * KV_HEAD_DIM + 4 * INDEX_HEAD_DIM if ratio == 4 else 2 * KV_HEAD_DIM
        total += bank_bytes(ring_pages(raw_rows), logical_pages, compressor_width)
        if ratio == 4:
            total += bank_bytes(compressed_pages + 1, compressed_pages + 1, INDEX_HEAD_DIM)
    return total


def shared_rope_bytes_per_device(sequence_length: int) -> int:
    """Two compressed-state variants of BF16 cos/sin plus one 32x32 transform."""

    return 2 * 2 * sequence_length * 64 * 2 + 32 * 32 * 2


def selected_capacity_per_device(sequence_length: int) -> dict[str, int]:
    quantized_weights_excluding_rope = (
        STOCK_WEIGHTS_EXCLUDING_ROPE_PER_DEVICE - STOCK_ROUTED_GATE_UP_BFP4_PER_DEVICE + ROUTED_GATE_UP_BFP2_PER_DEVICE
    )
    rope = shared_rope_bytes_per_device(sequence_length)
    cache = tt_cache_bytes_per_device(sequence_length)
    required = (
        quantized_weights_excluding_rope + rope + cache + DECODE_CONSTANTS_PER_DEVICE + TERMINAL_WEIGHTS_PER_DEVICE
    )
    return {
        "quantized_weights_excluding_rope_bytes": quantized_weights_excluding_rope,
        "shared_rope_bytes": rope,
        "kv_cache_bytes": cache,
        "decode_constant_bytes": DECODE_CONSTANTS_PER_DEVICE,
        "terminal_weight_bytes": TERMINAL_WEIGHTS_PER_DEVICE,
        "required_lower_bound_bytes": required,
        "usable_bytes": USABLE_DRAM_PER_DEVICE,
        "headroom_lower_bound_bytes": USABLE_DRAM_PER_DEVICE - required,
    }


def gb(value: int) -> float:
    return value / 1_000_000_000


def gib(value: int) -> float:
    return value / 1024**3


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--official-index", type=Path)
    parser.add_argument("--reap-index", type=Path)
    parser.add_argument("--json", action="store_true", help="emit machine-readable JSON")
    args = parser.parse_args()

    official_bytes = read_index_total(args.official_index, OFFICIAL_CHECKPOINT_BYTES)
    reap_bytes = read_index_total(args.reap_index, REAP_K160_CHECKPOINT_BYTES)
    reap_weights = target_backbone_weight_bytes(reap_bytes)
    all_bfp2_alternative = official_backbone_bfp2_weight_bytes(official_bytes)
    selected_index_bound = official_backbone_gate_up_bfp2_weight_bytes(official_bytes)
    decimal_capacity = DEVICE_COUNT * BYTES_PER_DEVICE_DECIMAL
    binary_capacity = DEVICE_COUNT * BYTES_PER_DEVICE_BINARY

    sweeps = []
    for isl in REQUESTED_ISLS:
        total_tokens = isl + DEFAULT_OSL
        capacity = selected_capacity_per_device(total_tokens)
        sweeps.append(
            {
                "isl": isl,
                "osl": DEFAULT_OSL,
                "total_tokens": total_tokens,
                **capacity,
            }
        )

    report = {
        "quietbox2": {
            "device_count": DEVICE_COUNT,
            "capacity_decimal_bytes": decimal_capacity,
            "capacity_binary_bytes": binary_capacity,
        },
        "official_checkpoint": {
            "bytes": official_bytes,
            "fits_decimal_capacity": official_bytes <= decimal_capacity,
            "fits_binary_capacity": official_bytes <= binary_capacity,
        },
        "selected_target": {
            "checkpoint": "deepseek-ai/DeepSeek-V4-Flash-0731",
            "experts_per_scope": ORIGINAL_EXPERTS,
            "gate_up_weight_dtype": "TT BFP2_B",
            "down_and_shared_weight_dtype": "TT BFP4_B",
            "context": REQUESTED_ISLS[-1] + DEFAULT_OSL,
            "mtp_enabled": False,
            "selection_status": "qualified at context 131072 by CPU quality, all-resident TT, native generation, and vLLM gates",
            "checkpoint_index_bound": selected_index_bound,
            "measured_layout_bound_per_device": selected_capacity_per_device(REQUESTED_ISLS[-1] + DEFAULT_OSL),
        },
        "evaluated_alternatives": {
            "reap_k160_bfp4": {
                "selection_status": "rejected: pruned derivative, not the requested exact model",
                **reap_weights,
            },
            "all_routed_projections_bfp2": {
                "selection_status": "rejected by initial matrix screen: mean output PCC 0.8452",
                **all_bfp2_alternative,
            },
        },
        "sweep_capacity": sweeps,
    }

    assert not report["official_checkpoint"]["fits_binary_capacity"]
    assert sweeps[-1]["headroom_lower_bound_bytes"] == 2_642_374_976

    if args.json:
        print(json.dumps(report, indent=2))
        return

    print("DeepSeek-V4-Flash-0731 QuietBox2 capacity analysis")
    print(f"  official checkpoint: {gb(official_bytes):.3f} GB ({gib(official_bytes):.3f} GiB)")
    print(
        f"  4-device capacity:   {gb(decimal_capacity):.3f} GB conservative / {gib(binary_capacity):.3f} GiB physical"
    )
    print("  official checkpoint fits: NO (before KV cache or runtime allocations)")
    print()
    print("Candidate serving target: official 256-expert model, W1/W3 BFP2_B and W2/shared BFP4_B")
    final = sweeps[-1]
    print(f"  context:             {final['total_tokens']} tokens")
    print(f"  required/device:     {gb(final['required_lower_bound_bytes']):.3f} GB")
    print(f"  usable/device:       {gb(final['usable_bytes']):.3f} GB")
    print(f"  lower-bound margin:  {gb(final['headroom_lower_bound_bytes']):.3f} GB")
    print("  status:              qualified by real all-resident and end-to-end vLLM gates")
    print()
    print("Rejected matrix-only alternative: every routed projection in TT BFP2_B")
    print(f"  checkpoint-index weight bound: {gb(all_bfp2_alternative['target_total_weight_bound_bytes']):.3f} GB")
    print("  status:              rejected; direct checkpoint error is too high (mean output PCC 0.8452)")
    print()
    print(" ISL    OSL   total tokens   KV/device GB   required/device GB   margin GB")
    for row in sweeps:
        print(
            f"{row['isl']:>6}  {row['osl']:>5}  {row['total_tokens']:>12}"
            f"  {gb(row['kv_cache_bytes']):>12.3f}"
            f"  {gb(row['required_lower_bound_bytes']):>18.3f}"
            f"  {gb(row['headroom_lower_bound_bytes']):>9.3f}"
        )


if __name__ == "__main__":
    main()
