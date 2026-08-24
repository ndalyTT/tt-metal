from models.autoports.deepseek_ai_deepseek_v4_flash_0731.tools.capacity_analysis import (
    BACKBONE_LAYERS,
    OFFICIAL_CHECKPOINT_BYTES,
    REAP_EXPERTS,
    REAP_K160_CHECKPOINT_BYTES,
    expert_parameters,
    kv_cache_bound_bytes,
    official_backbone_bfp2_weight_bytes,
    official_backbone_gate_up_bfp2_weight_bytes,
    selected_capacity_per_device,
    target_backbone_weight_bytes,
    tt_cache_bytes_per_device,
)


def test_reap_backbone_bfp4_capacity_bound() -> None:
    result = target_backbone_weight_bytes(REAP_K160_CHECKPOINT_BYTES)
    assert result["routed_expert_parameters"] == expert_parameters(BACKBONE_LAYERS, REAP_EXPERTS)
    assert result["target_total_weight_bound_bytes"] == 106_754_287_766
    assert result["target_total_weight_bound_bytes"] < 128_000_000_000


def test_longest_requested_context_kv_bound() -> None:
    # Longest requested ISL plus 512 output tokens is exactly 2**17.
    assert kv_cache_bound_bytes(130_560 + 512) == 907_411_456


def test_full_expert_bfp2_capacity_alternative() -> None:
    result = official_backbone_bfp2_weight_bytes(166_878_536_440)
    assert result["target_total_weight_bound_bytes"] == 95_968_730_817
    assert result["target_total_weight_bound_bytes"] < 128_000_000_000


def test_exact_architecture_gate_up_bfp2_candidate() -> None:
    index_bound = official_backbone_gate_up_bfp2_weight_bytes(OFFICIAL_CHECKPOINT_BYTES)
    assert index_bound["target_gate_up_bfp2_bytes"] == 57_713_623_040
    assert index_bound["target_down_bfp4_bytes"] == 51_942_260_736
    assert index_bound["target_total_weight_bound_bytes"] == 119_054_180_033
    assert tt_cache_bytes_per_device(130_560 + 512) == 541_220_896
    capacity = selected_capacity_per_device(130_560 + 512)
    assert capacity["required_lower_bound_bytes"] == 31_267_920_576
    assert capacity["headroom_lower_bound_bytes"] == 2_642_374_976

    advertised = selected_capacity_per_device(1_048_576)
    assert advertised["required_lower_bound_bytes"] == 35_449_405_632
    assert advertised["headroom_lower_bound_bytes"] == -1_539_110_080

    # The arithmetic boundary is not a runnable claim: its 196 KB margin omits
    # activations, traces, sampler state, scratch, program state, and allocator
    # slack. The all-resident qualified context remains 131,072.
    boundary = selected_capacity_per_device(710_784)
    above_boundary = selected_capacity_per_device(710_785)
    assert boundary["headroom_lower_bound_bytes"] == 196_000
    assert above_boundary["headroom_lower_bound_bytes"] == -277_600
