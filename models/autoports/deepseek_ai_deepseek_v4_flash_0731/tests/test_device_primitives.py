"""Single-chip primitive gates for the functional decoder's cache and attention path."""

from __future__ import annotations

import os

import pytest
import torch

import ttnn
from models.autoports.deepseek_ai_deepseek_v4_flash_0731.tt.sparse_moe import DeepSeekSparseMoE
from models.common.utility_functions import comp_pcc

pytestmark = pytest.mark.skipif(
    os.environ.get("RUN_DEEPSEEK_V4_FLASH_DEVICE_TESTS") != "1",
    reason="set RUN_DEEPSEEK_V4_FLASH_DEVICE_TESTS=1 for Blackhole device tests",
)


@pytest.fixture(scope="module")
def device():
    """Open the true four-chip parent and expose exactly one logical 1x1 submesh."""

    parent = ttnn.open_mesh_device(mesh_shape=ttnn.MeshShape(2, 2), trace_region_size=0)
    submesh = parent.create_submesh(ttnn.MeshShape(1, 1))
    try:
        assert tuple(submesh.shape) == (1, 1)
        assert submesh.get_num_devices() == 1
        yield submesh
    finally:
        ttnn.close_mesh_device(parent)


def test_permuted_paged_gather_and_tensor_position_update(device) -> None:
    page_table_host = torch.tensor([[2, 0, 3, 1]], dtype=torch.int32)
    page_table = ttnn.from_torch(
        page_table_host,
        dtype=ttnn.int32,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        device=device,
    )
    logical = torch.arange(128, dtype=torch.bfloat16).reshape(1, 1, 128, 1).expand(1, 1, 128, 32)
    physical = torch.zeros((4, 1, 32, 32), dtype=torch.bfloat16)
    for logical_page, physical_page in enumerate(page_table_host[0].tolist()):
        physical[physical_page, 0] = logical[0, 0, logical_page * 32 : (logical_page + 1) * 32]
    cache = ttnn.from_torch(physical, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device)

    positions_host = torch.tensor([[0, 31, 32, 37, 64, 95, 127]], dtype=torch.int32)
    positions = ttnn.from_torch(
        positions_host,
        dtype=ttnn.int32,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        device=device,
    )
    logical_page = ttnn.typecast(ttnn.div(positions, 32, rounding_mode="floor"), ttnn.uint32)
    physical_page = ttnn.gather(page_table, dim=-1, index=logical_page)
    rows = ttnn.add(ttnn.mul(physical_page, 32), ttnn.remainder(positions, 32))
    gathered = ttnn.embedding(
        ttnn.typecast(rows, ttnn.uint32),
        ttnn.reshape(cache, [1, 1, 128, 32]),
        layout=ttnn.TILE_LAYOUT,
    )
    actual = ttnn.to_torch(gathered).float().reshape(-1, 32)
    torch.testing.assert_close(actual[:, 0], positions_host.flatten().float())

    update = ttnn.from_torch(
        torch.full((1, 1, 32, 32), 768.0, dtype=torch.bfloat16),
        dtype=ttnn.bfloat16,
        layout=ttnn.TILE_LAYOUT,
        device=device,
    )
    shard = ttnn.ShardSpec(
        ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(0, 0))}),
        [32, 32],
        ttnn.ShardOrientation.ROW_MAJOR,
    )
    update = ttnn.to_memory_config(
        update,
        ttnn.MemoryConfig(ttnn.TensorMemoryLayout.HEIGHT_SHARDED, ttnn.BufferType.L1, shard),
    )
    update_pos = ttnn.from_torch(
        torch.tensor([37], dtype=torch.int32),
        dtype=ttnn.int32,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        device=device,
    )
    ttnn.experimental.paged_update_cache(
        cache,
        update,
        update_idxs_tensor=update_pos,
        page_table=page_table,
    )
    actual_cache = ttnn.to_torch(cache)
    assert float(actual_cache[0, 0, 5, 0]) == 768.0


def test_sink_aware_sdpa_matches_torch_and_is_deterministic(device) -> None:
    torch.manual_seed(7)
    q_host = torch.randn(1, 64, 1, 512, dtype=torch.bfloat16)
    k_host = torch.randn(1, 1, 128, 512, dtype=torch.bfloat16)
    v_host = torch.randn(1, 1, 128, 512, dtype=torch.bfloat16)
    sink_host = torch.randn(1, 64, 1, 1, dtype=torch.bfloat16) * 0.1
    mask_host = torch.zeros((1, 1, 1, 128), dtype=torch.bfloat16)
    mask_host[..., 120:] = torch.finfo(torch.bfloat16).min

    def upload(tensor: torch.Tensor) -> ttnn.Tensor:
        return ttnn.from_torch(
            tensor,
            dtype=ttnn.bfloat16,
            layout=ttnn.TILE_LAYOUT,
            device=device,
        )

    q, k, v, sink, mask = map(upload, (q_host, k_host, v_host, sink_host, mask_host))
    kwargs = {
        "attn_mask": mask,
        "is_causal": False,
        "scale": 512**-0.5,
        "attention_sink": sink,
        "program_config": ttnn.SDPAProgramConfig(
            compute_with_storage_grid_size=device.compute_with_storage_grid_size(),
            q_chunk_size=32,
            k_chunk_size=128,
            exp_approx_mode=False,
        ),
        "compute_kernel_config": ttnn.init_device_compute_kernel_config(
            device.arch(),
            math_fidelity=ttnn.MathFidelity.HiFi4,
            math_approx_mode=False,
            fp32_dest_acc_en=True,
            packer_l1_acc=True,
        ),
    }
    first = ttnn.transformer.scaled_dot_product_attention(q, k, v, **kwargs)
    second = ttnn.transformer.scaled_dot_product_attention(q, k, v, **kwargs)
    actual = ttnn.to_torch(first).float()
    repeated = ttnn.to_torch(second).float()

    logits = torch.matmul(q_host.float(), k_host.float().transpose(-1, -2)) * (512**-0.5)
    logits = logits + mask_host.float()
    probabilities = torch.softmax(torch.cat((logits, sink_host.float()), dim=-1), dim=-1)[..., :-1]
    expected = torch.matmul(probabilities, v_host.float())
    passing, message = comp_pcc(expected, actual, pcc=0.995)
    assert passing, message
    torch.testing.assert_close(actual, repeated, rtol=0, atol=0)


def test_active_expert_sparse_moe_matches_torch_and_is_deterministic(device) -> None:
    torch.manual_seed(19)
    hidden_size = intermediate_size = 128
    num_experts, top_k = 16, 4
    expert_w1 = torch.randn(num_experts, intermediate_size, hidden_size, dtype=torch.bfloat16) * 0.03
    expert_w2 = torch.randn(num_experts, hidden_size, intermediate_size, dtype=torch.bfloat16) * 0.03
    expert_w3 = torch.randn(num_experts, intermediate_size, hidden_size, dtype=torch.bfloat16) * 0.03
    shared_w1 = torch.randn(intermediate_size, hidden_size, dtype=torch.bfloat16) * 0.03
    shared_w2 = torch.randn(hidden_size, intermediate_size, dtype=torch.bfloat16) * 0.03
    shared_w3 = torch.randn(intermediate_size, hidden_size, dtype=torch.bfloat16) * 0.03
    hidden = torch.randn(1, 1, 32, hidden_size, dtype=torch.bfloat16)
    selected = torch.stack(
        [torch.randperm(num_experts)[:top_k] for _ in range(32)],
        dim=0,
    )
    selected_scores = torch.rand(32, top_k, dtype=torch.float32)
    selected_scores = selected_scores / selected_scores.sum(-1, keepdim=True) * 1.5
    routing = torch.zeros(32, num_experts, dtype=torch.float32)
    routing.scatter_(-1, selected, selected_scores)

    moe = DeepSeekSparseMoE(
        device,
        expert_w1,
        expert_w2,
        expert_w3,
        shared_w1,
        shared_w2,
        shared_w3,
        hidden_size=hidden_size,
        intermediate_size=intermediate_size,
        num_experts=num_experts,
        top_k=top_k,
        limit=10.0,
    )
    hidden_tt = ttnn.from_torch(hidden, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device)
    selected_tt = ttnn.from_torch(
        selected.reshape(1, 1, 32, top_k).to(torch.int32),
        dtype=ttnn.uint16,
        layout=ttnn.TILE_LAYOUT,
        device=device,
    )
    weights_tt = ttnn.from_torch(
        selected_scores.reshape(1, 1, 32, top_k).to(torch.bfloat16),
        dtype=ttnn.bfloat16,
        layout=ttnn.TILE_LAYOUT,
        device=device,
    )
    first = moe.forward(hidden_tt, selected_tt, weights_tt)
    second = moe.forward(hidden_tt, selected_tt, weights_tt)
    actual = ttnn.to_torch(first).float()
    repeated = ttnn.to_torch(second).float()

    x = hidden.float().reshape(32, hidden_size)
    gate = torch.einsum("th,eih->tei", x, expert_w1.float()).clamp(max=10.0)
    up = torch.einsum("th,eih->tei", x, expert_w3.float()).clamp(-10.0, 10.0)
    routed = torch.einsum("tei,ehi->teh", torch.nn.functional.silu(gate) * up, expert_w2.float())
    routed = (routed * routing.unsqueeze(-1)).sum(1)
    shared_gate = torch.nn.functional.linear(x, shared_w1.float()).clamp(max=10.0)
    shared_up = torch.nn.functional.linear(x, shared_w3.float()).clamp(-10.0, 10.0)
    shared = torch.nn.functional.linear(torch.nn.functional.silu(shared_gate) * shared_up, shared_w2.float())
    expected = (routed + shared).reshape(1, 1, 32, hidden_size)
    passing, message = comp_pcc(expected, actual, pcc=0.995)
    assert passing, message
    torch.testing.assert_close(actual, repeated, rtol=0, atol=0)
