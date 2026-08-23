#!/usr/bin/env python3
"""Validate four-rank tensor placement/local math without fabric CCL.

This is a diagnostic only.  Its host-composed reduction is deliberately
monkey-patched into the two synthetic probes and is never reachable from the
delivered decoder.  It separates tensor-placement/kernel bugs from the fabric
initialization blocker.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

import ttnn
from models.autoports.deepseek_ai_deepseek_v4_flash_0731.tt import multichip_decoder as multichip
from models.common.utility_functions import comp_pcc


def _first_rank(tensor: ttnn.Tensor) -> torch.Tensor:
    return ttnn.to_torch(ttnn.get_device_tensors(tensor)[0]).float()


def _host_composed_reduce(mesh: ttnn.MeshDevice, tensor: ttnn.Tensor) -> ttnn.Tensor:
    local = [ttnn.to_torch(item).float() for item in ttnn.get_device_tensors(tensor)]
    reduced = torch.stack(local).sum(0).to(torch.bfloat16)
    return ttnn.from_torch(
        reduced,
        device=mesh,
        mesh_mapper=ttnn.ReplicateTensorToMesh(mesh),
        dtype=ttnn.bfloat16,
        layout=ttnn.TILE_LAYOUT,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--artifact-json", type=Path, required=True)
    args = parser.parse_args()
    torch.manual_seed(20260822)
    metrics: dict[str, object] = {"status": "failed", "fabric": "disabled", "diagnostic_only": True}
    mesh = None
    original_reduce = multichip._all_reduce_partial
    try:
        ttnn.set_fabric_config(ttnn.FabricConfig.DISABLED)
        mesh = ttnn.open_mesh_device(ttnn.MeshShape(4, 1), l1_small_size=2048)
        metrics["mesh_shape"] = list(mesh.shape)
        metrics["device_count"] = mesh.get_num_devices()

        # The material Q-B reshape is the ambiguous placement transition:
        # flat width 32768 -> 64 heads x 512.  Validate that the local tensor is
        # 16 complete heads, then validate its row-parallel consumer.
        x = torch.randn(1, 1, 1, 1024, dtype=torch.bfloat16)
        q_weight = torch.randn(1024, 32768, dtype=torch.bfloat16)
        out_weight = torch.randn(32768, 128, dtype=torch.bfloat16)
        x_tt = ttnn.from_torch(
            x,
            device=mesh,
            mesh_mapper=ttnn.ReplicateTensorToMesh(mesh),
            dtype=ttnn.bfloat16,
            layout=ttnn.TILE_LAYOUT,
        )
        q_weight_tt = ttnn.from_torch(
            q_weight,
            device=mesh,
            mesh_mapper=multichip._flat_shard_mapper(mesh, -1),
            dtype=ttnn.bfloat4_b,
            layout=ttnn.TILE_LAYOUT,
        )
        out_weight_tt = ttnn.from_torch(
            out_weight,
            device=mesh,
            mesh_mapper=multichip._flat_shard_mapper(mesh, -2),
            dtype=ttnn.bfloat4_b,
            layout=ttnn.TILE_LAYOUT,
        )
        q_flat = ttnn.linear(x_tt, q_weight_tt, dtype=ttnn.bfloat16)
        q_heads = ttnn.permute(ttnn.reshape(q_flat, [1, 1, 16, 512]), (0, 2, 1, 3))
        local_q_shapes = [list(item.shape) for item in ttnn.get_device_tensors(q_heads)]
        metrics["local_q_shapes"] = local_q_shapes
        if local_q_shapes != [[1, 16, 1, 512]] * 4:
            raise AssertionError(f"Q reshape did not preserve complete-head shards: {local_q_shapes}")
        q_flat_again = ttnn.reshape(ttnn.permute(q_heads, (0, 2, 1, 3)), [1, 1, 1, 8192])
        partial = ttnn.linear(q_flat_again, out_weight_tt, dtype=ttnn.bfloat16)
        reduced = _host_composed_reduce(mesh, partial)
        expected = (x.float() @ q_weight.float()) @ out_weight.float()
        passed, pcc = comp_pcc(expected, _first_rank(reduced), pcc=0.98)
        metrics["attention_tp_pcc"] = float(pcc)
        metrics["attention_tp_pass"] = passed
        if not passed:
            raise AssertionError(f"attention TP algebra failed: PCC={pcc}")

        # Exercise the delivered indexed sparse-matmul topology with fewer
        # experts but the exact official hidden/intermediate dimensions.
        experts, top_k, hidden, intermediate = 8, 3, 4096, 2048
        w1 = torch.randn(experts, intermediate, hidden, dtype=torch.bfloat16) * 0.02
        w2 = torch.randn(experts, hidden, intermediate, dtype=torch.bfloat16) * 0.02
        w3 = torch.randn(experts, intermediate, hidden, dtype=torch.bfloat16) * 0.02
        shared_w1 = torch.randn(intermediate, hidden, dtype=torch.bfloat16) * 0.02
        shared_w2 = torch.randn(hidden, intermediate, dtype=torch.bfloat16) * 0.02
        shared_w3 = torch.randn(intermediate, hidden, dtype=torch.bfloat16) * 0.02
        moe = multichip.MultichipDeepSeekSparseMoE(
            mesh,
            w1,
            w2,
            w3,
            shared_w1,
            shared_w2,
            shared_w3,
            hidden_size=hidden,
            intermediate_size=intermediate,
            num_experts=experts,
            top_k=top_k,
            limit=7.0,
        )
        hidden_host = torch.randn(1, 1, 1, hidden, dtype=torch.bfloat16) * 0.05
        selected_host = torch.tensor([[[[1, 5, 7]]]], dtype=torch.uint16)
        routing_host = torch.softmax(torch.randn(1, 1, 1, top_k), dim=-1).to(torch.bfloat16)
        hidden_tt = ttnn.from_torch(
            hidden_host,
            device=mesh,
            mesh_mapper=ttnn.ReplicateTensorToMesh(mesh),
            dtype=ttnn.bfloat16,
            layout=ttnn.TILE_LAYOUT,
        )
        selected_tt = ttnn.from_torch(
            selected_host,
            device=mesh,
            mesh_mapper=ttnn.ReplicateTensorToMesh(mesh),
            dtype=ttnn.uint16,
            layout=ttnn.ROW_MAJOR_LAYOUT,
        )
        routing_tt = ttnn.from_torch(
            routing_host,
            device=mesh,
            mesh_mapper=ttnn.ReplicateTensorToMesh(mesh),
            dtype=ttnn.bfloat16,
            layout=ttnn.TILE_LAYOUT,
        )
        multichip._all_reduce_partial = lambda tensor: _host_composed_reduce(mesh, tensor)
        actual_moe = _first_rank(moe.forward(hidden_tt, selected_tt, routing_tt))
        x0 = hidden_host.float().reshape(hidden)
        expected_moe = torch.zeros(hidden)
        for slot, expert in enumerate((1, 5, 7)):
            gate = torch.nn.functional.silu((x0 @ w1[expert].float().T).clamp(max=7.0))
            up = (x0 @ w3[expert].float().T).clamp(min=-7.0, max=7.0)
            expected_moe += routing_host.float().reshape(-1)[slot] * ((gate * up) @ w2[expert].float().T)
        shared_gate = torch.nn.functional.silu((x0 @ shared_w1.float().T).clamp(max=7.0))
        shared_up = (x0 @ shared_w3.float().T).clamp(min=-7.0, max=7.0)
        expected_moe += (shared_gate * shared_up) @ shared_w2.float().T
        passed, pcc = comp_pcc(expected_moe.reshape(1, 1, 1, hidden), actual_moe, pcc=0.98)
        metrics["active_moe_tp_pcc"] = float(pcc)
        metrics["active_moe_tp_pass"] = passed
        if not passed:
            raise AssertionError(f"active MoE TP algebra failed: PCC={pcc}")

        metrics["status"] = "passed"
    except Exception as exc:
        metrics["error"] = f"{type(exc).__name__}: {exc}"
        raise
    finally:
        multichip._all_reduce_partial = original_reduce
        args.artifact_json.parent.mkdir(parents=True, exist_ok=True)
        args.artifact_json.write_text(json.dumps(metrics, indent=2) + "\n")
        if mesh is not None:
            ttnn.close_mesh_device(mesh)
        ttnn.set_fabric_config(ttnn.FabricConfig.DISABLED)


if __name__ == "__main__":
    main()
