# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""Shared helpers for the multichip-decoder tests (1x4 QuietBox2 ring)."""

import torch

import ttnn

TP = 4


def to_mesh(mesh, x, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT):
    """Replicate a host tensor onto every device of the mesh."""
    return ttnn.from_torch(x, dtype=dtype, layout=layout, device=mesh, mesh_mapper=ttnn.ReplicateTensorToMesh(mesh))


def host_replicated(mesh, x, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT):
    """Host-side replicated tensor (for copy_host_to_device_tensor into traces)."""
    return ttnn.from_torch(x, dtype=dtype, layout=layout, mesh_mapper=ttnn.ReplicateTensorToMesh(mesh))


def per_device(x, mesh):
    """Per-device torch views of a mesh tensor, stacked on dim 0."""
    parts = [ttnn.to_torch(t).float() for t in ttnn.get_device_tensors(x)]
    return torch.stack(parts, dim=0)


def from_mesh(x, mesh, check_replicated=True, atol=0.0):
    """Torch view of a replicated mesh tensor (device 0), optionally asserting
    all devices hold identical data (the stacked-layer output contract)."""
    parts = per_device(x, mesh)
    if check_replicated:
        for d in range(1, parts.shape[0]):
            diff = (parts[d] - parts[0]).abs().max().item()
            assert diff <= atol, f"device {d} output differs from device 0 by {diff} (contract: replicated)"
    return parts[0]
