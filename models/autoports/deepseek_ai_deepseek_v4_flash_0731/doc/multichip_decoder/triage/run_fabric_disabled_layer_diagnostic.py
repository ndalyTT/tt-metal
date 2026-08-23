#!/usr/bin/env python3
"""Run real-weight TP layer PCC with a diagnostic host-composed reduction.

This file is evidence tooling, not a model entrypoint.  It deliberately keeps
fabric disabled and replaces only ``_all_reduce_partial`` so rank-local weight
placement and kernels can be validated while the QuietBox fabric-open failure
is unresolved.  Trace, profiler, latency, and CCL results from this diagnostic
are invalid by construction and are rejected below.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import torch

import ttnn
from models.autoports.deepseek_ai_deepseek_v4_flash_0731.tools import run_real_layer_gate
from models.autoports.deepseek_ai_deepseek_v4_flash_0731.tt import multichip_decoder as multichip


class _FullMeshProxy:
    def __init__(self, mesh: ttnn.MeshDevice) -> None:
        self.mesh = mesh

    def create_submesh(self, requested_shape: ttnn.MeshShape) -> ttnn.MeshDevice:
        if tuple(requested_shape) != (1, 1):
            raise ValueError(f"shared gate unexpectedly requested submesh {tuple(requested_shape)}")
        return self.mesh

    def __getattr__(self, name):
        return getattr(self.mesh, name)


def main() -> None:
    diagnostic_decode = "--diagnostic-untraced-decode" in sys.argv
    if diagnostic_decode:
        sys.argv.remove("--diagnostic-untraced-decode")
        sys.argv.extend(["--decode-trace-replays", "1"])
    if "--flush-device-profiler" in sys.argv:
        raise ValueError("host-reduced diagnostic cannot produce profiler evidence")
    for name in ("--decode-trace-replays", "--advancing-decode-steps"):
        for index, argument in enumerate(sys.argv):
            if argument == name and int(sys.argv[index + 1]) != 0 and not diagnostic_decode:
                raise ValueError("host-reduced diagnostic cannot validate trace replay")
            if argument.startswith(f"{name}=") and int(argument.split("=", 1)[1]) != 0 and not diagnostic_decode:
                raise ValueError("host-reduced diagnostic cannot validate trace replay")

    original_open = ttnn.open_mesh_device
    original_close = ttnn.close_mesh_device
    original_from_torch = ttnn.from_torch
    original_to_torch = ttnn.to_torch
    original_reduce = multichip._all_reduce_partial
    original_capture = multichip.MultichipDecoder.capture_decode_trace
    full_mesh: ttnn.MeshDevice | None = None

    def open_full_mesh(*, mesh_shape, trace_region_size=0, **kwargs):
        nonlocal full_mesh
        if tuple(mesh_shape) != (2, 2):
            raise ValueError(f"shared gate unexpectedly requested parent mesh {tuple(mesh_shape)}")
        full_mesh = original_open(
            mesh_shape=ttnn.MeshShape(*multichip.TARGET_MESH_SHAPE),
            trace_region_size=trace_region_size,
            l1_small_size=2048,
            **kwargs,
        )
        return _FullMeshProxy(full_mesh)

    def close_full_mesh(device) -> None:
        nonlocal full_mesh
        mesh = device.mesh if isinstance(device, _FullMeshProxy) else device
        original_close(mesh)
        full_mesh = None

    def from_torch_replicated(*args, **kwargs):
        if kwargs.get("device") is full_mesh and "mesh_mapper" not in kwargs:
            kwargs["mesh_mapper"] = ttnn.ReplicateTensorToMesh(full_mesh)
        return original_from_torch(*args, **kwargs)

    def to_torch_first_rank(tensor, *args, **kwargs):
        try:
            local_tensors = ttnn.get_device_tensors(tensor)
        except Exception:
            local_tensors = ()
        if len(local_tensors) == multichip.TP_DEGREE:
            tensor = local_tensors[0]
        return original_to_torch(tensor, *args, **kwargs)

    def host_composed_reduce(tensor: ttnn.Tensor) -> ttnn.Tensor:
        if full_mesh is None:
            raise RuntimeError("diagnostic reduction escaped the open mesh")
        local = [original_to_torch(item).float() for item in ttnn.get_device_tensors(tensor)]
        reduced = torch.stack(local).sum(0).to(torch.bfloat16)
        return original_from_torch(
            reduced,
            device=full_mesh,
            mesh_mapper=ttnn.ReplicateTensorToMesh(full_mesh),
            dtype=ttnn.bfloat16,
            layout=ttnn.TILE_LAYOUT,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )

    class _UntracedDecodeReplay:
        def __init__(self, decoder, hidden, input_ids, current_pos) -> None:
            self.decoder = decoder
            self.hidden = hidden
            self.input_ids = input_ids
            self.current_pos = current_pos
            self.output = decoder.decode_forward(hidden, input_ids, current_pos)

        def execute(self, _mesh, *, blocking: bool = True) -> None:
            del blocking
            self.output = self.decoder.decode_forward(self.hidden, self.input_ids, self.current_pos)

        def release(self, _mesh) -> None:
            return None

    def capture_untraced_decode(decoder, hidden, input_ids, current_pos):
        return _UntracedDecodeReplay(decoder, hidden, input_ids, current_pos)

    run_real_layer_gate.FunctionalDecoder = multichip.MultichipDecoder
    ttnn.set_fabric_config(ttnn.FabricConfig.DISABLED)
    ttnn.open_mesh_device = open_full_mesh
    ttnn.close_mesh_device = close_full_mesh
    ttnn.from_torch = from_torch_replicated
    ttnn.to_torch = to_torch_first_rank
    multichip._all_reduce_partial = host_composed_reduce
    if diagnostic_decode:
        multichip.MultichipDecoder.capture_decode_trace = capture_untraced_decode
    try:
        run_real_layer_gate.main()
    finally:
        multichip.MultichipDecoder.capture_decode_trace = original_capture
        multichip._all_reduce_partial = original_reduce
        ttnn.open_mesh_device = original_open
        ttnn.close_mesh_device = original_close
        ttnn.from_torch = original_from_torch
        ttnn.to_torch = original_to_torch
        if full_mesh is not None:
            original_close(full_mesh)
        ttnn.set_fabric_config(ttnn.FabricConfig.DISABLED)

    artifact = None
    for index, argument in enumerate(sys.argv):
        if argument == "--artifact-json":
            artifact = Path(sys.argv[index + 1])
        elif argument.startswith("--artifact-json="):
            artifact = Path(argument.split("=", 1)[1])
    if artifact is not None and artifact.exists():
        metrics = json.loads(artifact.read_text())
        metrics["diagnostic_host_composed_reductions"] = True
        metrics["fabric"] = "disabled"
        metrics["ccl_validated"] = False
        metrics["latency_valid"] = False
        if diagnostic_decode:
            metrics["diagnostic_untraced_decode"] = True
            metrics["diagnostic_untraced_decode_requested_replays"] = metrics.pop("decode_trace_replays", 0)
            if metrics.get("command", [])[-2:] == ["--decode-trace-replays", "1"]:
                metrics["command"] = [*metrics["command"][:-2], "--diagnostic-untraced-decode"]
            for old, new in (
                ("decode_trace_capture_seconds", "diagnostic_decode_setup_seconds"),
                ("traced_decode_total_seconds", "diagnostic_untraced_decode_total_seconds"),
                ("traced_decode_average_seconds", "diagnostic_untraced_decode_average_seconds"),
                ("traced_decode_deterministic", "diagnostic_untraced_decode_deterministic"),
                ("traced_decode_validation_replays", "diagnostic_untraced_decode_validation_replays"),
            ):
                if old in metrics:
                    metrics[new] = metrics.pop(old)
        artifact.write_text(json.dumps(metrics, indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
