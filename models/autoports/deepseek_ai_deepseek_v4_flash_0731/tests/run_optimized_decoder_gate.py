"""Run the real-layer gate against ``OptimizedDecoder`` without an alias fallback."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import ttnn
from models.autoports.deepseek_ai_deepseek_v4_flash_0731.tests.direct_output_capture import (
    DirectOutputRecorder,
    artifact_path_from_argv,
    command_from_original_argv,
    finish_successful_capture,
    pop_direct_output_args,
)
from models.autoports.deepseek_ai_deepseek_v4_flash_0731.tools import run_real_layer_gate
from models.autoports.deepseek_ai_deepseek_v4_flash_0731.tt.optimized_decoder import OptimizedDecoder


class _SingleChipMeshProxy:
    """Satisfy the shared gate's parent/submesh API with one physical chip."""

    def __init__(self, mesh: ttnn.MeshDevice) -> None:
        self.mesh = mesh

    def create_submesh(self, requested_shape: ttnn.MeshShape) -> ttnn.MeshDevice:
        if tuple(requested_shape) != (1, 1):
            raise ValueError(f"shared gate unexpectedly requested submesh {tuple(requested_shape)}")
        return self.mesh

    def __getattr__(self, name):
        return getattr(self.mesh, name)


def _pop_capacity_argument(argv: list[str]) -> int | None:
    for index, argument in enumerate(tuple(argv)):
        if argument.startswith("--max-batch-capacity="):
            argv.remove(argument)
            return int(argument.split("=", 1)[1])
        if argument == "--max-batch-capacity":
            try:
                value = argv[index + 1]
            except IndexError as exc:
                raise ValueError("--max-batch-capacity requires an integer") from exc
            del argv[index : index + 2]
            return int(value)
    return None


def _argument_value(argv: list[str], name: str) -> str | None:
    for index, argument in enumerate(argv):
        if argument.startswith(f"{name}="):
            return argument.split("=", 1)[1]
        if argument == name and index + 1 < len(argv):
            return argv[index + 1]
    return None


def main() -> None:
    original_argv = list(sys.argv)
    direct_output = pop_direct_output_args(sys.argv, default_label="optimized")
    original_open = ttnn.open_mesh_device
    original_close = ttnn.close_mesh_device
    single_mesh: ttnn.MeshDevice | None = None

    def open_single_mesh(*, mesh_shape, **kwargs):
        nonlocal single_mesh
        if tuple(mesh_shape) != (2, 2):
            raise ValueError(f"shared gate unexpectedly requested parent mesh {tuple(mesh_shape)}")
        single_mesh = original_open(mesh_shape=ttnn.MeshShape(1, 1), **kwargs)
        return _SingleChipMeshProxy(single_mesh)

    def close_single_mesh(device) -> None:
        nonlocal single_mesh
        mesh = device.mesh if isinstance(device, _SingleChipMeshProxy) else device
        original_close(mesh)
        single_mesh = None

    capacity = _pop_capacity_argument(sys.argv)
    decoder_class = OptimizedDecoder
    if capacity is not None:
        if capacity <= 0:
            raise ValueError(f"max batch capacity must be positive, got {capacity}")

        class CapacityOptimizedDecoder(OptimizedDecoder):
            def __init__(self, *args, **kwargs) -> None:
                active_batch = kwargs.get("max_batch_size", 1)
                if active_batch > capacity:
                    raise ValueError(f"active batch {active_batch} exceeds requested capacity {capacity}")
                kwargs["max_batch_size"] = capacity
                super().__init__(*args, **kwargs)

        decoder_class = CapacityOptimizedDecoder
    recorder = None
    if direct_output.enabled:
        recorder = DirectOutputRecorder(
            direct_output,
            command=command_from_original_argv(original_argv),
            to_host=lambda tensor: ttnn.to_torch(tensor),
        )
        decoder_class = recorder.wrap_decoder_class(decoder_class)
    run_real_layer_gate.FunctionalDecoder = decoder_class
    assert issubclass(run_real_layer_gate.FunctionalDecoder, OptimizedDecoder)
    run_error = None
    ttnn.open_mesh_device = open_single_mesh
    ttnn.close_mesh_device = close_single_mesh
    try:
        run_real_layer_gate.main()
    except BaseException as exc:
        run_error = exc
        raise
    finally:
        ttnn.open_mesh_device = original_open
        ttnn.close_mesh_device = original_close
        if single_mesh is not None:
            original_close(single_mesh)
        if recorder is not None:
            recorder.write_capture(run_status="failed" if run_error is not None else "passed", error=run_error)
    if capacity is not None:
        artifact = _argument_value(original_argv, "--artifact-json")
        if artifact is not None:
            artifact_path = Path(artifact)
            metrics = json.loads(artifact_path.read_text())
            metrics["max_batch_size"] = capacity
            metrics["command"] = [sys.executable, *original_argv]
            artifact_path.write_text(json.dumps(metrics, indent=2) + "\n")
    finish_successful_capture(recorder, artifact_path=artifact_path_from_argv(original_argv))


if __name__ == "__main__":
    main()
