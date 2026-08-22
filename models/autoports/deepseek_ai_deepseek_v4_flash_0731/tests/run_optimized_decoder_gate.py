"""Run the real-layer gate against ``OptimizedDecoder`` without an alias fallback."""

from __future__ import annotations

import json
import sys
from pathlib import Path

from models.autoports.deepseek_ai_deepseek_v4_flash_0731.tools import run_real_layer_gate
from models.autoports.deepseek_ai_deepseek_v4_flash_0731.tt.optimized_decoder import OptimizedDecoder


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
    run_real_layer_gate.FunctionalDecoder = decoder_class
    assert issubclass(run_real_layer_gate.FunctionalDecoder, OptimizedDecoder)
    run_real_layer_gate.main()
    if capacity is not None:
        artifact = _argument_value(original_argv, "--artifact-json")
        if artifact is not None:
            artifact_path = Path(artifact)
            metrics = json.loads(artifact_path.read_text())
            metrics["max_batch_size"] = capacity
            metrics["command"] = [sys.executable, *original_argv]
            artifact_path.write_text(json.dumps(metrics, indent=2) + "\n")


if __name__ == "__main__":
    main()
