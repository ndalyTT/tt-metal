"""Model-local direct-output capture for real decoder gate adapters.

The shared ``tools.run_real_layer_gate`` script intentionally owns input
generation, cache/page-table setup, trace replay, HF comparison, and artifacts.
This helper lets model-local adapters wrap the selected decoder class and record
the TTNN layer-boundary outputs without editing that shared gate.
"""

from __future__ import annotations

import hashlib
import io
import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import torch

from models.common.utility_functions import comp_pcc

_CAPTURE_ARG = "--direct-output-capture"
_COMPARE_ARG = "--direct-output-compare"
_REPORT_ARG = "--direct-output-report"
_LABEL_ARG = "--direct-output-label"
_MINIMUM_PCC_ARG = "--direct-output-minimum-pcc"


@dataclass(frozen=True)
class DirectOutputArgs:
    """Extra adapter-local options removed before the shared gate parses argv."""

    capture_path: Path | None
    compare_path: Path | None
    report_path: Path | None
    label: str
    minimum_pcc: float
    seq_len: int
    decode_position: int
    prefill_warmup_replays: int

    @property
    def enabled(self) -> bool:
        return self.capture_path is not None


def _pop_value(argv: list[str], name: str) -> str | None:
    for index, argument in enumerate(tuple(argv)):
        if argument.startswith(f"{name}="):
            argv.remove(argument)
            return argument.split("=", 1)[1]
        if argument == name:
            try:
                value = argv[index + 1]
            except IndexError as exc:
                raise ValueError(f"{name} requires a value") from exc
            del argv[index : index + 2]
            return value
    return None


def _argument_value(argv: list[str], name: str) -> str | None:
    for index, argument in enumerate(argv):
        if argument.startswith(f"{name}="):
            return argument.split("=", 1)[1]
        if argument == name and index + 1 < len(argv):
            return argv[index + 1]
    return None


def _argument_int(argv: list[str], name: str, default: int) -> int:
    value = _argument_value(argv, name)
    return default if value is None else int(value)


def _argument_float(argv: list[str], name: str, default: float) -> float:
    value = _argument_value(argv, name)
    return default if value is None else float(value)


def artifact_path_from_argv(argv: list[str]) -> Path | None:
    value = _argument_value(argv, "--artifact-json")
    return None if value is None else Path(value)


def pop_direct_output_args(argv: list[str], *, default_label: str) -> DirectOutputArgs:
    """Remove capture/compare options from ``argv`` and return their settings.

    The remaining arguments are still accepted by ``run_real_layer_gate``.
    ``--direct-output-compare`` compares the current run's capture against an
    existing baseline bundle, so it requires ``--direct-output-capture`` too.
    """

    capture_value = _pop_value(argv, _CAPTURE_ARG)
    compare_value = _pop_value(argv, _COMPARE_ARG)
    report_value = _pop_value(argv, _REPORT_ARG)
    label = _pop_value(argv, _LABEL_ARG) or default_label
    shared_minimum = _argument_float(argv, "--minimum-pcc", 0.995)
    minimum_pcc_value = _pop_value(argv, _MINIMUM_PCC_ARG)
    minimum_pcc = shared_minimum if minimum_pcc_value is None else float(minimum_pcc_value)
    seq_len = _argument_int(argv, "--seq-len", 1)
    decode_position = _argument_int(argv, "--decode-position", seq_len)
    prefill_warmup_replays = _argument_int(argv, "--prefill-warmup-replays", 0)

    if compare_value is not None and capture_value is None:
        raise ValueError(f"{_COMPARE_ARG} requires {_CAPTURE_ARG}")
    capture_path = None if capture_value is None else Path(capture_value)
    compare_path = None if compare_value is None else Path(compare_value)
    report_path = None if report_value is None else Path(report_value)
    if compare_path is not None and report_path is None and capture_path is not None:
        report_path = capture_path.with_suffix(capture_path.suffix + ".compare.json")

    return DirectOutputArgs(
        capture_path=capture_path,
        compare_path=compare_path,
        report_path=report_path,
        label=label,
        minimum_pcc=minimum_pcc,
        seq_len=seq_len,
        decode_position=decode_position,
        prefill_warmup_replays=prefill_warmup_replays,
    )


def _tensor_sha256(tensor: torch.Tensor) -> str:
    buffer = io.BytesIO()
    torch.save(tensor.detach().cpu().contiguous(), buffer)
    return hashlib.sha256(buffer.getvalue()).hexdigest()


def _tensor_summary(tensor: torch.Tensor) -> dict[str, object]:
    return {
        "shape": list(tensor.shape),
        "dtype": str(tensor.dtype),
        "sha256": _tensor_sha256(tensor),
    }


def _torch_load(path: Path) -> dict[str, Any]:
    try:
        return torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:
        return torch.load(path, map_location="cpu")


class DirectOutputRecorder:
    """Capture prefill/decode boundary tensors from a wrapped decoder class."""

    def __init__(
        self,
        options: DirectOutputArgs,
        *,
        command: list[str],
        to_host: Callable[[Any], torch.Tensor],
    ) -> None:
        if options.capture_path is None:
            raise ValueError("direct output recorder requires a capture path")
        self.options = options
        self.command = list(command)
        self._to_host = to_host
        self._prefill_calls = 0
        self._blocking_decode_executions = 0
        self._records: list[dict[str, object]] = []
        self._tensors: dict[str, torch.Tensor] = {}

    @property
    def summary(self) -> dict[str, object]:
        return {
            "schema_version": 1,
            "label": self.options.label,
            "capture_path": str(self.options.capture_path),
            "record_count": len(self._records),
            "records": self._records,
        }

    def _capture(self, name: str, tensor: Any, *, metadata: dict[str, object] | None = None) -> None:
        host = self._to_host(tensor)
        if not isinstance(host, torch.Tensor):
            host = torch.as_tensor(host)
        host = host.detach().cpu().clone()
        self._tensors[name] = host
        record = {"name": name, **_tensor_summary(host)}
        if metadata:
            record["metadata"] = metadata
        self._records.append(record)

    def capture_prefill(self, tensor: Any) -> None:
        self._prefill_calls += 1
        if self._prefill_calls <= self.options.prefill_warmup_replays:
            return
        name = "prefill" if "prefill" not in self._tensors else f"prefill_extra_{self._prefill_calls}"
        self._capture(
            name,
            tensor,
            metadata={
                "phase": "prefill",
                "prefill_call": self._prefill_calls,
                "position_range": [0, self.options.seq_len - 1],
            },
        )

    def capture_blocking_decode(self, tensor: Any) -> None:
        self._blocking_decode_executions += 1
        execution = self._blocking_decode_executions
        if execution == 1:
            name = "decode"
            position = self.options.decode_position
        elif execution == 2:
            name = "decode_repeat"
            position = self.options.decode_position
        else:
            step = execution - 2
            name = f"advancing_decode_{step}"
            position = self.options.seq_len + step
        self._capture(
            name,
            tensor,
            metadata={
                "phase": "decode",
                "blocking_execute_index": execution,
                "position": position,
            },
        )

    def wrap_trace(self, trace: Any) -> Any:
        recorder = self

        class CapturedDecodeTrace:
            def __init__(self, wrapped: Any) -> None:
                self._wrapped = wrapped

            @property
            def trace_id(self) -> int:
                return self._wrapped.trace_id

            @property
            def output(self) -> Any:
                return self._wrapped.output

            def execute(self, mesh_device: Any, *, blocking: bool = False) -> Any:
                output = self._wrapped.execute(mesh_device, blocking=blocking)
                if blocking:
                    recorder.capture_blocking_decode(self._wrapped.output)
                return output

            def release(self, mesh_device: Any) -> None:
                self._wrapped.release(mesh_device)

        return CapturedDecodeTrace(trace)

    def wrap_decoder_class(self, decoder_class: type) -> type:
        recorder = self

        class CapturingDecoder(decoder_class):  # type: ignore[misc, valid-type]
            def prefill_forward(self, hidden_streams: Any, plan: Any) -> Any:
                output = super().prefill_forward(hidden_streams, plan)
                recorder.capture_prefill(output)
                return output

            def capture_decode_trace(self, hidden_streams: Any, input_ids: Any, current_pos: Any) -> Any:
                return recorder.wrap_trace(super().capture_decode_trace(hidden_streams, input_ids, current_pos))

        CapturingDecoder.__name__ = f"Capturing{decoder_class.__name__}"
        CapturingDecoder.__qualname__ = CapturingDecoder.__name__
        CapturingDecoder.__module__ = decoder_class.__module__
        return CapturingDecoder

    def write_capture(self, *, run_status: str, error: BaseException | None = None) -> dict[str, object]:
        path = self.options.capture_path
        assert path is not None
        path.parent.mkdir(parents=True, exist_ok=True)
        bundle = {
            "schema_version": 1,
            "label": self.options.label,
            "command": self.command,
            "run_status": run_status,
            "error_type": None if error is None else type(error).__name__,
            "error": None if error is None else str(error),
            "records": self._records,
            "tensors": self._tensors,
        }
        torch.save(bundle, path)
        sidecar = {key: value for key, value in bundle.items() if key != "tensors"}
        path.with_suffix(path.suffix + ".json").write_text(json.dumps(sidecar, indent=2, sort_keys=True) + "\n")
        return self.summary

    def compare_and_report(self) -> dict[str, object] | None:
        if self.options.compare_path is None:
            return None
        report = compare_capture_bundles(
            expected_path=self.options.compare_path,
            actual_path=self.options.capture_path,
            minimum_pcc=self.options.minimum_pcc,
        )
        if self.options.report_path is not None:
            self.options.report_path.parent.mkdir(parents=True, exist_ok=True)
            self.options.report_path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
        return report


def compare_capture_bundles(
    *,
    expected_path: Path,
    actual_path: Path | None,
    minimum_pcc: float,
) -> dict[str, object]:
    if actual_path is None:
        raise ValueError("actual capture path is required")
    expected_bundle = _torch_load(expected_path)
    actual_bundle = _torch_load(actual_path)
    expected_tensors: dict[str, torch.Tensor] = expected_bundle.get("tensors", {})
    actual_tensors: dict[str, torch.Tensor] = actual_bundle.get("tensors", {})
    expected_names = set(expected_tensors)
    actual_names = set(actual_tensors)
    common_names = [record["name"] for record in expected_bundle.get("records", []) if record["name"] in actual_names]
    missing_from_actual = sorted(expected_names - actual_names)
    extra_actual = sorted(actual_names - expected_names)
    comparisons = []
    all_pass = bool(common_names) and not missing_from_actual and not extra_actual
    for name in common_names:
        expected = expected_tensors[name].float()
        actual = actual_tensors[name].float()
        shapes_match = tuple(expected.shape) == tuple(actual.shape)
        if shapes_match:
            pcc_pass, pcc_value = comp_pcc(expected, actual, pcc=minimum_pcc)
            max_abs = (expected - actual).abs().max().item()
        else:
            pcc_pass = False
            pcc_value = 0.0
            max_abs = None
        comparisons.append(
            {
                "name": name,
                "expected_shape": list(expected.shape),
                "actual_shape": list(actual.shape),
                "shape_match": shapes_match,
                "pcc": float(pcc_value),
                "pcc_pass": bool(pcc_pass),
                "max_abs": max_abs,
            }
        )
        all_pass = all_pass and shapes_match and bool(pcc_pass)

    return {
        "schema_version": 1,
        "expected_path": str(expected_path),
        "actual_path": str(actual_path),
        "expected_label": expected_bundle.get("label"),
        "actual_label": actual_bundle.get("label"),
        "minimum_pcc": minimum_pcc,
        "pcc_pass": bool(all_pass),
        "missing_from_actual": missing_from_actual,
        "extra_actual": extra_actual,
        "comparisons": comparisons,
    }


def merge_artifact(artifact_path: Path | None, direct_output: dict[str, object]) -> None:
    if artifact_path is None or not artifact_path.exists():
        return
    metrics = json.loads(artifact_path.read_text())
    metrics["direct_output"] = direct_output
    artifact_path.write_text(json.dumps(metrics, indent=2, sort_keys=True) + "\n")


def finish_successful_capture(
    recorder: DirectOutputRecorder | None,
    *,
    artifact_path: Path | None,
) -> None:
    if recorder is None:
        return
    report = recorder.compare_and_report()
    direct_output: dict[str, object] = {"capture": recorder.summary}
    if report is not None:
        direct_output["comparison"] = report
    merge_artifact(artifact_path, direct_output)
    if report is not None and not report["pcc_pass"]:
        raise SystemExit(2)


def command_from_original_argv(original_argv: list[str]) -> list[str]:
    return [sys.executable, *original_argv]
