"""Host-only tests for model-local direct output capture helpers."""

from __future__ import annotations

from pathlib import Path

import torch

from models.autoports.deepseek_ai_deepseek_v4_flash_0731.tests.direct_output_capture import (
    DirectOutputArgs,
    DirectOutputRecorder,
    compare_capture_bundles,
    pop_direct_output_args,
)


class _FakeTensor:
    def __init__(self, value: torch.Tensor) -> None:
        self.value = value


class _FakeTrace:
    trace_id = 17

    def __init__(self) -> None:
        self._outputs = iter(
            (
                torch.tensor([10.0, 11.0]),
                torch.tensor([10.0, 11.0]),
                torch.tensor([12.0, 13.0]),
            )
        )
        self.output = _FakeTensor(torch.tensor([-1.0]))
        self.released = False

    def execute(self, _mesh_device, *, blocking: bool = False):
        if blocking:
            self.output = _FakeTensor(next(self._outputs))
        return self.output

    def release(self, _mesh_device) -> None:
        self.released = True


class _FakeDecoder:
    def __init__(self) -> None:
        self.prefill_calls = 0
        self.trace = _FakeTrace()

    def prefill_forward(self, _hidden_streams, _plan):
        self.prefill_calls += 1
        return _FakeTensor(torch.full((2,), float(self.prefill_calls)))

    def capture_decode_trace(self, _hidden_streams, _input_ids, _current_pos):
        return self.trace


def _load_capture(path: Path) -> dict:
    try:
        return torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:
        return torch.load(path, map_location="cpu")


def test_pop_direct_output_args_removes_only_adapter_flags(tmp_path: Path) -> None:
    argv = [
        "runner",
        "--checkpoint",
        "ckpt",
        "--seq-len=4",
        "--prefill-warmup-replays",
        "1",
        "--artifact-json",
        "artifact.json",
        "--direct-output-capture",
        str(tmp_path / "actual.pt"),
        "--direct-output-compare=baseline.pt",
        "--direct-output-label",
        "candidate",
        "--direct-output-minimum-pcc",
        "0.999",
    ]

    args = pop_direct_output_args(argv, default_label="default")

    assert args.capture_path == tmp_path / "actual.pt"
    assert args.compare_path == Path("baseline.pt")
    assert args.report_path == tmp_path / "actual.pt.compare.json"
    assert args.label == "candidate"
    assert args.minimum_pcc == 0.999
    assert args.seq_len == 4
    assert args.prefill_warmup_replays == 1
    assert "--checkpoint" in argv
    assert "--artifact-json" in argv
    assert all(not argument.startswith("--direct-output") for argument in argv)


def test_wrapped_decoder_captures_measured_prefill_and_blocking_decode(tmp_path: Path) -> None:
    args = DirectOutputArgs(
        capture_path=tmp_path / "candidate.pt",
        compare_path=None,
        report_path=None,
        label="candidate",
        minimum_pcc=0.99,
        seq_len=3,
        decode_position=3,
        prefill_warmup_replays=1,
    )
    recorder = DirectOutputRecorder(args, command=["python", "runner"], to_host=lambda tensor: tensor.value)
    decoder_class = recorder.wrap_decoder_class(_FakeDecoder)
    decoder = decoder_class()

    decoder.prefill_forward(None, None)
    decoder.prefill_forward(None, None)
    trace = decoder.capture_decode_trace(None, None, None)
    trace.execute(None, blocking=False)
    trace.execute(None, blocking=True)
    trace.execute(None, blocking=True)
    trace.execute(None, blocking=True)
    trace.release(None)
    recorder.write_capture(run_status="passed")

    assert decoder.trace.released is True
    bundle = _load_capture(tmp_path / "candidate.pt")
    assert [record["name"] for record in bundle["records"]] == [
        "prefill",
        "decode",
        "decode_repeat",
        "advancing_decode_1",
    ]
    assert torch.equal(bundle["tensors"]["prefill"], torch.tensor([2.0, 2.0]))
    assert bundle["records"][1]["metadata"]["position"] == 3
    assert bundle["records"][3]["metadata"]["position"] == 4


def test_compare_capture_bundles_reports_exact_pcc(tmp_path: Path) -> None:
    baseline = {
        "schema_version": 1,
        "label": "optimized",
        "records": [{"name": "prefill"}],
        "tensors": {"prefill": torch.tensor([1.0, 2.0, 3.0])},
    }
    candidate = {
        "schema_version": 1,
        "label": "multichip",
        "records": [{"name": "prefill"}],
        "tensors": {"prefill": torch.tensor([1.0, 2.0, 3.0])},
    }
    baseline_path = tmp_path / "optimized.pt"
    candidate_path = tmp_path / "multichip.pt"
    torch.save(baseline, baseline_path)
    torch.save(candidate, candidate_path)

    report = compare_capture_bundles(
        expected_path=baseline_path,
        actual_path=candidate_path,
        minimum_pcc=0.999999,
    )

    assert report["pcc_pass"] is True
    assert report["comparisons"] == [
        {
            "name": "prefill",
            "expected_shape": [3],
            "actual_shape": [3],
            "shape_match": True,
            "pcc": 1.0,
            "pcc_pass": True,
            "max_abs": 0.0,
        }
    ]
