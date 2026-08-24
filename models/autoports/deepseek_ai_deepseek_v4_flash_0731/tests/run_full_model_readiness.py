"""Full-model readiness surfaces for DeepSeek-V4-Flash-0731.

These functions deliberately separate the prefill token from teacher-forced
decode and report membership against an HF top-100 reference.  Accuracy mode
may cross the explicit host-logit compatibility boundary for the prefill
diagnostic; teacher-forced decode still uses the canonical device token-out
sampler and traced generator path.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Sequence

import torch

from models.autoports.deepseek_ai_deepseek_v4_flash_0731.tt.generator import Generator


@dataclass(frozen=True)
class TopKReport:
    samples: int
    top1: float
    top5: float
    top100: float


@dataclass(frozen=True)
class TeacherForcingReport:
    prefill: TopKReport
    decode: TopKReport
    predicted_tokens: tuple[int, ...]


@dataclass(frozen=True)
class AutoregressiveReport:
    prompt_token_count: int
    hf_token_ids: tuple[int, ...]
    tt_token_ids: tuple[int, ...]
    hf_completion: str
    tt_completion: str
    first_divergence: int | None


def require_readiness_bar(report: TopKReport, *, label: str) -> None:
    """Enforce the full-model acceptance floor at one reported boundary."""

    if report.top5 < 98.0 or report.top100 != 100.0:
        raise AssertionError(
            f"{label} accuracy below full-model bar: top5={report.top5:.3f}% "
            f"(required >=98%), top100={report.top100:.3f}% (required 100%)"
        )


def score_top_k(predicted_tokens: Sequence[int], hf_top100: torch.Tensor) -> TopKReport:
    """Score TT token predictions against aligned HF top-100 token rows."""

    predicted = torch.tensor(tuple(int(token) for token in predicted_tokens), dtype=torch.int64)
    reference = hf_top100.to(torch.int64)
    if reference.ndim != 2 or reference.shape[1] < 100:
        raise ValueError(f"HF reference must be [tokens, >=100], got {tuple(reference.shape)}")
    if predicted.numel() != reference.shape[0]:
        raise ValueError(f"prediction/reference length mismatch: {predicted.numel()} != {reference.shape[0]}")
    if not predicted.numel():
        return TopKReport(samples=0, top1=0.0, top5=0.0, top100=0.0)
    matches = predicted.reshape(-1, 1) == reference
    return TopKReport(
        samples=predicted.numel(),
        top1=float(matches[:, :1].any(dim=1).float().mean().item() * 100.0),
        top5=float(matches[:, :5].any(dim=1).float().mean().item() * 100.0),
        top100=float(matches[:, :100].any(dim=1).float().mean().item() * 100.0),
    )


def run_prefill_check(
    generator: Generator,
    prompt_token_ids: torch.Tensor,
    hf_top100: torch.Tensor,
    *,
    slot: int = 0,
) -> TopKReport:
    """Run the public exact-length prefill and report top-1/top-5/top-100."""

    if prompt_token_ids.ndim != 1:
        raise ValueError("run_prefill_check requires one exact unpadded prompt")
    state = generator.prepare_prefill(
        prompt_token_ids,
        prompt_lengths=[prompt_token_ids.numel()],
        slot_ids=[slot],
    )
    logits = generator.prefill_forward(state)
    host_logits = generator.model.gather_logits_for_host(logits)
    generator.audit.host_logit_reads += 1
    predicted = int(torch.argmax(host_logits[0]).item())
    report = score_top_k([predicted], hf_top100[:1])
    print("prefill top-k:", asdict(report))
    require_readiness_bar(report, label="prefill")
    return report


def run_teacher_forcing(
    generator: Generator,
    prompt_token_ids: torch.Tensor,
    reference_token_ids: torch.Tensor,
    hf_top100: torch.Tensor,
    *,
    slot: int = 0,
) -> TeacherForcingReport:
    """Run traced device token-out with reference tokens fed between steps."""

    reference = reference_token_ids.reshape(-1).to(torch.int64)
    if reference.numel() != hf_top100.shape[0]:
        raise ValueError("reference tokens and HF top-100 rows must be aligned")
    predicted = generator.generate_token_ids(
        prompt_token_ids.reshape(-1),
        max_new_tokens=reference.numel(),
        sampling_mode="device",
        slot=slot,
        next_input=reference,
        enable_trace=True,
    )
    prefill = score_top_k(predicted[:1], hf_top100[:1])
    decode = score_top_k(predicted[1:], hf_top100[1:])
    report = TeacherForcingReport(prefill, decode, tuple(predicted))
    print("teacher-forcing prefill top-k:", asdict(prefill))
    print("teacher-forcing decode top-k:", asdict(decode))
    require_readiness_bar(prefill, label="teacher-forcing prefill")
    require_readiness_bar(decode, label="teacher-forcing decode")
    return report


def run_autoregressive(
    generator: Generator,
    prompt_token_ids: torch.Tensor,
    hf_completion_token_ids: torch.Tensor,
    *,
    max_new_tokens: int = 100,
) -> AutoregressiveReport:
    """Generate TT token-out and print aligned HF and TT completions for review."""

    if generator.tokenizer is None:
        raise ValueError("run_autoregressive requires the official tokenizer on Generator")
    hf_ids = tuple(int(token) for token in hf_completion_token_ids.reshape(-1)[:max_new_tokens])
    if len(hf_ids) != max_new_tokens:
        raise ValueError(f"HF completion has {len(hf_ids)} tokens, expected {max_new_tokens}")
    tt_ids = tuple(
        generator.generate_token_ids(
            prompt_token_ids.reshape(-1),
            max_new_tokens=max_new_tokens,
            sampling_mode="device",
            next_input=None,
            enable_trace=True,
        )
    )
    divergence = next((index for index, pair in enumerate(zip(hf_ids, tt_ids)) if pair[0] != pair[1]), None)
    report = AutoregressiveReport(
        prompt_token_count=prompt_token_ids.numel(),
        hf_token_ids=hf_ids,
        tt_token_ids=tt_ids,
        hf_completion=generator.tokenizer.decode(hf_ids, skip_special_tokens=False),
        tt_completion=generator.tokenizer.decode(tt_ids, skip_special_tokens=False),
        first_divergence=divergence,
    )
    print("HF completion:\n", report.hf_completion)
    print("TT completion:\n", report.tt_completion)
    print("first token divergence:", report.first_divergence)
    return report


__all__ = [
    "AutoregressiveReport",
    "TeacherForcingReport",
    "TopKReport",
    "run_autoregressive",
    "run_prefill_check",
    "run_teacher_forcing",
    "require_readiness_bar",
    "score_top_k",
]
