#!/usr/bin/env python3
"""Reject mechanically degenerate complete-model TT generation artifacts.

Exit codes follow the model-bringup runner contract: 0 pass, 1 advisory,
2 critical, and 3 checker/input error.  HF/CPU teacher references and reduced
layer probes are deliberately excluded; this guardrail is for free-running TT
generation (and, when selected, vLLM serving output).
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Iterable

TOKEN_KEYS = (
    "completion_token_ids",
    "generated_token_ids",
    "output_token_ids",
    "autoregressive_token_ids",
)


def slugify(hf_model: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", hf_model.lower()).strip("_")


def walk(value: Any, path: str = "") -> Iterable[tuple[str, Any]]:
    if isinstance(value, dict):
        for key, child in value.items():
            child_path = f"{path}.{key}" if path else str(key)
            yield from walk(child, child_path)
    elif isinstance(value, list):
        yield path, value
        for index, child in enumerate(value):
            yield from walk(child, f"{path}[{index}]")
    else:
        yield path, value


def string_evidence(payload: dict[str, Any]) -> str:
    return "\n".join(str(value).lower() for _, value in walk(payload) if isinstance(value, str))


def is_tt_artifact(payload: dict[str, Any]) -> bool:
    if payload.get("backend") in {"tt", "ttnn", "tt-metal", "vllm-tt"}:
        return True
    runtime = payload.get("runtime")
    if isinstance(runtime, dict) and str(runtime.get("kind", "")).lower().startswith(("tt", "vllm-tt")):
        return True
    return bool(payload.get("runtime_fallback_audit")) and "cpu-kernel-translation" not in string_evidence(payload)


def is_complete_model(payload: dict[str, Any]) -> bool:
    for key in ("full_model", "complete_model", "all_layers"):
        if payload.get(key) is True:
            return True
    runtime = payload.get("runtime")
    if isinstance(runtime, dict) and runtime.get("layers") == 43:
        return True
    for key in ("layer_indices", "layers"):
        value = payload.get(key)
        if isinstance(value, list) and len(value) == 43:
            return True
    return False


def scope_matches(path: Path, payload: dict[str, Any], scope: str) -> bool:
    evidence = f"{path.as_posix().lower()}\n{string_evidence(payload)}"
    is_vllm = "vllm" in evidence
    if scope == "vllm":
        return is_vllm
    if scope == "autoregressive":
        return not is_vllm
    return True


def token_sequences(payload: dict[str, Any]) -> list[tuple[str, list[int]]]:
    sequences = []
    for path, value in walk(payload):
        key = path.rsplit(".", 1)[-1].split("[", 1)[0]
        if key not in TOKEN_KEYS or not isinstance(value, list):
            continue
        if value and all(isinstance(token, int) and not isinstance(token, bool) for token in value):
            sequences.append((path, [int(token) for token in value]))
    return sequences


def degeneration_findings(tokens: list[int]) -> list[str]:
    if len(tokens) < 8:
        return [f"only {len(tokens)} generated tokens; at least 8 are required for the mechanical check"]
    findings = []
    counts = Counter(tokens)
    token, count = counts.most_common(1)[0]
    if count / len(tokens) >= 0.9:
        findings.append(f"single-token collapse: token {token} occupies {count}/{len(tokens)} positions")
    for offset in (0, 1):
        pairs = list(zip(tokens[offset::2], tokens[offset + 1 :: 2], strict=False))
        if len(pairs) >= 4:
            doubled = sum(left == right for left, right in pairs)
            if doubled / len(pairs) >= 0.8:
                findings.append(
                    f"doubled-token pattern at offset {offset}: {doubled}/{len(pairs)} adjacent pairs match"
                )
    return findings


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", default="")
    parser.add_argument("--hf-model", default="")
    parser.add_argument("--missing-artifacts", choices=("ignore", "advisory", "critical"), default="advisory")
    parser.add_argument("--scope", choices=("autoregressive", "vllm", "all"), default="all")
    args = parser.parse_args()

    if args.model_dir:
        model_dir = Path(args.model_dir)
    elif args.hf_model:
        model_dir = Path("models/autoports") / slugify(args.hf_model)
    else:
        print("Neither --model-dir nor --hf-model was provided.", file=sys.stderr)
        return 3
    if not model_dir.is_dir():
        print(f"Model directory does not exist: {model_dir}", file=sys.stderr)
        return 3

    candidates: list[tuple[Path, str, list[int]]] = []
    parse_errors = []
    for path in sorted((model_dir / "doc").rglob("*.json")) if (model_dir / "doc").is_dir() else ():
        try:
            payload = json.loads(path.read_text())
        except Exception as exc:
            parse_errors.append(f"{path}: {exc}")
            continue
        if not isinstance(payload, dict):
            continue
        if (
            not is_tt_artifact(payload)
            or not is_complete_model(payload)
            or not scope_matches(path, payload, args.scope)
        ):
            continue
        candidates.extend((path, sequence_path, tokens) for sequence_path, tokens in token_sequences(payload))

    if not candidates:
        message = f"No complete-model TT {args.scope} token artifact found under {model_dir / 'doc'}."
        if parse_errors:
            message += f" ({len(parse_errors)} JSON parse errors were ignored.)"
        if args.missing_artifacts == "critical":
            print(f"CRITICAL: {message}", file=sys.stderr)
            return 2
        if args.missing_artifacts == "advisory":
            print(f"ADVISORY: {message}", file=sys.stderr)
            return 1
        print(message)
        return 0

    critical = []
    for path, sequence_path, tokens in candidates:
        for finding in degeneration_findings(tokens):
            critical.append(f"{path}:{sequence_path}: {finding}")
    if critical:
        for finding in critical:
            print(f"DEGENERATE OUTPUT: {finding}", file=sys.stderr)
        return 2

    print(f"Degeneracy check passed for {len(candidates)} complete-model TT token sequence(s).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
