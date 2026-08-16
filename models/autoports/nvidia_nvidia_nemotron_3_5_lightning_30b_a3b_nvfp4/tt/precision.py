# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""Precision-config loader for the datatype-sweep stage.

Maps a JSON precision config (schema ``nemotron_lightning_precision_v1``)
onto the runtime policy objects the model actually constructs from:
``MultichipPolicy`` (decoder-stack dtypes/fidelities), ``FullModelPolicy``
(terminal-path dtypes/fidelities) and the residual/activation dtype passed
to ``NemotronLightningModel``. Every JSON field is either consumed or the
loader raises — a config cannot silently carry ignored fields.

Default resolution order (``resolve_policies``):

1. ``NEMOTRON_PRECISION_BASELINE=1`` -> code-default policies (safe baseline
   escape hatch, ignores any JSON);
2. ``NEMOTRON_PRECISION_CONFIG=<path>`` -> that JSON (sweep candidates);
3. ``doc/datatype_sweep/selected_precision_config.json`` if present -> the
   stage-selected default policy;
4. otherwise the code-default policies (identical to 3 once the selected
   config is written, by construction).

``NemotronLightningModel`` calls ``resolve_policies()`` whenever the caller
does not pass explicit ``policy``/``full_policy`` objects, so the readiness
runners, the benchmark harness, and any later vLLM adapter that goes through
``build_generator`` consume the selected config by default.
"""

import dataclasses
import json
import os
from pathlib import Path

import ttnn

MODEL_DIR = Path(__file__).resolve().parents[1]
SELECTED_PRECISION_PATH = MODEL_DIR / "doc" / "datatype_sweep" / "selected_precision_config.json"

SCHEMA = "nemotron_lightning_precision_v1"

_DTYPES = {
    "bf16": ttnn.bfloat16,
    "bfp8": ttnn.bfloat8_b,
    "bfp4": ttnn.bfloat4_b,
    "fp32": ttnn.float32,
}

# fidelity string -> (lofi_flag_value,) for the group's boolean knob.
# The decoder exposes fidelity as LoFi-vs-HiFi2 booleans per matmul group
# (attn_lofi / mamba_proj_lofi / moe_lofi / lm_head_lofi); the router gate is
# HiFi4+fp32acc vs HiFi2 (router_hifi2).
_GROUP_FIDELITY = {"lofi": True, "hifi2": False}


def _dtype(name, *, field):
    try:
        return _DTYPES[name]
    except KeyError:
        raise ValueError(f"{field}: unknown dtype {name!r} (expected one of {sorted(_DTYPES)})")


def _group(cfg, name, *, dtypes, fidelities=None):
    """Validate one weight-group entry and return (ttnn dtype, fidelity str)."""
    g = cfg["weights"][name]
    extra = set(g) - {"dtype", "fidelity"}
    if extra:
        raise ValueError(f"weights.{name}: unconsumed keys {sorted(extra)}")
    d = g["dtype"]
    if d not in dtypes:
        raise ValueError(f"weights.{name}.dtype={d!r} not constructible (supported: {sorted(dtypes)})")
    f = g.get("fidelity")
    if fidelities is None:
        if f is not None:
            raise ValueError(f"weights.{name}.fidelity is not a runtime knob for this group")
    elif f not in fidelities:
        raise ValueError(f"weights.{name}.fidelity={f!r} not constructible (supported: {sorted(fidelities)})")
    return _dtype(d, field=f"weights.{name}.dtype"), f


def load_precision_config(path):
    with open(path) as fh:
        cfg = json.load(fh)
    if cfg.get("schema") != SCHEMA:
        raise ValueError(f"{path}: schema={cfg.get('schema')!r}, expected {SCHEMA!r}")
    return cfg


def policies_from_config(cfg, *, path="<inline>"):
    """Build (MultichipPolicy, FullModelPolicy, extras) from a precision config.

    extras: {"residual_dtype": ttnn dtype, "layer_exceptions": {int: MultichipPolicy},
             "config_id": str}
    Raises on any field the runtime cannot construct.
    """
    # Import here to avoid a circular import (model.py imports this module).
    from models.autoports.nvidia_nvidia_nemotron_3_5_lightning_30b_a3b_nvfp4.tt.model import FullModelPolicy
    from models.autoports.nvidia_nvidia_nemotron_3_5_lightning_30b_a3b_nvfp4.tt.multichip_decoder import MultichipPolicy

    top_extra = set(cfg) - {
        "schema",
        "config_id",
        "description",
        "weights",
        "layer_exceptions",
        "activations",
        "ccl",
        "kv_cache",
        "logits",
        "sampling",
        "provenance",
    }
    if top_extra:
        raise ValueError(f"{path}: unconsumed top-level keys {sorted(top_extra)}")

    w_extra = set(cfg["weights"]) - {
        "attn_proj",
        "mamba_proj",
        "moe_expert",
        "moe_shared",
        "lm_head",
        "router_gate",
        "embedding",
    }
    if w_extra:
        raise ValueError(f"{path}: unconsumed weight groups {sorted(w_extra)}")

    bfp = {"bf16", "bfp8", "bfp4"}
    attn_d, attn_f = _group(cfg, "attn_proj", dtypes=bfp, fidelities=_GROUP_FIDELITY)
    mamba_d, mamba_f = _group(cfg, "mamba_proj", dtypes=bfp, fidelities=_GROUP_FIDELITY)
    moe_d, moe_f = _group(cfg, "moe_expert", dtypes=bfp, fidelities=_GROUP_FIDELITY)
    shared_d, shared_f = _group(cfg, "moe_shared", dtypes=bfp, fidelities=_GROUP_FIDELITY)
    if shared_f != moe_f:
        # Routed + shared expert matmuls share one compute-kernel knob
        # (expert_ck / moe_lofi); a split fidelity is not constructible.
        raise ValueError(f"{path}: moe_shared.fidelity must equal moe_expert.fidelity (single expert_ck knob)")
    lm_d, lm_f = _group(cfg, "lm_head", dtypes=bfp, fidelities=_GROUP_FIDELITY)
    router_d, router_f = _group(cfg, "router_gate", dtypes={"bf16", "fp32"}, fidelities={"hifi4_fp32acc", "hifi2"})
    embed_d, _ = _group(cfg, "embedding", dtypes={"bf16"})  # row-major lookup table: bf16 only

    act = cfg["activations"]
    act_extra = set(act) - {"residual_dtype", "moe_activation_dtype"}
    if act_extra:
        raise ValueError(f"{path}: unconsumed activation keys {sorted(act_extra)}")
    if act["residual_dtype"] != "bf16":
        # The width-sharded L1 residual contract and the norm/mixer entry
        # paths are constructed for BF16 activations; other residual dtypes
        # are not a runtime knob.
        raise ValueError(f"{path}: activations.residual_dtype={act['residual_dtype']!r} not constructible (bf16 only)")
    residual_dtype = _dtype(act["residual_dtype"], field="activations.residual_dtype")
    moe_act_d = _dtype(act["moe_activation_dtype"], field="activations.moe_activation_dtype")
    if moe_act_d not in (ttnn.bfloat16, ttnn.bfloat8_b, ttnn.bfloat4_b):
        raise ValueError(f"{path}: activations.moe_activation_dtype must be bf16/bfp8/bfp4")

    ccl = cfg["ccl"]
    ccl_extra = set(ccl) - {"decode_payload_dtype", "prefill_payload_dtype"}
    if ccl_extra:
        raise ValueError(f"{path}: unconsumed ccl keys {sorted(ccl_extra)}")
    if ccl["decode_payload_dtype"] not in ("bf16", "bfp8") or ccl["prefill_payload_dtype"] not in ("bf16", "bfp8"):
        # The all-reduce payload knob is BFP8-vs-activation-dtype(BF16); the
        # MoE decode mixer always emits BFP8 partials (see multichip_decoder).
        raise ValueError(f"{path}: ccl payload dtypes support bf16|bfp8 only")

    kv = cfg["kv_cache"]
    kv_extra = set(kv) - {"dtype"}
    if kv_extra:
        raise ValueError(f"{path}: unconsumed kv_cache keys {sorted(kv_extra)}")
    kv_d = _dtype(kv["dtype"], field="kv_cache.dtype")

    logits = cfg["logits"]
    if set(logits) - {"dtype"}:
        raise ValueError(f"{path}: unconsumed logits keys")
    logits_d = _dtype(logits["dtype"], field="logits.dtype")

    samp = cfg.get("sampling", {})
    samp_extra = set(samp) - {"style", "input_dtype", "max_top_k"}
    if samp_extra:
        raise ValueError(f"{path}: unconsumed sampling keys {sorted(samp_extra)}")
    if samp.get("style", "split_topk") != "split_topk":
        raise ValueError(f"{path}: sampling.style must be 'split_topk' (Sampling1D is the only sampler)")
    if samp.get("input_dtype", logits["dtype"]) != logits["dtype"]:
        raise ValueError(f"{path}: sampling.input_dtype must equal logits.dtype (sampler reads the LM-head output)")

    mc = MultichipPolicy(
        attn_w_dtype=attn_d,
        attn_lofi=_GROUP_FIDELITY[attn_f],
        mamba_w_dtype=mamba_d,
        mamba_proj_lofi=_GROUP_FIDELITY[mamba_f],
        moe_expert_dtype=moe_d,
        moe_shared_dtype=shared_d,
        moe_lofi=_GROUP_FIDELITY[moe_f],
        moe_act_dtype=moe_act_d,
        kv_cache_dtype=kv_d,
        router_bf16=(router_d == ttnn.bfloat16),
        router_hifi2=(router_f == "hifi2"),
        ccl_bfp8_decode=(ccl["decode_payload_dtype"] == "bfp8"),
        ccl_bfp8_prefill=(ccl["prefill_payload_dtype"] == "bfp8"),
    )

    fp_kwargs = {
        "lm_head_dtype": lm_d,
        "lm_head_lofi": _GROUP_FIDELITY[lm_f],
        "embed_dtype": embed_d,
        "logits_dtype": logits_d,
    }
    if "max_top_k" in samp:
        fp_kwargs["max_top_k"] = int(samp["max_top_k"])
    fp = FullModelPolicy(**fp_kwargs)

    exceptions = {}
    for k, ov in cfg.get("layer_exceptions", {}).items():
        lyr = int(k)
        fields = {}
        for gname, gcfg in ov.items():
            if gname not in ("attn_proj", "mamba_proj", "moe_expert", "moe_shared"):
                raise ValueError(f"{path}: layer_exceptions[{k}]: group {gname!r} has no per-layer knob")
            sub = {"attn_proj": ("attn_w_dtype", "attn_lofi"), "mamba_proj": ("mamba_w_dtype", "mamba_proj_lofi")}
            sub["moe_expert"] = ("moe_expert_dtype", "moe_lofi")
            sub["moe_shared"] = ("moe_shared_dtype", "moe_lofi")
            d_field, f_field = sub[gname]
            if set(gcfg) - {"dtype", "fidelity"}:
                raise ValueError(f"{path}: layer_exceptions[{k}].{gname}: unconsumed keys")
            if "dtype" in gcfg:
                fields[d_field] = _dtype(gcfg["dtype"], field=f"layer_exceptions[{k}].{gname}.dtype")
            if "fidelity" in gcfg:
                if gcfg["fidelity"] not in _GROUP_FIDELITY:
                    raise ValueError(f"{path}: layer_exceptions[{k}].{gname}.fidelity not constructible")
                fields[f_field] = _GROUP_FIDELITY[gcfg["fidelity"]]
        exceptions[lyr] = dataclasses.replace(mc, **fields)

    extras = {
        "residual_dtype": residual_dtype,
        "layer_exceptions": exceptions,
        "config_id": cfg.get("config_id", Path(path).stem),
    }
    return mc, fp, extras


def resolve_policies():
    """Default policy resolution for NemotronLightningModel (see module doc).

    Returns (policy | None, full_policy | None, extras). ``None`` means "use
    the code-default policy object".
    """
    if os.environ.get("NEMOTRON_PRECISION_BASELINE") == "1":
        return None, None, {"residual_dtype": None, "layer_exceptions": {}, "config_id": "code-defaults(baseline-env)"}
    env = os.environ.get("NEMOTRON_PRECISION_CONFIG")
    if env:
        path = Path(env)
        return policies_from_config(load_precision_config(path), path=str(path))
    if SELECTED_PRECISION_PATH.exists():
        return policies_from_config(load_precision_config(SELECTED_PRECISION_PATH), path=str(SELECTED_PRECISION_PATH))
    return None, None, {"residual_dtype": None, "layer_exceptions": {}, "config_id": "code-defaults"}
