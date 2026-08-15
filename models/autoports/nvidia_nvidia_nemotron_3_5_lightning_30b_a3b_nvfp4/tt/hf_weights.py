# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""Host-side weight tooling for nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-NVFP4.

The checkpoint stores weights under ``backbone.layers.<idx>.*`` with modelopt
MIXED_PRECISION quantization:

- Mamba ``in_proj``/``out_proj``: FP8 (float8_e4m3fn) with a per-tensor fp32
  ``weight_scale`` (``input_scale`` is the activation quant scale; unused for
  the bf16 bringup path).
- MoE routed experts, shared experts and ``lm_head``: NVFP4 (W4A16), packed two
  e2m1 values per uint8 byte along the input dim, fp8_e4m3 ``weight_scale`` per
  contiguous group of 16 inputs, plus a per-tensor fp32 ``weight_scale_2``.
- Attention q/k/v/o, conv1d, norms, router gate, A_log/D/dt_bias: unquantized.
  ``k_scale``/``v_scale`` belong to the FP8 KV-cache scheme and are dropped for
  the bf16 KV-cache bringup path.

``load_block_state_dict(layer_idx)`` returns a module-local torch state dict
(keys like ``norm.weight``, ``mixer.in_proj.weight``) with all weights
dequantized to a plain dtype, matching what an unquantized
``NemotronHBlock(config, layer_idx)`` expects, with routed experts stacked into
3D tensors (``mixer.experts.up_proj`` -> (num_experts, inter, hidden)).
"""

import json
import os
from glob import glob

import torch
from safetensors import safe_open

HF_MODEL_ID = "nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-NVFP4"

# e2m1 magnitude table for NVFP4 (sign in bit 3).
_E2M1_LUT = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], dtype=torch.float32)
_NVFP4_GROUP = 16


def snapshot_dir():
    override = os.environ.get("NEMOTRON_SNAPSHOT_DIR")
    if override:
        return override
    hub = os.path.expanduser(
        os.environ.get("HF_HUB_CACHE", os.path.join(os.environ.get("HF_HOME", "~/.cache/huggingface"), "hub"))
    )
    pattern = os.path.join(hub, "models--nvidia--NVIDIA-Nemotron-3.5-Lightning-30B-A3B-NVFP4", "snapshots", "*")
    candidates = [p for p in glob(pattern) if os.path.isdir(p)]
    if not candidates:
        raise FileNotFoundError(f"No local snapshot for {HF_MODEL_ID}; looked at {pattern}")
    return sorted(candidates)[-1]


def load_hf_config():
    from transformers import AutoConfig

    return AutoConfig.from_pretrained(snapshot_dir())


class _ShardReader:
    """Reads tensors from the sharded safetensors checkpoint by name."""

    def __init__(self, snapshot=None):
        self.snapshot = snapshot or snapshot_dir()
        with open(os.path.join(self.snapshot, "model.safetensors.index.json")) as f:
            self.weight_map = json.load(f)["weight_map"]
        self._open = {}

    def keys(self):
        return self.weight_map.keys()

    def __contains__(self, name):
        return name in self.weight_map

    def get(self, name):
        fname = self.weight_map[name]
        if fname not in self._open:
            self._open[fname] = safe_open(os.path.join(self.snapshot, fname), framework="pt")
        return self._open[fname].get_tensor(name)

    def close(self):
        self._open.clear()


def dequant_nvfp4(packed_u8, weight_scale_fp8, weight_scale_2):
    """Dequantize modelopt NVFP4: low nibble = even input element."""
    lo = packed_u8 & 0x0F
    hi = packed_u8 >> 4
    codes = torch.stack([lo, hi], dim=-1).reshape(packed_u8.shape[0], -1)
    mag = _E2M1_LUT[(codes & 0x7).long()]
    sign = torch.where(codes & 0x8 != 0, -1.0, 1.0)
    vals = mag * sign
    out_dim, in_dim = vals.shape
    scales = weight_scale_fp8.float() * weight_scale_2.float()
    assert scales.shape == (out_dim, in_dim // _NVFP4_GROUP), (scales.shape, vals.shape)
    vals = vals.reshape(out_dim, in_dim // _NVFP4_GROUP, _NVFP4_GROUP) * scales[..., None]
    return vals.reshape(out_dim, in_dim)


def dequant_fp8(weight_fp8, weight_scale):
    return weight_fp8.float() * weight_scale.float()


def _dequant_linear(reader, prefix):
    """Dequantize `<prefix>.weight` regardless of its quantization scheme."""
    w = reader.get(f"{prefix}.weight")
    if w.dtype == torch.uint8:
        return dequant_nvfp4(w, reader.get(f"{prefix}.weight_scale"), reader.get(f"{prefix}.weight_scale_2"))
    if w.dtype == torch.float8_e4m3fn:
        return dequant_fp8(w, reader.get(f"{prefix}.weight_scale"))
    return w.float()


def load_block_state_dict(layer_idx, dtype=torch.bfloat16, snapshot=None, reader=None, config=None):
    """Return the dequantized module-local state dict for one decoder block."""
    reader = reader or _ShardReader(snapshot)
    config = config or load_hf_config()
    kind = config.layers_block_type[layer_idx]
    base = f"backbone.layers.{layer_idx}"
    sd = {"norm.weight": reader.get(f"{base}.norm.weight").float()}

    if kind == "mamba":
        for name in ("A_log", "D", "dt_bias", "conv1d.bias", "norm.weight"):
            sd[f"mixer.{name}"] = reader.get(f"{base}.mixer.{name}").float()
        sd["mixer.conv1d.weight"] = reader.get(f"{base}.mixer.conv1d.weight").float()
        sd["mixer.in_proj.weight"] = _dequant_linear(reader, f"{base}.mixer.in_proj")
        sd["mixer.out_proj.weight"] = _dequant_linear(reader, f"{base}.mixer.out_proj")
    elif kind == "attention":
        for name in ("q_proj", "k_proj", "v_proj", "o_proj"):
            sd[f"mixer.{name}.weight"] = _dequant_linear(reader, f"{base}.mixer.{name}")
    elif kind == "moe":
        sd["mixer.gate.weight"] = reader.get(f"{base}.mixer.gate.weight").float()
        sd["mixer.gate.e_score_correction_bias"] = reader.get(f"{base}.mixer.gate.e_score_correction_bias").float()
        for name in ("up_proj", "down_proj"):
            sd[f"mixer.shared_experts.{name}.weight"] = _dequant_linear(reader, f"{base}.mixer.shared_experts.{name}")
            stacked = torch.stack(
                [_dequant_linear(reader, f"{base}.mixer.experts.{e}.{name}") for e in range(config.n_routed_experts)]
            )
            sd[f"mixer.experts.{name}"] = stacked
    else:
        raise ValueError(f"Unsupported layer kind {kind!r} at layer {layer_idx}")

    fp32_keys = {"mixer.gate.weight", "mixer.gate.e_score_correction_bias", "mixer.A_log", "mixer.D", "mixer.dt_bias"}
    return {k: (v if k in fp32_keys else v.to(dtype)) for k, v in sd.items()}


def collect_stats(state_dict):
    """Per-tensor stats used to generate synthetic weights without HF downloads."""
    stats = {}
    for k, v in state_dict.items():
        vf = v.float()
        stats[k] = {
            "shape": list(v.shape),
            "dtype": str(v.dtype).replace("torch.", ""),
            "mean": vf.mean().item(),
            "std": vf.std().item(),
            "min": vf.min().item(),
            "max": vf.max().item(),
        }
    return stats


def synthetic_state_dict_from_stats(stats, seed=0):
    """Deterministic synthetic state dict with the real shapes/dtypes/moments."""
    gen = torch.Generator().manual_seed(seed)
    sd = {}
    for k, meta in stats.items():
        shape = tuple(meta["shape"])
        dtype = getattr(torch, meta["dtype"])
        if k.endswith("norm.weight"):
            # Norm weights sit near their mean; heavy random tails distort activations.
            t = torch.full(shape, meta["mean"], dtype=torch.float32)
            t += torch.randn(shape, generator=gen) * min(meta["std"], 0.05)
        elif k == "mixer.A_log":
            t = torch.empty(shape).uniform_(0.1, 4.0, generator=gen)
        elif k == "mixer.dt_bias":
            t = torch.empty(shape).uniform_(meta["min"], meta["max"], generator=gen)
        elif k == "mixer.D":
            t = torch.full(shape, meta["mean"], dtype=torch.float32)
            t += torch.randn(shape, generator=gen) * meta["std"]
        else:
            t = torch.randn(shape, generator=gen) * meta["std"] + meta["mean"]
        sd[k] = t.to(dtype)
    return sd
