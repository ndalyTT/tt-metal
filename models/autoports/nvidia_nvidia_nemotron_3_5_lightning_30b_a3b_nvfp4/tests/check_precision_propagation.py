# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""Precision-config propagation check (datatype-sweep stage).

Builds a reduced (4-layer: mamba/moe/moe-or-mamba/attention) model from a
probe precision config that deviates from the code defaults in every
consumed field, then asserts the deviant values land in the LIVE runtime
objects: device weight tensor dtypes, KV-cache dtype, compute-kernel math
fidelities, persistent CCL payload buffers, and the logits tensor produced
by an actual prefill forward. A field that the construction path ignored or
hard-coded would fail the corresponding assertion.

Run: python .../tests/check_precision_propagation.py
Prints PROPAGATION_OK plus an observed-value table on success.
"""

import json
import os
from pathlib import Path

import torch

import ttnn

os.environ.setdefault("NEMOTRON_WEIGHT_CACHE", "/home/ttuser/nemo35lightning/weight_cache")

MODEL_DIR = Path(__file__).resolve().parents[1]
PROBE_PATH = MODEL_DIR / "doc" / "datatype_sweep" / "propagation_probe_config.json"

PROBE = {
    "schema": "nemotron_lightning_precision_v1",
    "config_id": "propagation_probe",
    "description": "Deviates from every code default to prove JSON->runtime propagation.",
    "weights": {
        "attn_proj": {"dtype": "bfp8", "fidelity": "hifi2"},  # default bfp4/lofi
        "mamba_proj": {"dtype": "bfp8", "fidelity": "hifi2"},  # default bfp4/lofi
        "moe_expert": {"dtype": "bfp8", "fidelity": "hifi2"},  # default bfp4/lofi
        "moe_shared": {"dtype": "bfp8", "fidelity": "hifi2"},
        "lm_head": {"dtype": "bfp8", "fidelity": "hifi2"},  # default bfp4/lofi
        "router_gate": {"dtype": "fp32", "fidelity": "hifi2"},  # default bf16/hifi4_fp32acc
        "embedding": {"dtype": "bf16"},  # only constructible value (asserted anyway)
    },
    # layer 1 is a MoE layer in the target config; give it a per-layer
    # exception so both the base policy and the exception path are proven.
    "layer_exceptions": {"1": {"moe_expert": {"dtype": "bfp4", "fidelity": "lofi"}}},
    "activations": {"residual_dtype": "bf16", "moe_activation_dtype": "bfp4"},  # default bfp8
    "ccl": {"decode_payload_dtype": "bf16", "prefill_payload_dtype": "bfp8"},  # default bfp8/bfp8
    "kv_cache": {"dtype": "bf16"},  # default bfp8
    "logits": {"dtype": "bfp8"},  # default bf16
    "sampling": {"style": "split_topk", "input_dtype": "bfp8", "max_top_k": 16},  # default 32
}

# mamba 0 / moe 1 (exception) / moe 3 (base policy) / attention 5
# (hybrid_override_pattern MEMEM*... -> M=mamba, E=moe, *=attention)
LAYERS = [0, 1, 3, 5]


def main():
    PROBE_PATH.write_text(json.dumps(PROBE, indent=1) + "\n")
    os.environ["NEMOTRON_PRECISION_CONFIG"] = str(PROBE_PATH)

    from models.autoports.nvidia_nvidia_nemotron_3_5_lightning_30b_a3b_nvfp4.tt.model import (
        NemotronLightningModel,
        open_full_model_mesh,
    )

    obs = {}
    mesh = open_full_model_mesh()
    try:
        model = NemotronLightningModel(mesh, max_batch_size=1, max_seq_len=8192, layer_indices=LAYERS)

        def check(name, got, want):
            obs[name] = str(got)
            assert got == want, f"{name}: observed {got}, config wants {want}"

        by_kind = {}
        for lyr, idx in zip(model.layers, LAYERS):
            by_kind.setdefault(lyr.kind, []).append((idx, lyr))

        # -- weight dtypes (live device tensors) --------------------------
        attn = by_kind["attention"][0][1]
        check("attn_proj.wqkv.dtype", attn.mixer.wqkv.dtype, ttnn.bfloat8_b)
        check("attn_proj.wo.dtype", attn.mixer.wo.dtype, ttnn.bfloat8_b)
        mamba = by_kind["mamba"][0][1]
        check("mamba_proj.in_proj.dtype", mamba.mixer.in_proj.dtype, ttnn.bfloat8_b)
        check("mamba_proj.out_proj.dtype", mamba.mixer.out_proj.dtype, ttnn.bfloat8_b)
        moes = dict(by_kind["moe"])
        assert 1 in moes, f"expected layer 1 to be MoE, kinds: {[(i, l.kind) for i, l in zip(LAYERS, model.layers)]}"
        base_moe = [l for i, l in moes.items() if i != 1]
        assert base_moe, "need a second MoE layer for the base-policy assertion; adjust LAYERS"
        check("moe_expert.up_w.dtype(base)", base_moe[0].mixer.up_w.dtype, ttnn.bfloat8_b)
        check("moe_expert.down_w.dtype(base)", base_moe[0].mixer.down_w.dtype, ttnn.bfloat8_b)
        check("moe_shared.shared_up.dtype", base_moe[0].mixer.shared_up.dtype, ttnn.bfloat8_b)
        check("layer_exceptions[1].moe_expert.up_w.dtype", moes[1].mixer.up_w.dtype, ttnn.bfloat4_b)
        if getattr(moes[1].mixer, "ep_up_w", None) is not None:
            check("layer_exceptions[1].moe_expert.ep_up_w.dtype", moes[1].mixer.ep_up_w.dtype, ttnn.bfloat4_b)
        check("router_gate.gate_w.dtype", base_moe[0].mixer.gate_w.dtype, ttnn.float32)
        check("lm_head.dtype", model.lm_head.dtype, ttnn.bfloat8_b)
        check("embedding.dtype", model.embed_w.dtype, ttnn.bfloat16)

        # -- fidelities (live compute-kernel configs) ----------------------
        hifi2 = ttnn.MathFidelity.HiFi2
        lofi = ttnn.MathFidelity.LoFi
        check("attn_proj.fidelity", attn.mixer.proj_ck.math_fidelity, hifi2)
        check("mamba_proj.fidelity", mamba.mixer.proj_ck.math_fidelity, hifi2)
        check("moe_expert.fidelity(base)", base_moe[0].mixer.expert_ck.math_fidelity, hifi2)
        check("layer_exceptions[1].moe_expert.fidelity", moes[1].mixer.expert_ck.math_fidelity, lofi)
        check("lm_head.fidelity", model.lm_ck.math_fidelity, hifi2)
        # router fidelity knob: consumed at the gate matmul call site
        # (compute_kernel_config=self.hifi2 if pol.router_hifi2 else self.hifi4)
        check("router_gate.hifi2_flag", base_moe[0].policy.router_hifi2, True)

        # -- KV cache / CCL payload / activations --------------------------
        check("kv_cache.dtype", attn.mixer.k_cache.dtype, ttnn.bfloat16)
        # decode CCL payload: persistent AG buffer allocated in the payload
        # dtype at init (attention/mamba follow the policy; MoE pinned BFP8).
        attn_pay = {d for (_, d) in attn._ar_bufs}
        check("ccl.decode_payload(attn buf dtype)", attn_pay, {ttnn.bfloat16})
        moe_pay = {d for (_, d) in base_moe[0]._ar_bufs}
        check("ccl.decode_payload(moe buf pinned)", moe_pay, {ttnn.bfloat8_b})
        check("ccl.prefill_flag", attn.policy.ccl_bfp8_prefill, True)
        check("ccl.decode_flag", attn.policy.ccl_bfp8_decode, False)
        check("activations.moe_act_dtype", base_moe[0].policy.moe_act_dtype, ttnn.bfloat4_b)
        check("sampling.max_top_k", model.fpol.max_top_k, 16)

        # -- runtime: real prefill forward through the deviant policy ------
        # (exercises the prefill CCL payload, the BFP4 MoE intermediates and
        # the logits dtype on device; 37 is deliberately non-tile-aligned).
        torch.manual_seed(0)
        toks = torch.randint(10, 100000, (1, 37))
        pt = ttnn.from_torch(
            torch.arange(model.paged.max_num_blocks, dtype=torch.int32).reshape(1, -1),
            dtype=ttnn.int32,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            device=mesh,
            mesh_mapper=ttnn.ReplicateTensorToMesh(mesh),
        )
        logits_dev = model.prefill_tokens(toks, page_table_dev=pt, return_device_last=True)
        check("logits.dtype(device prefill output)", logits_dev.dtype, ttnn.bfloat8_b)
        host = model.logits_to_host(logits_dev)
        assert torch.isfinite(host).all(), "prefill logits contain non-finite values"
        obs["prefill_logits_top5"] = str(host[0].topk(5).indices.tolist())

        print("OBSERVED:")
        for k, v in obs.items():
            print(f"  {k:45s} = {v}")
        print("PROPAGATION_OK")
    finally:
        ttnn.close_mesh_device(mesh)
        ttnn.set_fabric_config(ttnn.FabricConfig.DISABLED)


if __name__ == "__main__":
    main()
