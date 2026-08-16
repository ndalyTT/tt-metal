# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""Aggregate datatype-sweep candidate runs into sweep_results.json/csv.

Parses doc/datatype_sweep/runs/<config_id>/{teacher_forcing.log,
prefill_check.log,bench.log} plus the candidate config JSON, applies the
acceptance bar, and writes the sweep_results artifacts. Rows for candidates
rejected before a full-model run (smoke failures / recorded blockers) can be
injected via doc/datatype_sweep/extra_rows.json.
"""

import csv
import json
import re
import subprocess
from pathlib import Path

MODEL_DIR = Path(__file__).resolve().parents[1]
SWEEP = MODEL_DIR / "doc" / "datatype_sweep"

BAR = {"top1": 0.90, "top5": 0.98, "top100": 1.00}
HW = "QuietBox2 Blackhole (2x p300c, 4 chips)"
MESH = "MeshShape(1,4) ring, FABRIC_1D_RING, TP=4"

AGG_RE = re.compile(
    r"AGGREGATE\s+top1=([\d.]+) \((\d+)/(\d+)\)\s+top5=([\d.]+) \(\d+/\d+\)\s+top100=([\d.]+) \(\d+/\d+\)"
    r"(?:\s+TTFT=([\d.]+)ms)?(?:\s+decode=([\d.]+) t/s/u)?(?:\s+e2e=([\d.]+) t/s/u)?"
)


def parse_aggregate(path):
    if not path.exists():
        return None
    for line in path.read_text(errors="replace").splitlines():
        m = AGG_RE.search(line)
        if m:
            d = {
                "top1": float(m.group(1)),
                "matches_top1": int(m.group(2)),
                "total": int(m.group(3)),
                "top5": float(m.group(4)),
                "top100": float(m.group(5)),
            }
            if m.group(6):
                d["ttft_ms"] = float(m.group(6))
            if m.group(7):
                d["decode_t_s_u"] = float(m.group(7))
            return d
    return None


def parse_bench(path):
    if not path.exists():
        return None
    txt = path.read_text(errors="replace")
    d = {}
    m = re.search(r"TTFT_MS ([\d.]+)", txt)
    if m:
        d["warmed_ttft_ms"] = float(m.group(1))
    m = re.search(r"TOKEN_OUT_DECODE ms/tok ([\d.]+)\s+t/s/u ([\d.]+)", txt)
    if m:
        d["token_out_ms_per_tok"] = float(m.group(1))
        d["token_out_t_s_u"] = float(m.group(2))
    m = re.search(r"TEACHER_FORCED e2e [\d.]+s\s+decode ms/tok ([\d.]+)", txt)
    if m:
        d["bench_tf_decode_ms_per_tok"] = float(m.group(1))
    d["bench_ok"] = "BENCH_OK" in txt
    m = re.search(r"COUNTERS (\{.*?\})", txt)
    if m:
        d["counters"] = m.group(1)
    return d or None


def main():
    commit = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, cwd=MODEL_DIR).stdout.strip()
    rows = []
    for cfg_path in sorted((SWEEP / "configs").glob("c*.json")):
        cfg = json.loads(cfg_path.read_text())
        cid = cfg["config_id"]
        rundir = SWEEP / "runs" / cid
        tf = parse_aggregate(rundir / "teacher_forcing.log")
        pf = parse_aggregate(rundir / "prefill_check.log")
        bench = parse_bench(rundir / "bench.log")
        tf_samples = []
        if tf:
            tf_samples.append(tf["decode_t_s_u"])
            rerun = parse_aggregate(rundir / "teacher_forcing_rerun2.log")
            if rerun and rerun.get("decode_t_s_u"):
                tf_samples.append(rerun["decode_t_s_u"])
                # accuracy must agree across samples; keep the first-run stats
                assert rerun["top1"] == tf["top1"] or abs(rerun["top1"] - tf["top1"]) <= 0.01, cid
        if tf is None and pf is None and bench is None:
            continue  # not run (e.g. rejected at smoke; covered by extra_rows)
        w = cfg["weights"]
        dtype_policy = (
            f"attn {w['attn_proj']['dtype']}/mamba {w['mamba_proj']['dtype']}"
            f"/moe {w['moe_expert']['dtype']}/shared {w['moe_shared']['dtype']}"
            f"/lmhead {w['lm_head']['dtype']}; kv {cfg['kv_cache']['dtype']}"
            f"; ccl {cfg['ccl']['decode_payload_dtype']}+{cfg['ccl']['prefill_payload_dtype']}"
            f"; moe_act {cfg['activations']['moe_activation_dtype']}"
            f"; resid {cfg['activations']['residual_dtype']}; logits {cfg['logits']['dtype']}"
        )
        fid_policy = (
            f"attn {w['attn_proj']['fidelity']}/mamba {w['mamba_proj']['fidelity']}"
            f"/moe {w['moe_expert']['fidelity']}/lmhead {w['lm_head']['fidelity']}"
            f"/router {w['router_gate']['fidelity']}"
        )
        passed = None
        if tf:
            passed = tf["top1"] >= BAR["top1"] and tf["top5"] >= BAR["top5"] and tf["top100"] >= BAR["top100"]
            if pf:
                passed = (
                    passed and pf["top1"] >= BAR["top1"] and pf["top5"] >= BAR["top5"] and pf["top100"] >= BAR["top100"]
                )
        row = {
            "config_id": cid,
            "precision_config_path": str(cfg_path.relative_to(MODEL_DIR)),
            "description": cfg.get("description", ""),
            "dtype_policy": dtype_policy,
            "fidelity_policy": fid_policy,
            "layer_exceptions": cfg.get("layer_exceptions", {}),
            "tf_top1": tf and tf["top1"],
            "tf_top5": tf and tf["top5"],
            "tf_top100": tf and tf["top100"],
            "prefill_top1": pf and pf["top1"],
            "prefill_top5": pf and pf["top5"],
            "prefill_top100": pf and pf["top100"],
            "tokens": tf and tf["total"],
            "reference": "readiness_aime24_chat.refpt (AIME24 chat template, 166-token prompt, 100 gen tokens, k=100)",
            "tf_decode_t_s_u": (sum(tf_samples) / len(tf_samples)) if tf_samples else None,
            "tf_decode_t_s_u_samples": tf_samples or None,
            "tf_decode_regime": "trace-verified teacher forcing (run_teacher_forcing, enable_trace=True enforced; forced-token host write per step); value = mean of samples",
            "tf_ttft_ms_eager_166": tf and tf.get("ttft_ms"),
            "warmed_ttft_ms_p128": bench and bench.get("warmed_ttft_ms"),
            "token_out_t_s_u": bench and bench.get("token_out_t_s_u"),
            "token_out_ms_per_tok": bench and bench.get("token_out_ms_per_tok"),
            "bench_tf_decode_ms_per_tok": bench and bench.get("bench_tf_decode_ms_per_tok"),
            "bench_regime": "warmed batch-1 prompt-128/gen-128 traced token-out, no per-step readback (bench_full_model.py)",
            "pass": passed,
            "bar": BAR,
            "commands": [
                f"NEMOTRON_PRECISION_CONFIG={MODEL_DIR}/doc/datatype_sweep/configs/{cfg_path.name} python {MODEL_DIR}/tests/run_readiness.py teacher_forcing",
                f"NEMOTRON_PRECISION_CONFIG={MODEL_DIR}/doc/datatype_sweep/configs/{cfg_path.name} python {MODEL_DIR}/tests/run_readiness.py prefill",
                f"NEMOTRON_PRECISION_CONFIG={MODEL_DIR}/doc/datatype_sweep/configs/{cfg_path.name} python {MODEL_DIR}/tests/bench_full_model.py --gen-len 128 --prompt-len 128",
                f"(driver: bash {MODEL_DIR}/tests/run_sweep_candidate.sh {cid})",
            ],
            "hardware": HW,
            "mesh": MESH,
            "commit": commit,
        }
        rows.append(row)

    extra = SWEEP / "extra_rows.json"
    if extra.exists():
        rows += json.loads(extra.read_text())

    out = {
        "model": "nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-NVFP4",
        "stage": "datatype-sweep",
        "acceptance_bar": BAR,
        "ranking_metric": "tf_decode_t_s_u (trace-verified teacher-forcing decode)",
        "hardware": HW,
        "mesh": MESH,
        "commit": commit,
        "results": rows,
    }
    (SWEEP / "sweep_results.json").write_text(json.dumps(out, indent=1) + "\n")

    cols = [
        "config_id",
        "dtype_policy",
        "fidelity_policy",
        "tf_top1",
        "tf_top5",
        "tf_top100",
        "prefill_top1",
        "prefill_top5",
        "prefill_top100",
        "tf_decode_t_s_u",
        "warmed_ttft_ms_p128",
        "token_out_t_s_u",
        "bench_tf_decode_ms_per_tok",
        "pass",
        "measurement_regime",
        "hardware",
        "mesh",
        "commit",
    ]
    with open(SWEEP / "sweep_results.csv", "w", newline="") as fh:
        wcsv = csv.DictWriter(fh, fieldnames=cols, extrasaction="ignore")
        wcsv.writeheader()
        for r in rows:
            r2 = dict(r)
            r2["measurement_regime"] = r.get("tf_decode_regime", r.get("measurement_regime", ""))
            wcsv.writerow(r2)
    print(f"wrote {len(rows)} rows")
    for r in rows:
        print(
            f"{r['config_id']:24s} tf_top1={r.get('tf_top1')} tf_top5={r.get('tf_top5')} "
            f"tf_dec={r.get('tf_decode_t_s_u')} ttft={r.get('warmed_ttft_ms_p128')} pass={r.get('pass')}"
        )


if __name__ == "__main__":
    main()
