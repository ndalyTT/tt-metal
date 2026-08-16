import os
import time

import torch

import ttnn

os.environ.setdefault("NEMOTRON_WEIGHT_CACHE", "/home/ttuser/nemo35lightning/weight_cache")
from models.autoports.nvidia_nvidia_nemotron_3_5_lightning_30b_a3b_nvfp4.tt.generator import NemotronGenerator
from models.autoports.nvidia_nvidia_nemotron_3_5_lightning_30b_a3b_nvfp4.tt.model import open_full_model_mesh

PLEN = 1048001  # 63 x 16384 chunks + 15809 non-aligned tail; +4 gen tokens < 1048576
mesh = open_full_model_mesh()
try:
    gen = NemotronGenerator(mesh, max_batch_size=1, max_seq_len=1048576)
    torch.manual_seed(7)
    prompt = torch.randint(10, 100000, (PLEN,)).tolist()
    t0 = time.time()
    out = gen.generate(prompt, 4, next_input=None, enable_trace=True, stop_on_eos=False)
    dt = time.time() - t0
    print(f"GEN_1M_DONE len={PLEN} tokens={out} prefill+4tok={dt:.0f}s", flush=True)
    assert all(0 <= t < gen.model.vocab for t in out)
    print("OK_1M", flush=True)
finally:
    ttnn.close_mesh_device(mesh)
