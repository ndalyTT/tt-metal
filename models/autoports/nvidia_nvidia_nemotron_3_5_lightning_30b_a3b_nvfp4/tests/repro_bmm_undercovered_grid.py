import sys

import torch

sys.path.insert(0, ".")
import ttnn
from models.autoports.nvidia_nvidia_nemotron_3_5_lightning_30b_a3b_nvfp4.tt.optimized_decoder import _bmm_cfg
from models.common.utility_functions import comp_pcc

shape = sys.argv[1]  # mesh|single
if shape == "mesh":
    ttnn.set_fabric_config(ttnn.FabricConfig.FABRIC_1D_RING)
    mesh = ttnn.open_mesh_device(ttnn.MeshShape(1, 4), trace_region_size=0)
else:
    mesh = ttnn.open_mesh_device(ttnn.MeshShape(1, 1), trace_region_size=0)


def run(bc, h, m, k, n):
    torch.manual_seed(2)
    a = torch.randn(bc, h, m, k) * 0.3
    b = torch.randn(bc, h, k, n) * 0.3
    kwm = {"mesh_mapper": ttnn.ReplicateTensorToMesh(mesh)} if shape == "mesh" else {}
    at = ttnn.from_torch(a, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=mesh, **kwm)
    bt = ttnn.from_torch(b, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=mesh, **kwm)
    pc = _bmm_cfg(mesh, bc * h, m, k, n)
    kw = {"program_config": pc} if pc.per_core_M <= 64 else {}
    ck = ttnn.init_device_compute_kernel_config(
        mesh.arch(),
        math_fidelity=ttnn.MathFidelity.HiFi2,
        math_approx_mode=False,
        fp32_dest_acc_en=False,
        packer_l1_acc=True,
    )
    out = ttnn.matmul(at, bt, compute_kernel_config=ck, dtype=ttnn.bfloat16, **kw)
    got = ttnn.to_torch(ttnn.get_device_tensors(out)[0]).float() if shape == "mesh" else ttnn.to_torch(out).float()
    ref = a @ b
    _, pcc = comp_pcc(ref, got, 0.9)
    print(
        f"[{shape}] bc={bc} h={h} grid={pc.compute_with_storage_grid_size} pcM={pc.per_core_M}: pcc={pcc}", flush=True
    )


run(3, 64, 128, 128, 128)
run(3, 16, 128, 128, 128)
ttnn.close_mesh_device(mesh)
