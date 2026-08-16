import sys

import torch

sys.path.insert(0, ".")
import ttnn
from models.demos.gpt_oss.tt.ccl import CCLManager

mode = sys.argv[1]  # rsag | ag | rs
links = int(sys.argv[2])
barrier = sys.argv[3] == "1"
reset = sys.argv[4] == "1"
ttnn.set_fabric_config(ttnn.FabricConfig.FABRIC_1D_RING)
mesh = ttnn.open_mesh_device(ttnn.MeshShape(1, 4), trace_region_size=0)
ccl = CCLManager(mesh, num_links=links, topology=ttnn.Topology.Ring)

torch.manual_seed(0)
t = torch.randn(4, 1, 64, 2688)
x = ttnn.from_torch(
    t, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=mesh, mesh_mapper=ttnn.ShardTensorToMesh(mesh, dim=0)
)
want_sum = t.sum(0)


def rs(x):
    return ttnn.experimental.reduce_scatter_minimal_async(
        x,
        dim=3,
        multi_device_global_semaphore=ccl.get_rs_ping_pong_semaphore(),
        num_links=links,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
        topology=ttnn.Topology.Ring,
        cluster_axis=1,
        barrier_semaphore=ccl.get_barrier_semaphore() if barrier else None,
    )


def ag(x, dim):
    return ttnn.experimental.all_gather_async(
        x,
        dim=dim,
        cluster_axis=1,
        mesh_device=mesh,
        topology=ttnn.Topology.Ring,
        multi_device_global_semaphore=ccl.get_ag_ping_pong_semaphore(),
        num_links=links,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
        barrier_semaphore=ccl.get_barrier_semaphore() if barrier else None,
    )


for it in range(4):
    if mode == "rsag":
        out = ag(rs(x), 3)
        want = want_sum
    elif mode == "rs":
        out = rs(x)
        want = None  # per-device slice of sum
    else:
        out = ag(x, 0)
        want = None
    parts = [ttnn.to_torch(tt).float() for tt in ttnn.get_device_tensors(out)]
    if mode == "rsag":
        errs = [(p.reshape(1, 64, 2688) - want).abs().max().item() for p in parts]
    elif mode == "rs":
        errs = [
            (parts[d].reshape(1, 64, 672) - want_sum[:, :, d * 672 : (d + 1) * 672]).abs().max().item()
            for d in range(4)
        ]
    else:
        errs = [(p.reshape(4, 1, 64, 2688) - t).abs().max().item() for p in parts]
    print(f"iter {it}: maxerr per dev {['%.3f'%e for e in errs]}", flush=True)
    if reset:
        ccl.reset_global_semaphores()
ttnn.close_mesh_device(mesh)
