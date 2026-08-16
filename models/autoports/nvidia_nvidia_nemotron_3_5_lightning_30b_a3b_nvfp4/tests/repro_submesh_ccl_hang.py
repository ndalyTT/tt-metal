import sys

import torch

import ttnn

sys.path.insert(0, ".")
from models.demos.gpt_oss.tt.ccl import CCLManager

case = sys.argv[1]
ttnn.set_fabric_config(ttnn.FabricConfig.FABRIC_1D_RING)
mesh = ttnn.open_mesh_device(ttnn.MeshShape(1, 4), trace_region_size=0)
ccl = CCLManager(mesh, num_links=1, topology=ttnn.Topology.Ring)


def rs_ag(x, links):
    s = ttnn.experimental.reduce_scatter_minimal_async(
        x,
        dim=3,
        multi_device_global_semaphore=ccl.get_rs_ping_pong_semaphore(),
        num_links=links,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
        topology=ttnn.Topology.Ring,
        cluster_axis=1,
        barrier_semaphore=ccl.get_barrier_semaphore(),
    )
    return ttnn.experimental.all_gather_async(
        s,
        dim=3,
        cluster_axis=1,
        mesh_device=mesh,
        topology=ttnn.Topology.Ring,
        multi_device_global_semaphore=ccl.get_ag_ping_pong_semaphore(),
        num_links=links,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
        barrier_semaphore=ccl.get_barrier_semaphore(),
    )


def make(rows):
    t = torch.randn(4, 1, rows, 2688)
    x = ttnn.from_torch(
        t, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=mesh, mesh_mapper=ttnn.ShardTensorToMesh(mesh, dim=0)
    )
    return t, x


torch.manual_seed(0)
if case == "sub":
    # H2: interleave a submesh single-device op between mesh CCLs
    sub = mesh.create_submesh(ttnn.MeshShape(1, 1))
    t, x = make(352)
    a = ttnn.from_torch(torch.randn(1, 1, 32, 2688), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=sub)
    b = ttnn.matmul(
        a,
        ttnn.from_torch(torch.randn(1, 1, 2688, 128), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=sub),
        compute_kernel_config=None,
    )
    _ = ttnn.to_torch(b)
    out = rs_ag(x, 2)
    got = ttnn.to_torch(out, mesh_composer=ttnn.ConcatMeshToTensor(mesh, dim=0)).float()
    err = (got[0].reshape(1, 352, 2688) - t.sum(0)).abs().max().item()
    print("CASE sub OK err", err, flush=True)
else:
    rows, links = int(case.split(":")[0]), int(case.split(":")[1])
    t, x = make(rows)
    out = rs_ag(x, links)
    got = ttnn.to_torch(out, mesh_composer=ttnn.ConcatMeshToTensor(mesh, dim=0)).float()
    err = (got[0].reshape(1, rows, 2688) - t.sum(0)).abs().max().item()
    print(f"CASE {case} OK err {err}", flush=True)
ttnn.close_mesh_device(mesh)
