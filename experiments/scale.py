"""Measure real inference latency and parameter scaling of SP-FEONet vs mesh size N.
Honest: reports exactly what is measured on this CPU; no extrapolated claims."""
import os, sys, time, csv, argparse
import numpy as np
import torch
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from spfeonet.fem import build_mesh, _assemble
from spfeonet.field_bench import SPFEONet, DenseMLP
from spfeonet.mesh_utils import MeshUtils
torch.set_num_threads(4)

ap = argparse.ArgumentParser()
ap.add_argument('--Ns', nargs='+', type=int, default=[256, 512, 1024, 2048])
ap.add_argument('--csv', default='scale.csv')
args = ap.parse_args()

newfile = not os.path.exists(args.csv)
f = open(args.csv, 'a', newline=''); w = csv.writer(f)
if newfile:
    w.writerow(['N', 'nnz', 'sp_params', 'sp_ms', 'dense_params', 'dense_ms', 'nnz_per_node'])

for ninterior in args.Ns:
    coords, cells, bd = build_mesh(ninterior, n_bd_per_side=max(12, int(np.sqrt(ninterior))), seed=0)
    N = coords.shape[0]
    h = 1.0 / np.sqrt(N)
    indices, _ = MeshUtils.compute_geodesic_mask(coords, cells, 2.0, h)
    feat = MeshUtils.extract_geometric_features(coords, cells)
    coords_t = torch.tensor(coords)
    nnz = indices.shape[1]
    sp = SPFEONet(32, 4, indices, coords_t, feat).eval()   # match main experiments (L=4)
    V = torch.randn(1, N)
    with torch.no_grad():
        for _ in range(3):
            sp(V)                                   # warmup
        t0 = time.time()
        for _ in range(10):
            sp(V)
        sp_ms = (time.time() - t0) / 10 * 1000
    sp_p = sum(p.numel() for p in sp.parameters())
    # dense O(N^2) reference operator
    dense = DenseMLP(N, 32).eval()
    with torch.no_grad():
        for _ in range(2):
            dense(V)
        t0 = time.time()
        for _ in range(10):
            dense(V)
        dense_ms = (time.time() - t0) / 10 * 1000
    dense_p = sum(p.numel() for p in dense.parameters())
    w.writerow([N, nnz, sp_p, round(sp_ms, 3), dense_p, round(dense_ms, 3), round(nnz / N, 2)])
    f.flush()
    print(f"N={N:6d} nnz={nnz:8d} nnz/node={nnz/N:5.1f} | SP {sp_p:7d}p {sp_ms:7.2f}ms | Dense {dense_p:9d}p {dense_ms:7.2f}ms")
f.close()
