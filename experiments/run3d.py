"""3D proof-of-concept: screened problem on a tetrahedral P1 mesh in the unit cube.
Confirms the regime conclusion (SP-FEONet competitive at a fraction of the params) is
not specific to 2D. Self-contained: 3D mesh, P1 assembly, dataset, three models."""
import os, sys, time, csv
import numpy as np
import scipy.sparse as ssp
from scipy.spatial import Delaunay
from scipy.sparse.linalg import factorized
import torch, torch.nn as nn
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from spfeonet.field_bench import SparseLayer
from spfeonet.mesh_utils import MeshUtils
torch.set_num_threads(4)


def build_cube_mesh(n_interior=260, g=5, seed=0):
    rng = np.random.default_rng(seed)
    t = np.linspace(0, 1, g)
    faces = []
    for a in t:
        for b in t:
            faces += [[0, a, b], [1, a, b], [a, 0, b], [a, 1, b], [a, b, 0], [a, b, 1]]
    bd = np.unique(np.array(faces), axis=0)
    n_bd = bd.shape[0]
    interior = rng.random((n_interior, 3)) * 0.9 + 0.05
    coords = np.vstack([bd, interior])
    tri = Delaunay(coords)
    boundary = np.zeros(coords.shape[0], dtype=bool)
    boundary[:n_bd] = True
    eps = 1e-9
    for d in range(3):
        boundary |= (np.abs(coords[:, d]) < eps) | (np.abs(coords[:, d]-1) < eps)
    return coords.astype(np.float32), tri.simplices, boundary


def assemble3d(coords, cells):
    n = coords.shape[0]
    K = ssp.dok_matrix((n, n)); M = ssp.dok_matrix((n, n))
    Mloc = (np.ones((4, 4)) + np.eye(4)) / 20.0
    for c in cells:
        p = coords[c]
        T = np.column_stack([np.ones(4), p])              # 4x4
        det = np.linalg.det(T)
        V = abs(det) / 6.0
        if V < 1e-12:
            continue
        Tinv = np.linalg.inv(T)
        grad = Tinv[1:4, :]                                # 3x4, columns = grad phi_i
        for i in range(4):
            for j in range(4):
                K[c[i], c[j]] += V * (grad[:, i] @ grad[:, j])
                M[c[i], c[j]] += Mloc[i, j] * (6*V)
    return K.tocsr(), M.tocsr()


class SP3D(nn.Module):
    def __init__(self, hidden, layers, indices, coords, feat):
        super().__init__()
        self.register_buffer('coords', coords)
        self.enc = nn.Linear(1 + 3, hidden)
        fi = feat.index_select(0, indices[0]); fj = feat.index_select(0, indices[1])
        ef = torch.cat([fi, fj], -1)
        self.blocks = nn.ModuleList([SparseLayer(hidden, indices, ef) for _ in range(layers)])
        self.dec = nn.Sequential(nn.Linear(hidden, hidden), nn.GELU(), nn.Linear(hidden, 1))

    def forward(self, V):
        x = torch.cat([V.unsqueeze(-1), self.coords.unsqueeze(0).expand(V.shape[0], -1, -1)], -1)
        h = self.enc(x)
        for b in self.blocks:
            h = h + torch.nn.functional.gelu(b(h))
        return self.dec(h).squeeze(-1)


class GNO3D(nn.Module):
    def __init__(self, hidden, indices, coords, feat):
        super().__init__()
        self.register_buffer('coords', coords); self.register_buffer('feat', feat)
        self.register_buffer('i', indices[0]); self.register_buffer('j', indices[1])
        self.enc = nn.Linear(1 + feat.shape[1], hidden)
        self.w = nn.ModuleList([nn.Linear(hidden, hidden) for _ in range(3)])
        deg = torch.zeros(coords.shape[0]).scatter_add_(0, indices[0], torch.ones(indices.shape[1])).clamp(min=1)
        self.register_buffer('dinv', (1.0/deg).view(1, -1, 1))
        self.dec = nn.Sequential(nn.Linear(hidden, hidden), nn.GELU(), nn.Linear(hidden, 1))

    def forward(self, V):
        feat = self.feat.unsqueeze(0).expand(V.shape[0], -1, -1)
        h = self.enc(torch.cat([V.unsqueeze(-1), feat], -1))
        for l in range(3):
            src = h.index_select(1, self.j); out = torch.zeros_like(h)
            out.scatter_add_(1, self.i.view(1, -1, 1).expand(h.shape[0], -1, h.shape[2]), src)
            h = torch.nn.functional.gelu(self.w[l](h) + out*self.dinv)
        return self.dec(h).squeeze(-1)


class Dense3D(nn.Module):
    def __init__(self, n, hidden):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(n, hidden*2), nn.GELU(), nn.Linear(hidden*2, hidden*2), nn.GELU(), nn.Linear(hidden*2, n))
    def forward(self, V): return self.net(V)


def main():
    coords, cells, bd = build_cube_mesh(260, seed=0)
    n = coords.shape[0]; I = np.where(~bd)[0]
    K, M = assemble3d(coords, cells)
    A = (0.01*K + 5.0*M)                                   # screened, c=5
    solve = factorized(A[I][:, I].tocsc())
    print(f"3D mesh: nodes={n} tets={cells.shape[0]} boundary={bd.sum()} interior={len(I)}")
    # source basis (sine, vanishing on cube boundary)
    x, y, z = coords[:, 0], coords[:, 1], coords[:, 2]
    basis = np.stack([np.sin(a*np.pi*x)*np.sin(b*np.pi*y)*np.sin(cc*np.pi*z)
                      for a in range(1, 3) for b in range(1, 3) for cc in range(1, 3)], 1)
    lam = np.array([1.0/(a*a+b*b+cc*cc) for a in range(1, 3) for b in range(1, 3) for cc in range(1, 3)])

    def dataset(ns, seed):
        rng = np.random.default_rng(seed)
        xi = rng.standard_normal((ns, basis.shape[1])); f = (xi*lam) @ basis.T
        U = np.zeros((ns, n))
        for k in range(ns):
            u = np.zeros(n); u[I] = solve((M @ f[k])[I]); U[k] = u
        return f.astype(np.float32), U.astype(np.float32)

    Vtr, Utr = dataset(100, 100); Vte, Ute = dataset(32, 900)
    um, us = Utr.mean(), Utr.std()+1e-8; vm, vs = Vtr.mean(), Vtr.std()+1e-8
    Vtr = (Vtr-vm)/vs; Vte = (Vte-vm)/vs; Utr = (Utr-um)/us; Ute = (Ute-um)/us
    Vtr, Utr, Vte, Ute = (torch.tensor(a) for a in (Vtr, Utr, Vte, Ute))
    h = 1.0/np.cbrt(n)
    idx, _ = MeshUtils.compute_geodesic_mask(coords, cells, 1.5, h)
    feat = MeshUtils.extract_geometric_features(coords, cells)
    coords_t = torch.tensor(coords)
    print(f"mask nnz={idx.shape[1]} ({100*idx.shape[1]/n**2:.1f}% dense)")

    def run(name, m, epochs=80):
        opt = torch.optim.Adam(m.parameters(), lr=3e-3)
        sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
        for ep in range(epochs):
            perm = torch.randperm(Vtr.shape[0])
            for k in range(0, Vtr.shape[0], 48):
                b = perm[k:k+48]
                loss = torch.nn.functional.mse_loss(m(Vtr[b]), Utr[b])
                opt.zero_grad(); loss.backward(); opt.step()
            sch.step()
        m.eval()
        with torch.no_grad():
            e = (torch.norm(m(Vte)-Ute, dim=1)/torch.norm(Ute, dim=1).clamp(min=1e-9)).mean().item()
        return e, sum(p.numel() for p in m.parameters())

    builders = {'SP-FEONet': lambda: SP3D(32, 4, idx, coords_t, feat),
                'GNO': lambda: GNO3D(32, idx, coords_t, feat),
                'Dense-MLP': lambda: Dense3D(n, 32)}
    want = sys.argv[1:] if len(sys.argv) > 1 else list(builders)
    out = os.path.join(os.path.dirname(__file__), 'run3d.csv')
    newfile = not os.path.exists(out)
    f = open(out, 'a', newline=''); w = csv.writer(f)
    if newfile: w.writerow(['model', 'rel_l2', 'params', 'N', 'nnz'])
    for name in want:
        torch.manual_seed(0); np.random.seed(0)
        t0 = time.time(); e, p = run(name, builders[name](), epochs=50)
        print(f"  {name:11s} relL2={e:.4f} params={p} ({time.time()-t0:.0f}s)")
        w.writerow([name, round(e, 4), p, n, idx.shape[1]]); f.flush()
    f.close()


if __name__ == '__main__':
    main()
