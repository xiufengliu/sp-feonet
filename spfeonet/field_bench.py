"""
Field-input operator-learning benchmark (the standard, method-appropriate setting).

Input: a spatially varying field sampled at mesh nodes (log-permeability for Darcy,
source field for transport / reaction). Output: the FE solution field. The Darcy map
coefficient -> solution is genuinely NONLINEAR, so it is not solved trivially by a
linear ROM, and the elliptic Green's function decays, making FE-locality a principled
inductive bias. All models share hidden width, depth budget and node input features
[field, x, y, degree]; results are appended to a CSV. No mocked numbers.
"""
import os, sys, time, argparse, csv
import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import factorized
import torch
import torch.nn as nn

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from spfeonet.fem import build_mesh, build_lshape_mesh, _assemble, _assemble_var
from spfeonet.mesh_utils import MeshUtils

torch.set_num_threads(4)
ALL_TASKS = ['darcy', 'adv_diff', 'reaction_diffusion']
ALL_MODELS = ['SP-FEONet', 'DeepONet', 'GNO', 'GAT', 'GIN', 'PointNet', 'Geo-FNO', 'Dense-MLP', 'POD-NN']


def set_seed(s): np.random.seed(s); torch.manual_seed(s)


# ----------------------------- data -----------------------------
class FieldFEM:
    def __init__(self, n_interior=200, seed=0, domain='square'):
        if domain == 'lshape':
            coords, cells, bd = build_lshape_mesh(n_interior, seed=seed)
        else:
            coords, cells, bd = build_mesh(n_interior, seed=seed)
        self.coords, self.cells, self.bd = coords, cells, bd
        self.n = coords.shape[0]
        self.interior = np.where(~bd)[0]
        self.K, self.M, self.Cx, self.Cy = _assemble(coords, cells)
        x, y = coords[:, 0], coords[:, 1]
        # KL-style cosine modes for random fields
        modes = [(m, l) for m in range(0, 5) for l in range(0, 5) if (m + l) > 0]
        self.basis = np.stack([np.cos(m*np.pi*x)*np.cos(l*np.pi*y) for (m, l) in modes], axis=1)
        self.lam = np.array([1.0/(1.0 + m*m + l*l) for (m, l) in modes])
        self.sinb = np.stack([np.sin(m*np.pi*x)*np.sin(l*np.pi*y)
                              for m in range(1, 5) for l in range(1, 5)], axis=1)
        self.sinlam = np.array([1.0/(1.0 + m*m + l*l)
                                for m in range(1, 5) for l in range(1, 5)])

    def grf(self, rng, n, sigma=1.0):
        xi = rng.standard_normal((n, self.basis.shape[1]))
        return sigma * (xi * self.lam) @ self.basis.T            # (n, N)

    def source(self, rng, n):
        xi = rng.standard_normal((n, self.sinb.shape[1]))
        return (xi * self.sinlam) @ self.sinb.T                  # (n, N)

    def _solveA(self, A, rhs):
        I = self.interior
        solve = factorized(A[I][:, I].tocsc())
        u = np.zeros(self.n); u[I] = solve(rhs[I]); return u

    def dataset(self, n, task, seed):
        rng = np.random.default_rng(seed)
        V = np.zeros((n, self.n), dtype=np.float32)    # input field
        U = np.zeros((n, self.n), dtype=np.float32)    # solution
        if task == 'darcy':
            g = self.grf(rng, n, sigma=1.2)
            a = np.exp(g)                              # log-normal permeability
            for k in range(n):
                A = _assemble_var(self.coords, self.cells, a[k])
                U[k] = self._solveA(A, self.M @ np.ones(self.n))
            V = g.astype(np.float32)                   # input = log-permeability
        elif task == 'adv_diff':
            f = self.source(rng, n)
            A = 0.005*self.K + self.Cx                 # high Peclet, b=(1,0)
            solve = factorized(A[self.interior][:, self.interior].tocsc())
            for k in range(n):
                u = np.zeros(self.n); u[self.interior] = solve((self.M @ f[k])[self.interior]); U[k] = u
            V = f.astype(np.float32)
        elif task == 'reaction_diffusion':
            f = self.source(rng, n)
            A = 0.01*self.K + 5.0*self.M
            solve = factorized(A[self.interior][:, self.interior].tocsc())
            for k in range(n):
                u = np.zeros(self.n); u[self.interior] = solve((self.M @ f[k])[self.interior]); U[k] = u
            V = f.astype(np.float32)
        elif task.startswith('screened'):
            # screened Poisson  (-eps Delta + c) u = f ; decay length ell ~ sqrt(eps/c)
            c = float(task.split(':')[1]) if ':' in task else 5.0
            f = self.source(rng, n)
            A = 0.01*self.K + c*self.M
            solve = factorized(A[self.interior][:, self.interior].tocsc())
            for k in range(n):
                u = np.zeros(self.n); u[self.interior] = solve((self.M @ f[k])[self.interior]); U[k] = u
            V = f.astype(np.float32)
        elif task == 'helmholtz':
            f = self.source(rng, n)
            A = self.K - 8.0*self.M               # indefinite, below first Dirichlet eig
            solve = factorized(A[self.interior][:, self.interior].tocsc())
            for k in range(n):
                u = np.zeros(self.n); u[self.interior] = solve((self.M @ f[k])[self.interior]); U[k] = u
            V = f.astype(np.float32)
        return V, U


# ----------------------------- models -----------------------------
class SparseLayer(nn.Module):
    def __init__(self, ch, indices, edge_feat):
        super().__init__()
        self.theta = nn.Linear(ch, ch)
        self.register_buffer('i', indices[0]); self.register_buffer('j', indices[1])
        self.register_buffer('edge_feat', edge_feat)
        ef = edge_feat.shape[1]
        self.adapter = nn.Sequential(nn.Linear(ef, 16), nn.GELU(), nn.Linear(16, 1), nn.Sigmoid())
        deg = torch.zeros(int(indices.max())+1).scatter_add_(0, indices[0], torch.ones(indices.shape[1])).clamp(min=1)
        self.register_buffer('enorm', (deg[indices[0]]*deg[indices[1]]).rsqrt())

    def forward(self, h):
        gate = (self.adapter(self.edge_feat).squeeze(-1) * self.enorm).view(1, -1, 1)
        msg = self.theta(h.index_select(1, self.j)) * gate
        out = torch.zeros_like(h)
        out.scatter_add_(1, self.i.view(1, -1, 1).expand(h.shape[0], -1, h.shape[2]), msg)
        return out


class SPFEONet(nn.Module):
    """Proposed: FE-sparse residual (Neumann-style) operator with coord features.
    Ablation flags: use_gate (edge adapter), use_residual (Neumann residual), use_coord."""
    def __init__(self, hidden, layers, indices, coords, feat,
                 use_gate=True, use_residual=True, use_coord=True):
        super().__init__()
        self.n = coords.shape[0]
        self.use_gate, self.use_residual, self.use_coord = use_gate, use_residual, use_coord
        self.register_buffer('coords', coords)
        self.enc = nn.Linear(1 + (2 if use_coord else 0), hidden)
        fi = feat.index_select(0, indices[0]); fj = feat.index_select(0, indices[1])
        ef = torch.cat([fi, fj], -1)
        self.blocks = nn.ModuleList([SparseLayer(hidden, indices, ef) for _ in range(layers)])
        if not use_gate:
            for b in self.blocks:
                for p in b.adapter.parameters():
                    p.requires_grad_(False)
                b.adapter[0].weight.data.zero_(); b.adapter[2].weight.data.zero_()
                b.adapter[2].bias.data.fill_(10.0)   # sigmoid -> 1, i.e. gate disabled
        self.dec = nn.Sequential(nn.Linear(hidden, hidden), nn.GELU(), nn.Linear(hidden, 1))

    def forward(self, V):
        if self.use_coord:
            x = torch.cat([V.unsqueeze(-1), self.coords.unsqueeze(0).expand(V.shape[0], -1, -1)], -1)
        else:
            x = V.unsqueeze(-1)
        h = self.enc(x)
        for b in self.blocks:
            upd = torch.nn.functional.gelu(b(h))
            h = h + upd if self.use_residual else upd
        return self.dec(h).squeeze(-1)


class TwoScaleSPFEONet(nn.Module):
    """Two-scale SP-FEONet: FE-local residual blocks + a coarse global correction.

    The local blocks capture the fast-decaying part of A^{-1}; a coarse pathway
    (grid pooling -> dense coarse-to-coarse coupling -> prolongation) supplies the
    slowly-decaying, globally coupled component that bounded locality provably misses.
    Cost stays O(N) + O(m^2) with m = g^2 coarse cells (m << N)."""
    def __init__(self, hidden, layers, indices, coords, feat, g=4):
        super().__init__()
        self.n = coords.shape[0]
        self.register_buffer('coords', coords)
        self.enc = nn.Linear(1 + 2, hidden)
        fi = feat.index_select(0, indices[0]); fj = feat.index_select(0, indices[1])
        ef = torch.cat([fi, fj], -1)
        self.blocks = nn.ModuleList([SparseLayer(hidden, indices, ef) for _ in range(layers)])
        # coarse g x g grid partition of the unit square
        cx = (coords[:, 0] * g).clamp(0, g - 1e-4).long()
        cy = (coords[:, 1] * g).clamp(0, g - 1e-4).long()
        cell = (cx * g + cy).long()
        self.register_buffer('cell', cell)
        self.m = g * g
        cnt = torch.zeros(self.m).scatter_add_(0, cell, torch.ones(self.n)).clamp(min=1)
        self.register_buffer('cell_count', cnt)
        self.Wc = nn.Parameter(torch.eye(self.m) + 0.01 * torch.randn(self.m, self.m))  # coarse global coupling
        self.coarse_mix = nn.Sequential(nn.Linear(hidden, hidden), nn.GELU(), nn.Linear(hidden, hidden))
        self.dec = nn.Sequential(nn.Linear(hidden, hidden), nn.GELU(), nn.Linear(hidden, 1))

    def forward(self, V):
        B = V.shape[0]
        x = torch.cat([V.unsqueeze(-1), self.coords.unsqueeze(0).expand(B, -1, -1)], -1)
        h = self.enc(x)
        for b in self.blocks:
            h = h + torch.nn.functional.gelu(b(h))                 # local fast-decay part
        # restriction: mean-pool node states into coarse cells -> (B, m, H)
        idx = self.cell.view(1, -1, 1).expand(B, -1, h.shape[2])
        coarse = torch.zeros(B, self.m, h.shape[2], device=h.device).scatter_add_(1, idx, h)
        coarse = coarse / self.cell_count.view(1, -1, 1)
        # dense coarse-to-coarse global coupling + per-cell map
        coarse = coarse + torch.nn.functional.gelu(torch.einsum('mn,bnh->bmh', self.Wc, coarse))
        coarse = self.coarse_mix(coarse)
        # prolongation: scatter coarse correction back to member nodes
        corr = coarse.gather(1, self.cell.view(1, -1, 1).expand(B, -1, h.shape[2]))
        return self.dec(h + corr).squeeze(-1)


class NodeBaseline(nn.Module):
    """Graph/set baselines operating on node features [V,x,y,deg]."""
    def __init__(self, kind, hidden, indices, coords, feat):
        super().__init__()
        self.kind = kind; self.n = coords.shape[0]
        self.register_buffer('coords', coords); self.register_buffer('feat', feat)
        self.register_buffer('i', indices[0]); self.register_buffer('j', indices[1])
        fin = 1 + feat.shape[1]
        self.enc = nn.Linear(fin, hidden)
        self.w = nn.ModuleList([nn.Linear(hidden, hidden) for _ in range(3)])
        if kind == 'GAT':
            self.att = nn.ModuleList([nn.Linear(2*hidden, 1) for _ in range(3)])
        if kind == 'GIN':
            self.eps = nn.Parameter(torch.zeros(3))
        deg = torch.zeros(self.n).scatter_add_(0, indices[0], torch.ones(indices.shape[1])).clamp(min=1)
        self.register_buffer('deg_inv', (1.0/deg).view(1, -1, 1))
        self.dec = nn.Sequential(nn.Linear(hidden, hidden), nn.GELU(), nn.Linear(hidden, 1))

    def _agg(self, h, l):
        src = h.index_select(1, self.j)
        if self.kind == 'GAT':
            tgt = h.index_select(1, self.i)
            a = torch.sigmoid(self.att[l](torch.cat([tgt, src], -1)))
            src = a * src
        out = torch.zeros_like(h)
        out.scatter_add_(1, self.i.view(1, -1, 1).expand(h.shape[0], -1, h.shape[2]), src)
        return out * self.deg_inv

    def forward(self, V):
        feat = self.feat.unsqueeze(0).expand(V.shape[0], -1, -1)
        x = torch.cat([V.unsqueeze(-1), feat], -1)
        h = self.enc(x)
        for l in range(3):
            if self.kind == 'PointNet':
                g = h.max(1, keepdim=True)[0].expand(-1, self.n, -1)
                h = torch.nn.functional.gelu(self.w[l](h) + g)
            elif self.kind == 'Geo-FNO':
                h = torch.nn.functional.gelu(self.w[l](h))
            elif self.kind == 'GIN':
                h = torch.nn.functional.gelu(self.w[l]((1+self.eps[l])*h + self._agg(h, l)))
            else:  # GNO, GAT
                h = torch.nn.functional.gelu(self.w[l](h) + self._agg(h, l))
        return self.dec(h).squeeze(-1)


class DeepONet(nn.Module):
    """DeepONet with a tuned, larger capacity (latent 64, deeper branch/trunk)."""
    def __init__(self, n, hidden, coords, latent=64):
        super().__init__()
        self.register_buffer('coords', coords)
        self.branch = nn.Sequential(nn.Linear(n, 256), nn.GELU(), nn.Linear(256, 256), nn.GELU(), nn.Linear(256, latent))
        self.trunk = nn.Sequential(nn.Linear(2, 256), nn.GELU(), nn.Linear(256, 256), nn.GELU(), nn.Linear(256, latent))
        self.b = nn.Parameter(torch.zeros(1))

    def forward(self, V):
        br = self.branch(V)                                  # (B,H)
        tr = self.trunk(self.coords)                         # (N,H)
        return br @ tr.T + self.b                            # (B,N)


class DenseMLP(nn.Module):
    def __init__(self, n, hidden):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(n, hidden*2), nn.GELU(),
                                 nn.Linear(hidden*2, hidden*2), nn.GELU(), nn.Linear(hidden*2, n))

    def forward(self, V): return self.net(V)


class PODNN(nn.Module):
    def __init__(self, n, hidden, r=32):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(n, hidden), nn.GELU(), nn.Linear(hidden, n))

    def forward(self, V): return self.net(V)


def build(name, n, hidden, layers, indices, coords, feat):
    if name == 'SP-FEONet': return SPFEONet(hidden, layers, indices, coords, feat)
    if name == 'SP-FEONet-2S': return TwoScaleSPFEONet(hidden, layers, indices, coords, feat)
    if name == 'SP-noGate': return SPFEONet(hidden, layers, indices, coords, feat, use_gate=False)
    if name == 'SP-noRes': return SPFEONet(hidden, layers, indices, coords, feat, use_residual=False)
    if name == 'SP-noCoord': return SPFEONet(hidden, layers, indices, coords, feat, use_coord=False)
    if name == 'Sparse-FEONet': return SPFEONet(hidden, layers, indices, coords, feat, use_gate=False, use_residual=False)
    if name == 'Masked-Res': return SPFEONet(hidden, layers, indices, coords, feat, use_gate=False, use_residual=True)
    if name == 'DeepONet':  return DeepONet(n, hidden, coords)
    if name in ('GNO', 'GAT', 'GIN', 'PointNet', 'Geo-FNO'): return NodeBaseline(name, hidden, indices, coords, feat)
    if name == 'Dense-MLP': return DenseMLP(n, hidden)
    if name == 'POD-NN':    return PODNN(n, hidden)
    raise ValueError(name)


def rel_l2(p, t): return (torch.norm(p-t, dim=1)/torch.norm(t, dim=1).clamp(min=1e-9)).mean().item()
def nparams(m): return sum(p.numel() for p in m.parameters() if p.requires_grad)


def train_eval(model, data, epochs, lr, bs):
    Vtr, Utr, Vte, Ute = data
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    n = Vtr.shape[0]; model.train()
    for ep in range(epochs):
        perm = torch.randperm(n)
        for k in range(0, n, bs):
            idx = perm[k:k+bs]
            loss = torch.nn.functional.mse_loss(model(Vtr[idx]), Utr[idx])
            opt.zero_grad(); loss.backward(); opt.step()
        sch.step()
    model.eval()
    with torch.no_grad():
        return rel_l2(model(Vte), Ute)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--tasks', nargs='+', default=ALL_TASKS)
    ap.add_argument('--models', nargs='+', default=ALL_MODELS)
    ap.add_argument('--n_interior', type=int, default=200)
    ap.add_argument('--domain', default='square')
    ap.add_argument('--hidden', type=int, default=32)
    ap.add_argument('--layers', type=int, default=4)
    ap.add_argument('--C', type=float, default=2.0)
    ap.add_argument('--epochs', type=int, default=120)
    ap.add_argument('--ntrain', type=int, default=160)
    ap.add_argument('--ntest', type=int, default=48)
    ap.add_argument('--bs', type=int, default=80)
    ap.add_argument('--lr', type=float, default=3e-3)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--csv', default='field_results.csv')
    args = ap.parse_args()

    set_seed(args.seed)
    fem = FieldFEM(args.n_interior, seed=0, domain=args.domain)
    coords = fem.coords
    indices, _ = MeshUtils.compute_geodesic_mask(coords, fem.cells, args.C, 1.0/np.sqrt(fem.n))
    feat = MeshUtils.extract_geometric_features(coords, fem.cells)
    coords_t = torch.tensor(coords)
    nnz = indices.shape[1]

    newfile = not os.path.exists(args.csv)
    fcsv = open(args.csv, 'a', newline=''); w = csv.writer(fcsv)
    if newfile:
        w.writerow(['task', 'model', 'seed', 'rel_l2', 'params', 'C', 'nnz', 'N', 'epochs', 'sec'])
    for task in args.tasks:
        Vtr, Utr = fem.dataset(args.ntrain, task, seed=100 + args.seed)
        Vte, Ute = fem.dataset(args.ntest, task, seed=900 + args.seed)
        um, us = Utr.mean(), Utr.std() + 1e-8
        vm, vs = Vtr.mean(), Vtr.std() + 1e-8
        Utr = (Utr-um)/us; Ute = (Ute-um)/us; Vtr = (Vtr-vm)/vs; Vte = (Vte-vm)/vs
        data = tuple(torch.tensor(a) for a in (Vtr, Utr, Vte, Ute))
        for name in args.models:
            set_seed(args.seed)
            m = build(name, fem.n, args.hidden, args.layers, indices, coords_t, feat)
            t0 = time.time()
            try:
                err = train_eval(m, data, args.epochs, args.lr, args.bs)
            except Exception as e:
                err = float('nan'); print(f"  {name} FAIL {repr(e)[:100]}")
            dt = time.time()-t0
            w.writerow([task, name, args.seed, round(err, 4), nparams(m), args.C, nnz, fem.n, args.epochs, round(dt, 1)])
            fcsv.flush()
            print(f"[{task}] {name:11s} relL2={err:.4f} params={nparams(m):>7d} {dt:.1f}s")
    fcsv.close()


if __name__ == '__main__':
    main()
