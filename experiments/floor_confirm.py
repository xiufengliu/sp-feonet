import os, sys, csv, time, numpy as np, numpy.linalg as la
import scipy.sparse as sp
from scipy.sparse.csgraph import shortest_path
import torch, torch.nn as nn
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from spfeonet.fem import build_mesh, FEMTasks
torch.manual_seed(0); np.random.seed(0)

coords, cells, bd = build_mesh(300, n_bd_per_side=14, seed=0)
fem = FEMTasks(coords, cells, bd, d_param=8, eps=0.01)
I = fem.interior; nI = len(I)
Dh = shortest_path(sp.csr_matrix((fem.K[I][:, I] != 0).astype(int)), method='D', unweighted=True)
MII = fem.M[I][:, I].toarray()
Xc = torch.tensor(coords[I], dtype=torch.float32)
# 1-hop edge list (D<=1, includes self)
ii, jj = np.where(Dh <= 1)
ii_t = torch.tensor(ii); jj_t = torch.tensor(jj)
deg = np.bincount(ii, minlength=nI).astype(np.float32)
enorm = torch.tensor((1.0/np.sqrt(deg[ii]*deg[jj])).astype(np.float32))
efeat = torch.cat([Xc[ii_t], Xc[jj_t]], -1)   # edge features

def make_data(A, n, seed):
    rng = np.random.default_rng(seed)
    AII = A[I][:, I].tocsc()
    from scipy.sparse.linalg import factorized
    solve = factorized(AII)
    mus = rng.uniform(-1, 1, (n, fem.d)).astype(np.float32)
    F = (fem.Phi @ mus.T)              # (nodes, n)
    RHS = (fem.M @ F)
    Xin = F[I].T.astype(np.float32)    # (n, nI) nodal source on interior
    Y = np.zeros((n, nI), np.float32)
    for k in range(n): Y[k] = solve(RHS[I, k])
    return Xin, Y, AII

class Block(nn.Module):
    def __init__(s, h):
        super().__init__(); s.th = nn.Linear(h, h)
        s.gate = nn.Sequential(nn.Linear(4, 16), nn.GELU(), nn.Linear(16, 1), nn.Sigmoid())
    def forward(s, h):
        g = (s.gate(efeat).squeeze(-1)*enorm).view(1, -1, 1)
        msg = s.th(h.index_select(1, jj_t))*g
        out = torch.zeros_like(h)
        out.scatter_add_(1, ii_t.view(1, -1, 1).expand(h.shape[0], -1, h.shape[2]), msg)
        return out

class Net(nn.Module):
    def __init__(s, h, L):
        super().__init__(); s.enc = nn.Linear(3, h)
        s.bl = nn.ModuleList([Block(h) for _ in range(L)])
        s.dec = nn.Sequential(nn.Linear(h, h), nn.GELU(), nn.Linear(h, 1))
    def forward(s, x):
        z = torch.cat([x.unsqueeze(-1), Xc.unsqueeze(0).expand(x.shape[0], -1, -1)], -1)
        h = s.enc(z)
        for b in s.bl: h = h + torch.nn.functional.gelu(b(h))
        return s.dec(h).squeeze(-1)

def floor(AII, R):
    G = la.solve(AII.toarray(), MII)
    Gt = G.copy(); Gt[Dh > R] = 0.0
    return la.norm(G-Gt)/la.norm(G)

def rel(p, t): return (torch.norm(p-t, dim=1)/torch.norm(t, dim=1).clamp(min=1e-9)).mean().item()

_ALL = {'screened_c16': fem.screened_system(16.0), 'screened_c1': fem.screened_system(1.0),
        'screened_c4': fem.screened_system(4.0), 'advdiff_pe20': fem.advdiff_system(20.0),
        'poisson': fem.K}
_key = sys.argv[1]; fams = {_key: _ALL[_key]}
rows=[]
print(f"{'family':13s} {'R=L':>3s} {'floor':>7s} {'achieved':>8s}")
for fname, A in fams.items():
    Xtr, Ytr, AII = make_data(A, 160, 100)
    Xte, Yte, _   = make_data(A, 48, 900)
    um, us = Ytr.mean(), Ytr.std()+1e-8; vm, vs = Xtr.mean(), Xtr.std()+1e-8
    Xtr_=(Xtr-vm)/vs; Xte_=(Xte-vm)/vs; Ytr_=(Ytr-um)/us; Yte_=(Yte-um)/us
    Xtr_t,Ytr_t,Xte_t,Yte_t = (torch.tensor(a) for a in (Xtr_,Ytr_,Xte_,Yte_))
    for L in (2, 4, 6):
        torch.manual_seed(0)
        net = Net(32, L); opt = torch.optim.Adam(net.parameters(), 3e-3)
        sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, 60)
        for ep in range(60):
            perm = torch.randperm(160)
            for k in range(0, 160, 80):
                idx = perm[k:k+80]
                loss = torch.nn.functional.mse_loss(net(Xtr_t[idx]), Ytr_t[idx])
                opt.zero_grad(); loss.backward(); opt.step()
            sch.step()
        net.eval()
        with torch.no_grad(): ach = rel(net(Xte_t), Yte_t)
        fl = floor(AII, L)
        rows.append([fname, L, round(fl,4), round(ach,4)])
        print(f"{fname:13s} {L:3d} {fl:7.4f} {ach:8.4f}", flush=True)
_new = not os.path.exists('floor_confirm.csv')
with open('floor_confirm.csv','a',newline='') as f:
    w=csv.writer(f)
    if _new: w.writerow(['family','R','floor_tau','achieved_relL2'])
    w.writerows(rows)
print('appended', _key, flush=True)
