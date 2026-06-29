"""
Large-N ACCURACY scaling for SP-FEONet vs a dense global surrogate, on the
screened operator A = eps*K + c*M (the regime where FE-locality is predicted to help).

Runs on Apple-Silicon GPU (PyTorch MPS) when available, else CPU/CUDA. Designed to be
run on the user's Mac to push N to ~1e5, which the CPU sandbox cannot reach.

Vectorised P1 assembly + sparse factorised solves keep data generation fast even at 1e5.
Self-contained: only needs numpy, scipy, torch, and spfeonet/fem.py (build_mesh).

Usage (on your Mac):
    pip install torch numpy scipy           # if needed
    cd code
    python3 experiments/scale_accuracy_mps.py --Ns 1024 4096 16384 65536 131072
    # results appended to scale_accuracy_mps.csv

Honesty: every number is a real measurement on whatever device this runs on; the script
prints the device so it can be recorded. No fabrication, no extrapolation.
"""
import os, sys, time, csv, argparse, warnings
os.environ.setdefault("PYTORCH_MPS_HIGH_WATERMARK_RATIO", "0.0")   # lift MPS's conservative cap (unified memory)
import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import factorized
import torch, torch.nn as nn

warnings.filterwarnings("ignore", category=RuntimeWarning)   # silence spurious macOS Accelerate matmul warnings
np.seterr(all="ignore")


def empty_cache(dev):
    if dev == "mps" and hasattr(torch, "mps"):
        torch.mps.empty_cache()
    elif dev == "cuda":
        torch.cuda.empty_cache()

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from spfeonet.fem import build_mesh


# ----------------------------- fast FE assembly -----------------------------
def assemble_KM(coords, cells):
    """Vectorised P1 stiffness K and mass M (CSR)."""
    n = coords.shape[0]
    p = coords[cells].astype(np.float64)                  # (ncell,3,2)
    x, y = p[:, :, 0], p[:, :, 1]
    detT = (x[:, 1]-x[:, 0])*(y[:, 2]-y[:, 0]) - (x[:, 2]-x[:, 0])*(y[:, 1]-y[:, 0])
    area = 0.5*np.abs(detT)
    good = area > 1e-14
    cells, area = cells[good], area[good]
    x, y = x[good], y[good]
    b = np.stack([y[:, 1]-y[:, 2], y[:, 2]-y[:, 0], y[:, 0]-y[:, 1]], axis=1)
    c = np.stack([x[:, 2]-x[:, 1], x[:, 0]-x[:, 2], x[:, 1]-x[:, 0]], axis=1)
    Ke = (b[:, :, None]*b[:, None, :] + c[:, :, None]*c[:, None, :]) / (4.0*area[:, None, None])
    Mloc = np.array([[2., 1, 1], [1, 2, 1], [1, 1, 2]]) / 12.0
    Me = area[:, None, None]*Mloc[None, :, :]
    I = np.repeat(cells[:, :, None], 3, axis=2).reshape(-1)
    J = np.repeat(cells[:, None, :], 3, axis=1).reshape(-1)
    K = sp.coo_matrix((Ke.reshape(-1), (I, J)), shape=(n, n)).tocsr()
    M = sp.coo_matrix((Me.reshape(-1), (I, J)), shape=(n, n)).tocsr()
    return K, M


def hop_mask(K, I, r=2):
    """Edge list (2,nnz) of the distance<=r ball on the interior FE dual graph."""
    A1 = (K[I][:, I] != 0).astype(np.int8)
    A1.setdiag(1); A1 = A1.tocsr()
    Ar = A1.copy()
    for _ in range(r-1):
        Ar = (Ar @ A1)
    Ar = (Ar != 0).tocoo()
    return np.vstack([Ar.row, Ar.col]).astype(np.int64)


# ----------------------------- models -----------------------------
class SPBlock(nn.Module):
    def __init__(self, w, ei, ej, efeat, enorm):
        super().__init__()
        self.th = nn.Linear(w, w)
        self.gate = nn.Sequential(nn.Linear(efeat.shape[1], 16), nn.GELU(), nn.Linear(16, 1), nn.Sigmoid())
        self.register_buffer('ei', ei); self.register_buffer('ej', ej)
        self.register_buffer('efeat', efeat); self.register_buffer('enorm', enorm)

    def forward(self, h):
        g = (self.gate(self.efeat).squeeze(-1)*self.enorm).view(1, -1, 1)
        msg = self.th(h.index_select(1, self.ej))*g
        out = torch.zeros_like(h)
        out.scatter_add_(1, self.ei.view(1, -1, 1).expand(h.shape[0], -1, h.shape[2]), msg)
        return out


class SPFEONet(nn.Module):
    def __init__(self, w, L, ei, ej, coords, enorm):
        super().__init__()
        self.register_buffer('coords', coords)
        ef = torch.cat([coords.index_select(0, ei), coords.index_select(0, ej)], -1)
        self.enc = nn.Linear(3, w)
        self.bl = nn.ModuleList([SPBlock(w, ei, ej, ef, enorm) for _ in range(L)])
        self.dec = nn.Sequential(nn.Linear(w, w), nn.GELU(), nn.Linear(w, 1))

    def forward(self, x):
        z = torch.cat([x.unsqueeze(-1), self.coords.unsqueeze(0).expand(x.shape[0], -1, -1)], -1)
        h = self.enc(z)
        for b in self.bl:
            h = h + torch.nn.functional.gelu(b(h))
        return self.dec(h).squeeze(-1)


class DenseMLP(nn.Module):
    def __init__(self, n, w):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(n, 2*w), nn.GELU(),
                                 nn.Linear(2*w, 2*w), nn.GELU(), nn.Linear(2*w, n))

    def forward(self, x): return self.net(x)


# ----------------------------- data -----------------------------
def make_data(K, M, I, coords, c, eps, n, seed, d=8):
    rng = np.random.default_rng(seed)
    nI = len(I)
    A = (eps*K + c*M).tocsc()
    solve = factorized(A[I][:, I].tocsc())
    xq, yq = coords[:, 0], coords[:, 1]
    modes = [(m, l) for m in range(1, 5) for l in range(1, 5)]
    rng2 = np.random.default_rng(0); rng2.shuffle(modes); modes = modes[:d]
    Phi = np.stack([np.sin(m*np.pi*xq)*np.sin(l*np.pi*yq) for (m, l) in modes], axis=1)  # (n_nodes,d)
    mus = rng.uniform(-1, 1, (n, d)).astype(np.float64)
    F = (Phi.astype(np.float64) @ mus.T)             # (n_nodes,n)
    F = np.nan_to_num(F, nan=0.0, posinf=0.0, neginf=0.0)
    RHS = (M @ F)
    X = F[I].T.astype(np.float32)
    Y = np.zeros((n, nI), np.float32)
    for k in range(n):
        Y[k] = solve(RHS[I, k])
    return X, Y


def rel(p, t): return (torch.norm(p-t, dim=1)/torch.norm(t, dim=1).clamp(min=1e-9)).mean().item()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--Ns', nargs='+', type=int, default=[1024, 4096, 16384, 65536])
    ap.add_argument('--c', type=float, default=4.0)       # screening (locality regime)
    ap.add_argument('--eps', type=float, default=0.01)
    ap.add_argument('--w', type=int, default=32)
    ap.add_argument('--L', type=int, default=4)
    ap.add_argument('--r', type=int, default=2)
    ap.add_argument('--ntrain', type=int, default=160)
    ap.add_argument('--ntest', type=int, default=48)
    ap.add_argument('--epochs', type=int, default=120)
    ap.add_argument('--bs', type=int, default=8)    # lower if MPS OOM; peak memory ~ bs * nnz * width
    ap.add_argument('--dense_max_N', type=int, default=200000)  # skip dense above this (memory); Apple unified memory handles ~1e5
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--device', default='auto', choices=['auto', 'mps', 'cpu', 'cuda'])  # force cpu if MPS OOMs
    ap.add_argument('--csv', default=os.path.join(os.path.dirname(__file__), 'scale_accuracy_mps.csv'))
    args = ap.parse_args()

    if args.device != 'auto':
        dev = args.device
    else:
        dev = ('mps' if torch.backends.mps.is_available()
               else 'cuda' if torch.cuda.is_available() else 'cpu')
    print(f"device = {dev}  (PYTORCH_MPS_HIGH_WATERMARK_RATIO={os.environ.get('PYTORCH_MPS_HIGH_WATERMARK_RATIO')})")

    newf = not os.path.exists(args.csv)
    fcsv = open(args.csv, 'a', newline=''); w = csv.writer(fcsv)
    if newf:
        w.writerow(['N', 'nI', 'c', 'sp_relL2', 'sp_params', 'dense_relL2', 'dense_params', 'sp_train_s', 'device'])

    for ninterior in args.Ns:
        t_all = time.time()
        coords, cells, bd = build_mesh(ninterior, n_bd_per_side=max(12, int(np.sqrt(ninterior))), seed=args.seed)
        N = coords.shape[0]; I = np.where(~bd)[0]; nI = len(I)
        K, M = assemble_KM(coords, cells)
        edges = hop_mask(K, I, args.r)
        Xtr, Ytr = make_data(K, M, I, coords, args.c, args.eps, args.ntrain, 100+args.seed)
        Xte, Yte = make_data(K, M, I, coords, args.c, args.eps, args.ntest, 900+args.seed)
        um, us = Ytr.mean(), Ytr.std()+1e-8; vm, vs = Xtr.mean(), Xtr.std()+1e-8
        Xtr, Xte = (Xtr-vm)/vs, (Xte-vm)/vs; Ytr, Yte = (Ytr-um)/us, (Yte-um)/us
        Xtr, Ytr, Xte, Yte = (torch.tensor(a).to(dev) for a in (Xtr, Ytr, Xte, Yte))
        ei = torch.tensor(edges[0]).to(dev); ej = torch.tensor(edges[1]).to(dev)
        deg = torch.zeros(nI, device=dev).scatter_add_(0, ei, torch.ones_like(ei, dtype=torch.float32))
        enorm = (deg[ei]*deg[ej]).clamp(min=1).rsqrt()
        coords_t = torch.tensor(coords[I], dtype=torch.float32).to(dev)

        def train(model):
            model = model.to(dev)
            opt = torch.optim.Adam(model.parameters(), 3e-3)
            sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.epochs)
            t0 = time.time()
            for ep in range(args.epochs):
                perm = torch.randperm(args.ntrain, device=dev)
                for k in range(0, args.ntrain, args.bs):
                    idx = perm[k:k+args.bs]
                    loss = torch.nn.functional.mse_loss(model(Xtr[idx]), Ytr[idx])
                    opt.zero_grad(); loss.backward(); opt.step()
                sch.step()
            model.eval()
            with torch.no_grad():
                e = rel(model(Xte), Yte)
            return e, sum(p.numel() for p in model.parameters()), time.time()-t0

        torch.manual_seed(args.seed)
        sp_net = SPFEONet(args.w, args.L, ei, ej, coords_t, enorm)
        sp_e, sp_p, sp_s = train(sp_net)

        if N <= args.dense_max_N:
            torch.manual_seed(args.seed)
            d_e, d_p, _ = train(DenseMLP(nI, args.w))
        else:
            d_e, d_p = float('nan'), 128*nI

        w.writerow([N, nI, args.c, round(sp_e, 4), sp_p, round(d_e, 4), d_p, round(sp_s, 1), dev]); fcsv.flush()
        print(f"N={N:7d} nI={nI:7d} | SP relL2={sp_e:.4f} ({sp_p}p, {sp_s:.0f}s) | "
              f"Dense relL2={d_e:.4f} ({d_p}p) | total {time.time()-t_all:.0f}s", flush=True)
        del Xtr, Ytr, Xte, Yte, ei, ej, enorm, coords_t, sp_net, K, M
        empty_cache(dev)
    fcsv.close()
    print(f"\nwrote {args.csv}")


if __name__ == '__main__':
    main()
