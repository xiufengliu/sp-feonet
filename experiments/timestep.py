"""Learned implicit time-stepping for the heat equation.

Backward Euler for u_t = eps*div(grad u) gives, at each step,
   (M + dt*eps*K) u^{n+1} = M u^n,
i.e. a screened system with effective reaction c_eff = 1/(dt*eps) >> 1, so each step is
exactly the fast-decay regime SP-FEONet is built for. We learn the one-step map u^n -> u^{n+1}
and roll it out, comparing trajectory error against the true implicit solver and baselines.
"""
import os, sys, time, csv
import numpy as np
import scipy.sparse as ssp
from scipy.sparse.linalg import factorized
import torch
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from spfeonet.fem import build_mesh, _assemble
from spfeonet.field_bench import build as build_model
from spfeonet.mesh_utils import MeshUtils

torch.set_num_threads(4)
np.random.seed(0); torch.manual_seed(0)

EPS, DT, T = 0.1, 0.02, 20
coords, cells, bd = build_mesh(200, seed=0)
K, M, Cx, Cy = _assemble(coords, cells)
N = coords.shape[0]; Iint = np.where(~bd)[0]
S = (M + DT * EPS * K).tocsc()
SII = S[np.ix_(Iint, Iint)]
step_solve = factorized(SII)
c_eff = 1.0 / (DT * EPS)
print(f"N={N} dt={DT} eps={EPS} effective screening c_eff=1/(dt eps)={c_eff:.0f} -> fast decay")

# smooth random initial conditions from a sine basis (zero on boundary)
x, y = coords[:, 0], coords[:, 1]
basis = np.stack([np.sin(m*np.pi*x)*np.sin(l*np.pi*y) for m in range(1, 5) for l in range(1, 5)], 1)
lam = np.array([1.0/(m*m+l*l) for m in range(1, 5) for l in range(1, 5)])
# fixed steady source so the solution evolves to a nonzero steady state
fsrc = np.sin(np.pi*x)*np.sin(np.pi*y) + 0.5*np.sin(2*np.pi*x)*np.sin(np.pi*y)
Mf = M @ fsrc

def true_step(u):
    un = np.zeros(N); rhs = M @ u + DT * Mf
    un[Iint] = step_solve(rhs[Iint]); return un

def init_cond(rng):
    xi = rng.standard_normal(basis.shape[1]); u = (xi*lam) @ basis.T
    u[bd] = 0.0; return u

def trajectory(u0):
    traj = [u0]
    for _ in range(T):
        traj.append(true_step(traj[-1]))
    return np.array(traj)               # (T+1, N)

# build train pairs from trajectories
rng = np.random.default_rng(1)
pairs_in, pairs_out = [], []
for _ in range(16):
    tr = trajectory(init_cond(rng))
    pairs_in.append(tr[:-1]); pairs_out.append(tr[1:])
Vtr = np.vstack(pairs_in).astype(np.float32); Utr = np.vstack(pairs_out).astype(np.float32)
vm, vs = Vtr.mean(), Vtr.std()+1e-8
def nz(a): return (a-vm)/vs
def dz(a): return a*vs+vm

indices, _ = MeshUtils.compute_geodesic_mask(coords, cells, 2.0, 1.0/np.sqrt(N))
feat = MeshUtils.extract_geometric_features(coords, cells)
coords_t = torch.tensor(coords)

def train(name, epochs=30, bs=128, lr=3e-3):
    m = build_model(name, N, 32, 4, indices, coords_t, feat)
    opt = torch.optim.Adam(m.parameters(), lr=lr)
    X = torch.tensor(nz(Vtr)); Y = torch.tensor(nz(Utr)); n = X.shape[0]
    m.train()
    for ep in range(epochs):
        perm = torch.randperm(n)
        for k in range(0, n, bs):
            idx = perm[k:k+bs]
            loss = torch.nn.functional.mse_loss(m(X[idx]), Y[idx])
            opt.zero_grad(); loss.backward(); opt.step()
    m.eval(); return m

def rollout(m, u0, steps):
    # error normalized by a constant (initial-state norm) to avoid denominator drift
    u = u0.copy(); errs = []; true = u0.copy(); d0 = np.linalg.norm(u0) + 1e-9
    for n in range(steps):
        with torch.no_grad():
            u = dz(m(torch.tensor(nz(u[None].astype(np.float32)))).numpy()[0])
        u[bd] = 0.0
        true = true_step(true)
        errs.append(np.linalg.norm(u-true)/d0)
    return np.array(errs)

def onestep_err(m, states):
    with torch.no_grad():
        pred = dz(m(torch.tensor(nz(states.astype(np.float32)))).numpy())
    tgt = np.array([true_step(s) for s in states])
    return float(np.mean(np.linalg.norm(pred-tgt, axis=1)/(np.linalg.norm(tgt, axis=1)+1e-9)))

name = sys.argv[1] if len(sys.argv) > 1 else 'SP-FEONet'
t0 = time.time(); m = train(name); print(f"trained {name} ({time.time()-t0:.0f}s)")
rng2 = np.random.default_rng(777)
test_u0 = [init_cond(rng2) for _ in range(6)]
os1 = onestep_err(m, np.array(test_u0))
err = np.mean([rollout(m, u0, T) for u0 in test_u0], 0)
out = os.path.join(os.path.dirname(__file__), 'timestep.csv')
newfile = not os.path.exists(out)
with open(out, 'a', newline='') as f:
    w = csv.writer(f)
    if newfile: w.writerow(['model', 'onestep', 'step', 'rollout_rel_l2'])
    for n in range(T): w.writerow([name, round(os1, 4), n+1, round(float(err[n]), 4)])
print(f"{name}: one-step={os1:.3f}  rollout step5={err[4]:.3f} step10={err[9]:.3f} step20={err[-1]:.3f}  saved")
