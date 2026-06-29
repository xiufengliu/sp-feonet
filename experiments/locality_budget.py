import os, sys, csv, numpy as np, numpy.linalg as la
import scipy.sparse as sp
from scipy.sparse.csgraph import shortest_path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from spfeonet.fem import build_mesh, FEMTasks

def graph_dist(K, I):
    Aadj = (K[I][:, I] != 0).astype(int)
    return shortest_path(sp.csr_matrix(Aadj), method='D', unweighted=True)

def lam_fit(Ainv, D, dcap=10):
    rel = np.abs(Ainv)/np.abs(np.diag(Ainv))[:, None]
    ds = D.flatten(); vals = rel.flatten(); ok = np.isfinite(ds)
    ds, vals = ds[ok], vals[ok]; xs, ys = [], []
    for d in range(0, dcap+1):
        m = vals[ds == d]; m = m[m > 0]
        if len(m) >= 3: xs.append(d); ys.append(np.median(m))
    xs, ys = np.array(xs), np.array(ys); msk = xs >= 1
    b, _ = np.polyfit(xs[msk], np.log(ys[msk]), 1)
    return float(np.exp(b))

coords, cells, bd = build_mesh(300, n_bd_per_side=14, seed=0)
fem = FEMTasks(coords, cells, bd, d_param=8, eps=0.01)
I = fem.interior; D = graph_dist(fem.K, I)
fams = {
 'poisson': fem.K, 'screened_c1': fem.screened_system(1.0),
 'screened_c4': fem.screened_system(4.0), 'screened_c16': fem.screened_system(16.0),
 'advdiff_pe5': fem.advdiff_system(5.0), 'advdiff_pe20': fem.advdiff_system(20.0),
 'advdiff_pe40': fem.advdiff_system(40.0), 'aniso_a8': fem.aniso_system(8.0, c=1.0),
 'darcy': fem.system('darcy'), 'helmholtz': fem.system('helmholtz'),
}
TOL = 0.01
rows = []
print(f"{'family':14s} {'lam':>5s} | " + " ".join(f"R{r}" for r in range(1,7)) + " | Rstar_meas Rstar_pred")
for name, A in fams.items():
    AII = A[I][:, I].toarray(); Ainv = la.inv(AII)
    lam = lam_fit(Ainv, D)
    nrm = la.norm(Ainv)
    taus = []
    for R in range(1, 7):
        masked = Ainv.copy(); masked[D > R] = 0.0
        taus.append(la.norm(Ainv - masked)/nrm)             # relative Frobenius truncation error
    # measured receptive field needed for TOL
    Rstar_meas = next((r for r in range(1,7) if taus[r-1] < TOL), 7)
    Rstar_pred = int(np.ceil(np.log(TOL)/np.log(lam)))       # from decay rate alone
    print(f"{name:14s} {lam:5.3f} | " + " ".join(f"{t:.3f}" for t in taus) + f" |   {Rstar_meas:>2d}        {Rstar_pred:>2d}")
    for R, t in enumerate(taus, 1):
        rows.append([name, round(lam,4), R, round(t,5), round(lam**R,5)])
    rows.append([name, round(lam,4), 'Rstar', Rstar_meas, Rstar_pred])
with open('locality_budget.csv','w',newline='') as f:
    w = csv.writer(f); w.writerow(['family','lambda_bar','R','tau_trunc','lam_pow_R']); w.writerows(rows)
print("wrote locality_budget.csv")
