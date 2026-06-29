import os, sys, csv, numpy as np, numpy.linalg as la
import scipy.sparse as sp
from scipy.sparse.csgraph import shortest_path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from spfeonet.fem import build_mesh, FEMTasks

def graph_dist(K, I):
    return shortest_path(sp.csr_matrix((K[I][:, I] != 0).astype(int)), method='D', unweighted=True)

def median_rate(Ainv, D, dcap=10):
    rel = np.abs(Ainv)/np.abs(np.diag(Ainv))[:, None]
    ds = D.flatten(); vals = rel.flatten(); ok = np.isfinite(ds); ds, vals = ds[ok], vals[ok]
    xs, ys = [], []
    for d in range(0, dcap+1):
        m = vals[ds == d]; m = m[m > 0]
        if len(m) >= 3: xs.append(d); ys.append(np.median(m))
    xs, ys = np.array(xs), np.array(ys); msk = xs >= 1
    b, _ = np.polyfit(xs[msk], np.log(ys[msk]), 1); return float(np.exp(b))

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
rows = []
print(f"{'family':13s} {'med_lam':>7s} {'rho_F':>6s} {'fitR2':>6s} {'Rstar':>5s} {'Rpred':>5s} {'dir_gap':>7s}")
for name, A in fams.items():
    AII = A[I][:, I].toarray(); Ainv = la.inv(AII); nrm = la.norm(Ainv)
    Rs = np.arange(1, 9); taus = []
    for R in Rs:
        m = Ainv.copy(); m[D > R] = 0.0; taus.append(la.norm(Ainv - m)/nrm)
    taus = np.array(taus); pos = taus > 1e-12
    b, a = np.polyfit(Rs[pos], np.log(taus[pos]), 1)           # tau(R) ~ exp(a) rho^R
    rho = float(np.exp(b))
    pred = a + b*Rs[pos]; r2 = 1 - np.sum((np.log(taus[pos])-pred)**2)/np.sum((np.log(taus[pos])-np.log(taus[pos]).mean())**2)
    mlam = median_rate(Ainv, D)
    Rstar = int(next((r for r in Rs if taus[r-1] < 0.01), 9))
    Rpred = int(np.ceil((np.log(0.01)-a)/b))                    # from criterion tau=exp(a) rho^R = 0.01
    gap = rho/mlam
    rows.append([name, round(mlam,3), round(rho,3), round(r2,3), Rstar, Rpred, round(gap,2)])
    print(f"{name:13s} {mlam:7.3f} {rho:6.3f} {r2:6.3f} {Rstar:5d} {Rpred:5d} {gap:7.2f}")
with open('criterion.csv','w',newline='') as f:
    w = csv.writer(f); w.writerow(['family','median_lambda','rho_frob','fit_r2','Rstar_meas','Rstar_pred','dir_gap']); w.writerows(rows)
# headline: does Rstar_pred match Rstar_meas?
err = [abs(r[4]-r[5]) for r in rows if r[4] < 9]
print(f"\nCRITERION CHECK: |Rstar_pred - Rstar_meas| over resolved families: max={max(err)}, mean={np.mean(err):.2f}")
print("wrote criterion.csv")
