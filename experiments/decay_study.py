import os, sys, csv, numpy as np, numpy.linalg as la
import scipy.sparse as sp
from scipy.sparse.csgraph import shortest_path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from spfeonet.fem import build_mesh, FEMTasks

def graph_dist(K, I):
    Aadj = (K[I][:, I] != 0).astype(int)
    return shortest_path(sp.csr_matrix(Aadj), method='D', unweighted=True)

def decay_rate(Ainv, D, dcap=10):
    mag = np.abs(Ainv); diag = np.abs(np.diag(Ainv))
    rel = mag / diag[:, None]
    ds = D.flatten(); vals = rel.flatten()
    ok = np.isfinite(ds); ds = ds[ok]; vals = vals[ok]
    xs, ys = [], []
    for d in range(0, dcap+1):
        m = vals[ds == d]; m = m[m > 0]
        if len(m) >= 3: xs.append(d); ys.append(np.median(m))
    xs = np.array(xs); ys = np.array(ys); msk = xs >= 1
    b, a = np.polyfit(xs[msk], np.log(ys[msk]), 1)
    pred = a + b*xs[msk]
    ss_res = np.sum((np.log(ys[msk]) - pred)**2)
    ss_tot = np.sum((np.log(ys[msk]) - np.log(ys[msk]).mean())**2)
    r2 = 1 - ss_res/ss_tot if ss_tot > 0 else 0.0
    return float(np.exp(b)), float(r2)

coords, cells, bd = build_mesh(300, n_bd_per_side=14, seed=0)
fem = FEMTasks(coords, cells, bd, d_param=8, eps=0.01)
I = fem.interior
print(f"interior DOFs = {len(I)}")
D = graph_dist(fem.K, I)
fams = {
 'poisson':       fem.K,
 'screened_c1':   fem.screened_system(1.0),
 'screened_c4':   fem.screened_system(4.0),
 'screened_c16':  fem.screened_system(16.0),
 'advdiff_pe5':   fem.advdiff_system(5.0),
 'advdiff_pe20':  fem.advdiff_system(20.0),
 'advdiff_pe40':  fem.advdiff_system(40.0),
 'aniso_a8':      fem.aniso_system(8.0, c=1.0),
 'darcy':         fem.system('darcy'),
 'helmholtz':     fem.system('helmholtz'),
}
rows = []
for name, A in fams.items():
    AII = A[I][:, I].toarray()
    Ainv = la.inv(AII)
    lam, r2 = decay_rate(Ainv, D)
    cond = la.cond(AII)
    asym = la.norm(AII - AII.T) / la.norm(AII)
    rows.append([name, round(lam,4), round(r2,4), f"{cond:.3e}", round(asym,4)])
    print(f"{name:14s} lam_bar={lam:.3f}  R2={r2:.3f}  cond={cond:.2e}  asym={asym:.3f}")
with open('decay_families.csv','w',newline='') as f:
    w = csv.writer(f); w.writerow(['family','lambda_bar','r2','cond','asymmetry']); w.writerows(rows)
print("wrote decay_families.csv")
