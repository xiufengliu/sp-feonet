import os, sys, csv, numpy as np, numpy.linalg as la
import scipy.sparse as sp
from scipy.sparse.csgraph import shortest_path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from spfeonet.fem import build_mesh, FEMTasks

coords, cells, bd = build_mesh(560, n_bd_per_side=20, seed=0)
fem = FEMTasks(coords, cells, bd, d_param=8, eps=0.01)
I = fem.interior; nI = len(I)
D = shortest_path(sp.csr_matrix((fem.K[I][:, I] != 0).astype(int)), method='D', unweighted=True)
diam = int(D[np.isfinite(D)].max())
print(f"interior={nI}  graph diameter={diam} hops")

fams = {
 'Screened c=16': fem.screened_system(16.0), 'Screened c=4': fem.screened_system(4.0),
 'Screened c=1': fem.screened_system(1.0), 'Anisotropic 8:1': fem.aniso_system(8.0, c=1.0),
 'Poisson': fem.K, 'Darcy': fem.system('darcy'), 'Helmholtz': fem.system('helmholtz'),
 'Convection Pe=5': fem.advdiff_system(5.0), 'Convection Pe=20': fem.advdiff_system(20.0),
 'Convection Pe=40': fem.advdiff_system(40.0)}

FIT = [1,2,3,4]          # fit (C, rho_F) on small R only
TOL = 0.01
rows=[]
print(f"{'family':17s} {'kappaV':>9s} {'rhoF':>5s} {'C':>5s} {'Rpred(OOS)':>10s} {'Rmeas':>6s} {'match':>5s}")
for name,A in fams.items():
    AII = A[I][:,I].toarray(); Ainv = la.inv(AII); nrm = la.norm(Ainv)
    # kappa(V)
    try:
        w,V = la.eig(AII); kV = la.cond(V)
    except Exception: kV = float('nan')
    # tau(R) out to diameter
    Rs = np.arange(1, diam+1); taus=[]
    for R in Rs:
        m = Ainv.copy(); m[D>R]=0.0; taus.append(la.norm(Ainv-m)/nrm)
    taus=np.array(taus)
    # fit (log C, log rhoF) on small R
    f=np.array(FIT)-1
    b,a = np.polyfit(Rs[f], np.log(taus[f]), 1)
    rhoF=np.exp(b); C=np.exp(a)
    pred = a + b*Rs[f]
    r2 = 1-np.sum((np.log(taus[f])-pred)**2)/np.sum((np.log(taus[f])-np.log(taus[f]).mean())**2)
    # OUT-OF-SAMPLE prediction of R*(1%) from small-R fit
    Rpred = int(np.ceil((np.log(TOL)-a)/b))
    # actual measured crossing (out to diameter)
    cross = np.where(taus<TOL)[0]
    Rmeas = int(Rs[cross[0]]) if len(cross)>0 else None
    match = (Rmeas is not None and abs(Rpred-Rmeas)<=1)
    rows.append([name, f"{kV:.2e}", round(rhoF,3), round(C,2), Rpred,
                 (Rmeas if Rmeas is not None else f">{diam}"), round(r2,3)])
    ms = ('YES' if match else ('—' if Rmeas is None else 'no'))
    print(f"{name:17s} {kV:9.2e} {rhoF:5.3f} {C:5.2f} {Rpred:10d} {str(Rmeas) if Rmeas else '>'+str(diam):>6s} {ms:>5s}")
with open('criterion_oos.csv','w',newline='') as fo:
    w=csv.writer(fo); w.writerow(['family','kappaV','rhoF','C','Rpred_oos','Rmeas','fit_r2']); w.writerows(rows)
# headline: among families whose crossing is measurable, how close is OOS prediction?
ok=[(r[4],r[5]) for r in rows if isinstance(r[5],int)]
diffs=[abs(p-m) for p,m in ok]
print(f"\nOUT-OF-SAMPLE: fit on R={FIT}; {len(ok)}/{len(rows)} families cross 1% within diameter; "
      f"|Rpred-Rmeas| mean={np.mean(diffs):.2f} max={max(diffs)}")
print("wrote criterion_oos.csv")
