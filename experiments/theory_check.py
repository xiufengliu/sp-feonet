import os, sys, numpy as np, numpy.linalg as la
import scipy.sparse as sp
from scipy.sparse.csgraph import shortest_path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from spfeonet.fem import build_mesh, FEMTasks
rng = np.random.default_rng(0)
coords, cells, bd = build_mesh(220, n_bd_per_side=12, seed=0)
fem = FEMTasks(coords, cells, bd, d_param=8, eps=0.01)
I = fem.interior
D = shortest_path(sp.csr_matrix((fem.K[I][:, I] != 0).astype(int)), method='D', unweighted=True)

print("== Theorem A: truncation is the orthogonal (best Frobenius) ball-supported approx ==")
for name, A in [('screened_c4', fem.screened_system(4.0)), ('advdiff_pe20', fem.advdiff_system(20.0))]:
    G = la.inv(A[I][:, I].toarray())
    for R in (2, 4):
        mask = (D <= R)
        T = G*mask
        tau = la.norm(G-T)/la.norm(G)
        # Pythagoras (orthogonality of residual to the support subspace)
        pyth = abs(la.norm(G)**2 - (la.norm(T)**2 + la.norm(G-T)**2))/la.norm(G)**2
        # random ball-supported B: none should beat the truncation
        best = min(la.norm(G-(G*mask + 0.05*rng.standard_normal(G.shape)*mask))/la.norm(G) for _ in range(200))
        print(f"  {name:12s} R={R}: tau={tau:.4f}  Pythagoras_resid={pyth:.2e}  min_random_ballB={best:.4f} (>= tau: {best>=tau-1e-9})")

print("\n== Theorem B: non-normality penalty kappa(V) tracks the directionality gap ==")
for name, A in [('screened_c4', fem.screened_system(4.0)),
                ('advdiff_pe5', fem.advdiff_system(5.0)),
                ('advdiff_pe20', fem.advdiff_system(20.0)),
                ('advdiff_pe40', fem.advdiff_system(40.0)),
                ('aniso_a8', fem.aniso_system(8.0, c=1.0))]:
    AII = A[I][:, I].toarray()
    w, V = la.eig(AII)
    kappaV = la.cond(V)                  # eigenvector condition number (1 for normal/SPD)
    asym = la.norm(AII-AII.T)/la.norm(AII)
    print(f"  {name:12s} kappa(V)={kappaV:8.1f}  asymmetry={asym:.3f}")
