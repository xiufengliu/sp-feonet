"""Add incomplete-Cholesky (via ILU) preconditioned CG to compare against the sparse-mask inverse."""
import os, sys, csv, numpy as np
import scipy.sparse as ssp
from scipy.sparse.linalg import cg, LinearOperator, spilu
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from spfeonet.fem import build_mesh, _assemble
coords, cells, bd = build_mesh(200, seed=0)
K, M, Cx, Cy = _assemble(coords, cells)
I = np.where(~bd)[0]
KI = K[np.ix_(I, I)].toarray(); MI = M[np.ix_(I, I)].toarray(); n = len(I)
eps = 0.01
def cg_iters(A, Mp=None):
    cnt=[0]; cb=lambda xk: cnt.__setitem__(0, cnt[0]+1)
    cg(ssp.csr_matrix(A), np.ones(n), rtol=1e-8, maxiter=500, M=Mp, callback=cb); return cnt[0]
rows=[['c','cg_none','cg_jacobi','cg_ilu']]
print(f"{'c':>8} {'none':>6} {'Jacobi':>7} {'ILU(0)':>7}")
for c in [0.0625,0.25,1.0,4.0,16.0,64.0]:
    A=eps*KI+c*MI; As=ssp.csc_matrix(A)
    jac=LinearOperator((n,n),matvec=lambda r,d=1.0/np.diag(A): d*r)
    ilu=spilu(As, drop_tol=1e-4, fill_factor=10); iluop=LinearOperator((n,n),matvec=ilu.solve)
    a,b,d=cg_iters(A),cg_iters(A,jac),cg_iters(A,iluop)
    print(f"{c:8.4f} {a:6d} {b:7d} {d:7d}"); rows.append([c,a,b,d])
with open(os.path.join(os.path.dirname(__file__),'precond_ic.csv'),'w',newline='') as f:
    csv.writer(f).writerows(rows)
print('saved precond_ic.csv')
