"""Sparse-mask approximate inverse (SPAI) and preconditioned CG vs decay coefficient c.

The best Frobenius-norm inverse supported on the graph-distance-R mask is exactly the
operator that SP-FEONet's depth-R linear hypothesis class can represent. Its quality, and
the CG iteration count it yields as a preconditioner, are governed by the same Green's-
function decay as the learning results (Theorem 2 / Theorem 1). No training involved.
"""
import os, sys, csv
import numpy as np
import scipy.sparse as ssp
from scipy.sparse.csgraph import shortest_path
from scipy.linalg import lstsq
from scipy.sparse.linalg import cg, LinearOperator
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from spfeonet.fem import build_mesh, _assemble
from spfeonet.mesh_utils import MeshUtils

coords, cells, bd = build_mesh(200, seed=0)
K, M, Cx, Cy = _assemble(coords, cells)
I = np.where(~bd)[0]
KI = K[np.ix_(I, I)].toarray(); MI = M[np.ix_(I, I)].toarray()
n = len(I)
adj = MeshUtils.construct_dual_graph(cells, coords.shape[0]).toarray()[np.ix_(I, I)]
adj = (adj > 0).astype(float)
Dg = shortest_path(ssp.csr_matrix(adj), method='D', unweighted=True)
eps = 0.01


def spai(A, R):
    """Best Frobenius right-inverse M with columns supported on graph-distance<=R."""
    Mat = np.zeros((n, n))
    for k in range(n):
        J = np.where(Dg[k] <= R)[0]                  # sparsity pattern of column k
        rows = np.where(np.abs(A[:, J]).sum(1) > 0)[0]
        AJ = A[np.ix_(rows, J)]
        ek = (rows == k).astype(float)
        mk, *_ = lstsq(AJ, ek, lapack_driver='gelsy')
        Mat[J, k] = mk
    return Mat


def cg_iters(A, Mprec=None):
    cnt = [0]
    def cb(xk): cnt[0] += 1
    b = np.ones(n)
    Aop = ssp.csr_matrix(A)
    Pop = LinearOperator((n, n), matvec=(lambda r: Mprec @ r)) if Mprec is not None else None
    cg(Aop, b, rtol=1e-8, maxiter=500, M=Pop, callback=cb)
    return cnt[0]


rows = []
print(f"{'c':>8} {'kappa':>9} | {'R':>2} {'||MA-I||_F':>11} | {'CG_none':>8} {'CG_Jacobi':>10} {'CG_SPAI-R':>10}")
for c in [0.0625, 0.25, 1.0, 4.0, 16.0, 64.0]:
    A = eps * KI + c * MI
    w = np.linalg.eigvalsh(A); kappa = w[-1] / w[0]
    Jac = np.diag(1.0 / np.diag(A))
    it_none = cg_iters(A)
    it_jac = cg_iters(A, Jac)
    for R in [1, 2, 3]:
        Msp = spai(A, R)
        err = np.linalg.norm(A @ Msp - np.eye(n)) / np.sqrt(n)
        Msym = 0.5 * (Msp + Msp.T)
        it_spai = cg_iters(A, Msym)
        print(f"{c:8.4f} {kappa:9.1f} | {R:>2} {err:11.4f} | {it_none:8d} {it_jac:10d} {it_spai:10d}")
        rows.append([c, round(kappa, 1), R, round(err, 4), it_none, it_jac, it_spai])

with open(os.path.join(os.path.dirname(__file__), 'precond.csv'), 'w', newline='') as f:
    w = csv.writer(f); w.writerow(['c', 'kappa', 'R', 'spai_fro_err', 'cg_none', 'cg_jacobi', 'cg_spai'])
    w.writerows(rows)
print("saved precond.csv")
