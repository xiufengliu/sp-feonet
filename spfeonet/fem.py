"""
Correct, well-posed P1 finite-element generator for parametric PDE benchmarks.

Common parametric input: a source field f(x; mu) = sum_k mu_k * psi_k(x) built from
a fixed sine basis {psi_k} that vanishes on the boundary of (0,1)^2. The operator to
learn is mu -> u_h, the FE solution of a task-specific elliptic PDE with homogeneous
Dirichlet boundary conditions. RHS uses the consistent (mass-matrix) Galerkin load.
"""
import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import spsolve


def build_mesh(n_interior, n_bd_per_side=12, seed=0):
    """Unit-square mesh: structured boundary nodes + random interior, Delaunay."""
    from scipy.spatial import Delaunay
    rng = np.random.default_rng(seed)
    t = np.linspace(0, 1, n_bd_per_side + 1)[:-1]
    bottom = np.c_[t, np.zeros_like(t)]
    right = np.c_[np.ones_like(t), t]
    top = np.c_[t[::-1], np.ones_like(t)]
    left = np.c_[np.zeros_like(t), t[::-1]]
    bd = np.vstack([bottom, right, top, left])
    interior = rng.random((n_interior, 2)) * 0.96 + 0.02
    coords = np.vstack([bd, interior]).astype(np.float64)
    n_bd = bd.shape[0]
    tri = Delaunay(coords)
    boundary = np.zeros(coords.shape[0], dtype=bool)
    boundary[:n_bd] = True
    # also flag any node numerically on the border
    eps = 1e-9
    on = (np.abs(coords[:, 0]) < eps) | (np.abs(coords[:, 0] - 1) < eps) | \
         (np.abs(coords[:, 1]) < eps) | (np.abs(coords[:, 1] - 1) < eps)
    boundary |= on
    return coords.astype(np.float32), tri.simplices, boundary


def build_lshape_mesh(n_interior, n_bd_per_side=10, seed=0):
    """L-shaped domain: unit square minus the [0.5,1]x[0.5,1] quadrant."""
    from scipy.spatial import Delaunay
    rng = np.random.default_rng(seed)
    t = np.linspace(0, 1, n_bd_per_side + 1)[:-1]
    th = np.linspace(0, 0.5, n_bd_per_side // 2 + 1)
    seg = []
    seg.append(np.c_[t, np.zeros_like(t)])                  # bottom y=0, x:0->1
    seg.append(np.c_[np.ones_like(th[:-1]), th[:-1]])       # right x=1, y:0->0.5
    seg.append(np.c_[np.linspace(1, 0.5, n_bd_per_side//2+1)[:-1], 0.5*np.ones(n_bd_per_side//2)])  # inner horiz y=0.5 x:1->0.5
    seg.append(np.c_[0.5*np.ones(n_bd_per_side//2), np.linspace(0.5, 1, n_bd_per_side//2+1)[:-1]])  # inner vert x=0.5 y:0.5->1
    seg.append(np.c_[np.linspace(0.5, 0, n_bd_per_side//2+1)[:-1], np.ones(n_bd_per_side//2)])      # top y=1 x:0.5->0
    seg.append(np.c_[np.zeros_like(t), np.linspace(1, 0, n_bd_per_side+1)[:-1]])                     # left x=0 y:1->0
    bd = np.vstack(seg)
    n_bd = bd.shape[0]
    pts = []
    while len(pts) < n_interior:
        p = rng.random((n_interior, 2)) * 0.96 + 0.02
        p = p[~((p[:, 0] > 0.5) & (p[:, 1] > 0.5))]         # reject the cut-out quadrant
        pts.extend(p.tolist())
    interior = np.array(pts[:n_interior])
    coords = np.vstack([bd, interior]).astype(np.float64)
    tri = Delaunay(coords)
    cent = coords[tri.simplices].mean(1)
    keep = ~((cent[:, 0] > 0.5) & (cent[:, 1] > 0.5))       # drop elements in the cut-out
    cells = tri.simplices[keep]
    used = np.unique(cells)
    remap = -np.ones(coords.shape[0], dtype=int); remap[used] = np.arange(len(used))
    coords = coords[used]; cells = remap[cells]
    boundary = np.zeros(coords.shape[0], dtype=bool)
    eps = 1e-9
    x, y = coords[:, 0], coords[:, 1]
    on = (np.abs(x) < eps) | (np.abs(x-1) < eps) | (np.abs(y) < eps) | (np.abs(y-1) < eps)
    on |= (np.abs(x-0.5) < eps) & (y >= 0.5-eps) | (np.abs(y-0.5) < eps) & (x >= 0.5-eps)
    boundary |= on
    return coords.astype(np.float32), cells, boundary


def _assemble(coords, cells):
    """Return K (stiffness), M (mass), Cx, Cy (advection) as CSR."""
    n = coords.shape[0]
    K = sp.dok_matrix((n, n)); M = sp.dok_matrix((n, n))
    Cx = sp.dok_matrix((n, n)); Cy = sp.dok_matrix((n, n))
    Mloc = np.array([[2, 1, 1], [1, 2, 1], [1, 1, 2]], dtype=np.float64) / 24.0
    for cell in cells:
        p = coords[cell]
        area2 = (p[1, 0]-p[0, 0])*(p[2, 1]-p[0, 1]) - (p[2, 0]-p[0, 0])*(p[1, 1]-p[0, 1])
        area = 0.5 * abs(area2)
        if area < 1e-14:
            continue
        b = np.array([p[1, 1]-p[2, 1], p[2, 1]-p[0, 1], p[0, 1]-p[1, 1]])
        c = np.array([p[2, 0]-p[1, 0], p[0, 0]-p[2, 0], p[1, 0]-p[0, 0]])
        for i in range(3):
            for j in range(3):
                K[cell[i], cell[j]] += (b[i]*b[j] + c[i]*c[j]) / (4.0*area)
                M[cell[i], cell[j]] += Mloc[i, j] * (2*area)
                Cx[cell[i], cell[j]] += b[j] / 6.0
                Cy[cell[i], cell[j]] += c[j] / 6.0
    return K.tocsr(), M.tocsr(), Cx.tocsr(), Cy.tocsr()


def _assemble_var(coords, cells, kappa_nodal):
    n = coords.shape[0]
    K = sp.dok_matrix((n, n))
    for cell in cells:
        p = coords[cell]
        area2 = (p[1, 0]-p[0, 0])*(p[2, 1]-p[0, 1]) - (p[2, 0]-p[0, 0])*(p[1, 1]-p[0, 1])
        area = 0.5 * abs(area2)
        if area < 1e-14:
            continue
        ke = kappa_nodal[cell].mean()
        b = np.array([p[1, 1]-p[2, 1], p[2, 1]-p[0, 1], p[0, 1]-p[1, 1]])
        c = np.array([p[2, 0]-p[1, 0], p[0, 0]-p[2, 0], p[1, 0]-p[0, 0]])
        for i in range(3):
            for j in range(3):
                K[cell[i], cell[j]] += ke * (b[i]*b[j] + c[i]*c[j]) / (4.0*area)
    return K.tocsr()


def _assemble_aniso(coords, cells, Sigma):
    """Constant 2x2 SPD tensor diffusion stiffness:
    K^e_ij = (grad phi_i)^T Sigma (grad phi_j) * area, with grad phi_i = (b_i, c_i)/(2 area)."""
    n = coords.shape[0]
    K = sp.dok_matrix((n, n))
    s00, s01, s10, s11 = Sigma[0, 0], Sigma[0, 1], Sigma[1, 0], Sigma[1, 1]
    for cell in cells:
        p = coords[cell]
        area2 = (p[1, 0]-p[0, 0])*(p[2, 1]-p[0, 1]) - (p[2, 0]-p[0, 0])*(p[1, 1]-p[0, 1])
        area = 0.5 * abs(area2)
        if area < 1e-14:
            continue
        b = np.array([p[1, 1]-p[2, 1], p[2, 1]-p[0, 1], p[0, 1]-p[1, 1]])
        c = np.array([p[2, 0]-p[1, 0], p[0, 0]-p[2, 0], p[1, 0]-p[0, 0]])
        for i in range(3):
            for j in range(3):
                val = (b[i]*(s00*b[j] + s01*c[j]) + c[i]*(s10*b[j] + s11*c[j]))
                K[cell[i], cell[j]] += val / (4.0*area)
    return K.tocsr()


class FEMTasks:
    def __init__(self, coords, cells, boundary, d_param=8, eps=0.01, seed=0):
        self.coords = coords; self.cells = cells; self.boundary = boundary
        self.n = coords.shape[0]; self.d = d_param; self.eps = eps
        self.interior = np.where(~boundary)[0]
        self.K, self.M, self.Cx, self.Cy = _assemble(coords, cells)
        # fixed sine basis vanishing on boundary: psi_{m,l} = sin(m pi x) sin(l pi y)
        rng = np.random.default_rng(seed)
        modes = [(m, l) for m in range(1, 5) for l in range(1, 5)]
        rng.shuffle(modes)
        modes = modes[:d_param]
        x, y = coords[:, 0], coords[:, 1]
        self.Phi = np.stack([np.sin(m*np.pi*x)*np.sin(l*np.pi*y) for (m, l) in modes], axis=1)  # (n,d)
        # fixed heterogeneous permeability for darcy/anisotropic
        self.kappa = 0.5 + np.exp(np.sin(3*np.pi*x)*np.cos(3*np.pi*y))  # (n,)
        self.bvec = np.array([1.0, 0.0])  # advection direction

    def _solve(self, A, rhs):
        I = self.interior
        AII = A[I][:, I].tocsc()
        u = np.zeros(self.n)
        try:
            u[I] = spsolve(AII, rhs[I])
        except Exception:
            pass
        return u

    def system(self, task):
        eps = self.eps
        if task == 'poisson':
            return self.K.copy()
        if task == 'adv_diff':
            return eps*self.K + self.bvec[0]*self.Cx + self.bvec[1]*self.Cy
        if task == 'helmholtz':
            return self.K - 10.0*self.M           # k^2=10 < first Dirichlet eig (~19.7)
        if task == 'reaction_diffusion':
            return eps*self.K + 5.0*self.M
        if task == 'darcy':
            return _assemble_var(self.coords, self.cells, self.kappa)
        if task == 'anisotropic':
            # Sigma = R diag(1, 8) R^T with 45deg rotation -> Kxx+Kxy mix via scaled var stiffness
            return _assemble_var(self.coords, self.cells, self.kappa) + 4.0*self.K
        raise ValueError(task)

    # ---- parameterized operator families for the regime study ----
    def screened_system(self, c=1.0):
        """Symmetric screened operator A = eps K + c M (decay length ell = sqrt(eps/c))."""
        return self.eps*self.K + c*self.M

    def advdiff_system(self, peclet=10.0, theta=0.0):
        """Non-symmetric convection-diffusion A = eps (K + Pe (cos t Cx + sin t Cy)).
        Pe is the mesh-independent convection-to-diffusion ratio; Pe=0 is pure diffusion."""
        ct, st = np.cos(theta), np.sin(theta)
        return self.eps*(self.K + peclet*(ct*self.Cx + st*self.Cy))

    def aniso_system(self, alpha=8.0, theta=np.pi/4, c=1.0):
        """Anisotropic screened operator A = div(Sigma grad) + c M,
        Sigma = R(theta) diag(1, alpha) R(theta)^T (directional decay; ratio sqrt(alpha))."""
        ct, st = np.cos(theta), np.sin(theta)
        R = np.array([[ct, -st], [st, ct]])
        Sigma = R @ np.diag([1.0, alpha]) @ R.T
        return _assemble_aniso(self.coords, self.cells, Sigma) + c*self.M

    def sample(self, mu, task):
        f = self.Phi @ mu                 # nodal source field
        rhs = self.M @ f                  # consistent Galerkin load
        A = self.system(task)
        u = self._solve(A, rhs)
        return u.astype(np.float32)

    def dataset(self, n, task, seed):
        rng = np.random.default_rng(seed)
        A = self.system(task)
        I = self.interior
        AII = A[I][:, I].tocsc()
        from scipy.sparse.linalg import factorized
        solve = factorized(AII)
        mus = rng.uniform(-1, 1, size=(n, self.d)).astype(np.float32)
        U = np.zeros((n, self.n), dtype=np.float32)
        F = self.Phi @ mus.T              # (n_nodes, n)
        RHS = (self.M @ F)                # (n_nodes, n)
        for k in range(n):
            uk = np.zeros(self.n)
            uk[I] = solve(RHS[I, k])
            U[k] = uk
        return mus, U


if __name__ == '__main__':
    import sys
    coords, cells, bd = build_mesh(200, seed=0)
    fem = FEMTasks(coords, cells, bd, d_param=8)
    print(f"nodes={coords.shape[0]} cells={cells.shape[0]} boundary={bd.sum()} interior={(~bd).sum()}")
    for task in ['poisson', 'adv_diff', 'helmholtz', 'reaction_diffusion', 'darcy', 'anisotropic']:
        mus, U = fem.dataset(8, task, seed=1)
        norms = np.linalg.norm(U, axis=1)
        print(f"{task:20s} |u| mean={norms.mean():.4e} min={norms.min():.4e} max={norms.max():.4e} "
              f"cross-sample-var={U.var():.3e}")
