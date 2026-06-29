import torch
import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra

class MeshUtils:
    """
    Utilities for finite element mesh processing and geodesic mask generation.
    """

    @staticmethod
    def generate_delaunay_mesh(n_nodes, dim=2):
        """
        Generate a connected unstructured mesh using Delaunay triangulation.
        """
        from scipy.spatial import Delaunay
        coords = np.random.rand(n_nodes, dim).astype(np.float32)
        tri = Delaunay(coords)
        cells = tri.simplices
        return coords, cells

    @staticmethod
    def construct_dual_graph(cells, num_nodes):
        """
        Construct the adjacency matrix (dual graph) for a finite element mesh.
        
        Args:
            cells: (N_cells, Nodes_per_cell) array of cell connectivity.
            num_nodes: Total number of degrees of freedom.
            
        Returns:
            Adjacency matrix in CSR format.
        """
        # Create edges from cell connectivity
        rows = []
        cols = []
        for cell in cells:
            for i in range(len(cell)):
                for j in range(i + 1, len(cell)):
                    rows.extend([cell[i], cell[j]])
                    cols.extend([cell[j], cell[i]])
        
        # Binary adjacency matrix
        data = np.ones(len(rows), dtype=np.float32)
        adj = csr_matrix((data, (rows, cols)), shape=(num_nodes, num_nodes))
        adj.data[:] = 1.0 # Ensure binary
        return adj

    @staticmethod
    def compute_geodesic_mask(coords, cells, connectivity_bound, mesh_scale):
        """
        Compute the structural mask M based on geodesic distances.
        
        Args:
            coords: (N_nodes, d) array of nodal coordinates.
            cells: (N_cells, Nodes_per_cell) array of cell connectivity.
            connectivity_bound: C_ell connectivity-bound parameter.
            mesh_scale: Maximum mesh diameter h.
            
        Returns:
            Binary mask in sparse COO format (indices, values).
        """
        num_nodes = coords.shape[0]
        adj = MeshUtils.construct_dual_graph(cells, num_nodes)
        
        # Weight adjacency by Euclidean distance as an approximation of Riemannian metric g=I
        rows, cols = adj.nonzero()
        dists = np.linalg.norm(coords[rows] - coords[cols], axis=1)
        weighted_adj = csr_matrix((dists, (rows, cols)), shape=(num_nodes, num_nodes))
        
        # Solve for all-pairs geodesic distances within a limited radius
        # Note: For 10^6 nodes, we should avoid full Dijkstra. 
        # We only need distances up to C_ell * h.
        limit = connectivity_bound * mesh_scale
        
        # We use a sparse-friendly approach: single-source Dijkstra per node
        # But we threshold the search to remain within the limit.
        mask_rows = []
        mask_cols = []
        
        # Parallelization/Batching would be needed for 10^6 in production.
        # Here we provide the algorithmic foundation.
        for i in range(num_nodes):
            d = dijkstra(weighted_adj, indices=i, limit=limit)
            reachable = np.where(d <= limit)[0]
            mask_rows.extend([i] * len(reachable))
            mask_cols.extend(reachable)
            
        indices = torch.tensor([mask_rows, mask_cols], dtype=torch.long)
        values = torch.ones(len(mask_rows), dtype=torch.float32)
        
        return indices, values

    @staticmethod
    def extract_geometric_features(coords, cells, metric_field=None):
        r"""
        Extract local geometric descriptors \xi for Riemannian adapters.
        """
        # Placeholder for complex metric tensor extraction.
        # For now, use nodal coordinates and local connectivity degree.
        num_nodes = coords.shape[0]
        adj = MeshUtils.construct_dual_graph(cells, num_nodes)
        degree = np.array(adj.sum(axis=1)).flatten()
        
        features = np.column_stack([coords, degree])
        return torch.tensor(features, dtype=torch.float32)
