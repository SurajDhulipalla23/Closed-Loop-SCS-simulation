"""Finite-element solver for the electric potential in a volume conductor.

Solves  div(sigma grad phi) = -source  on a mesh made by extruding a 2D
triangulation of the cross-section along the cord (z). Every cross-section is
the same, which suits a spinal cord with a straight lead, and it lets the mesh
be fine across the cord and coarse along it.

Units: mm, mA, S/mm, so potentials come out in mV.

Uses scikit-fem for assembly (linear tetrahedra) and pyamg for the linear
solve. Needs neither gmsh nor NEURON.
"""
import numpy as np


def extrude(xy, triangles, z):
    """Tetrahedral mesh from a 2D triangulation swept through the layers z.

    Node `i` of layer `k` gets index k * len(xy) + i. Each prism is split into
    three tetrahedra; the split of every quadrilateral face depends only on
    the indices of its edge, so neighbouring prisms agree.

    Returns (points (3, N), tetrahedra (4, M), triangle index of each tetrahedron).
    """
    xy, z = np.asarray(xy, float), np.asarray(z, float)
    n, layers = len(xy), len(z)
    points = np.stack([np.tile(xy[:, 0], layers), np.tile(xy[:, 1], layers), np.repeat(z, n)])
    a, b, c = np.sort(np.asarray(triangles), axis=1).T
    base = (np.arange(layers - 1) * n)[:, None]
    lo = lambda v: (base + v[None, :]).ravel()
    hi = lambda v: (base + n + v[None, :]).ravel()
    tets = np.concatenate([np.stack([lo(a), lo(b), lo(c), hi(a)]),
                           np.stack([lo(b), lo(c), hi(a), hi(b)]),
                           np.stack([lo(c), hi(a), hi(b), hi(c)])], axis=1)
    owner = np.tile(np.tile(np.arange(len(triangles)), layers - 1), 3)
    return points, tets, owner


class Conductor:
    """A meshed volume conductor with a fixed-potential boundary.

    xy, triangles   2D mesh of the cross-section
    z               layer positions along the cord
    sigma           conductivity of each triangle's column [S/mm]: one value,
                    or (transverse, longitudinal) for tissue that conducts
                    differently along the cord
    ground          indices of the 3D nodes held at a fixed potential
    ground_values   their potentials [mV]; zero if omitted
    """

    def __init__(self, xy, triangles, z, sigma, ground, ground_values=None):
        import pyamg
        from skfem import Basis, BilinearForm, ElementTetP1, MeshTet, condense

        self.n2d, self.z = len(xy), np.asarray(z, float)
        points, tets, owner = extrude(xy, triangles, z)
        self.mesh = MeshTet(points, tets)
        self.basis = Basis(self.mesh, ElementTetP1())

        sigma = np.asarray(sigma, float)
        if sigma.ndim == 1:
            sigma = np.stack([sigma, sigma], axis=1)
        transverse, longitudinal = sigma[owner, 0][:, None], sigma[owner, 1][:, None]

        @BilinearForm
        def conduction(u, v, w):
            return (w.st * (u.grad[0] * v.grad[0] + u.grad[1] * v.grad[1])
                    + w.sl * u.grad[2] * v.grad[2])

        ones = np.ones((1, self.basis.X.shape[1]))
        self._stiffness = conduction.assemble(self.basis, st=transverse * ones, sl=longitudinal * ones)

        self.ground = np.asarray(ground)
        self._fixed = np.zeros(self.mesh.p.shape[1])
        if ground_values is not None:
            self._fixed[self.ground] = ground_values
        self._condense = condense
        reduced = condense(self._stiffness, np.zeros_like(self._fixed), x=self._fixed,
                           D=self.ground, expand=False)[0]
        self._amg = pyamg.smoothed_aggregation_solver(reduced.tocsr())

    # --- sources -----------------------------------------------------------

    def point_source(self, node, current_ma=1.0):
        """Load vector for a current injected at one mesh node."""
        load = np.zeros(self.mesh.p.shape[1])
        load[node] = current_ma
        return load

    def surface_source(self, on_surface, current_ma=1.0):
        """Load vector for a current spread evenly over part of the boundary.

        on_surface(x) takes facet midpoints (3, n) and returns a mask. Returns
        (load, area [mm2])."""
        from skfem import ElementTetP1, FacetBasis, LinearForm

        facets = self.mesh.facets_satisfying(on_surface, boundaries_only=True)
        if len(facets) == 0:
            raise ValueError("no boundary facet matches the electrode surface")
        flux = LinearForm(lambda v, w: 1.0 * v).assemble(FacetBasis(self.mesh, ElementTetP1(), facets=facets))
        area = flux.sum()
        return flux * (current_ma / area), area

    # --- solution ----------------------------------------------------------

    def solve(self, load, tol=1e-10):
        """Potential at every node [mV]. Raises if the solver does not converge."""
        matrix, rhs, x, free = self._condense(self._stiffness, load, x=self._fixed, D=self.ground)
        residuals = []
        solution = self._amg.solve(rhs, tol=tol, accel="cg", maxiter=400, residuals=residuals)
        if residuals[-1] > 100 * tol * residuals[0]:
            raise RuntimeError(f"linear solve stalled: residual fell only {residuals[0] / residuals[-1]:.1e}-fold")
        self.iterations = len(residuals) - 1
        x[free] = solution
        return x

    def line(self, potential, node2d):
        """Potential along the line through a node of the 2D mesh, at every layer."""
        return potential.reshape(len(self.z), self.n2d)[:, node2d]

    def node(self, node2d, z):
        """3D index of a 2D node in the layer nearest to z."""
        return int(np.argmin(np.abs(self.z - z))) * self.n2d + node2d


def grid_mesh(half_width, step):
    """Square cross-section meshed with right triangles; for tests and checks."""
    ticks = np.arange(-half_width, half_width + step / 2, step)
    x, y = np.meshgrid(ticks, ticks, indexing="ij")
    k = len(ticks)
    i, j = np.meshgrid(np.arange(k - 1), np.arange(k - 1), indexing="ij")
    corner = (i * k + j).ravel()
    triangles = np.concatenate([np.stack([corner, corner + k, corner + k + 1], axis=1),
                                np.stack([corner, corner + k + 1, corner + 1], axis=1)])
    return np.stack([x.ravel(), y.ravel()], axis=1), triangles, ticks


def boundary_nodes(xy, triangles, n_layers):
    """3D indices of the nodes on the outside of an extruded mesh: the two end
    layers plus the columns over the boundary of the 2D mesh."""
    edges = np.sort(np.concatenate([triangles[:, [0, 1]], triangles[:, [1, 2]], triangles[:, [2, 0]]]), axis=1)
    unique, counts = np.unique(edges, axis=0, return_counts=True)
    rim = np.unique(unique[counts == 1])
    n = len(xy)
    side = (np.arange(n_layers)[:, None] * n + rim[None, :]).ravel()
    return np.unique(np.concatenate([side, np.arange(n), (n_layers - 1) * n + np.arange(n)])), rim
