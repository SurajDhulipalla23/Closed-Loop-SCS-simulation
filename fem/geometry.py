"""Cross-section of the spinal canal with an epidural lead, and its mesh.

The cross-section is the same at every level: gray and white matter of the
cord, cerebrospinal fluid (CSF), dura, epidural tissue, a ring of bone and the
surrounding tissue. A percutaneous lead lies on the midline just outside the
dura, wrapped in a thin encapsulation layer. Posture is one number, the
thickness of the CSF between the dura and the back of the cord: the cord moves
inside the dural sac and everything else stays put.

Coordinates [mm]: x left-right, y front-to-back (the lead is at +y), origin at
the centre of the dural sac.

Meshing needs gmsh; everything else here is numpy.
"""
from dataclasses import dataclass, field

import numpy as np

# Conductivities [S/m]: (across the cord, along the cord). These are the
# values widely used in spinal cord stimulation models; the encapsulation
# value is the one fitted in Brucker-Hahn et al. 2023.
CONDUCTIVITY = {
    "gray":          (0.23, 0.23),
    "white":         (0.083, 0.60),
    "csf":           (1.70, 1.70),
    "dura":          (0.60, 0.60),
    "epidural":      (0.25, 0.25),
    "bone":          (0.02, 0.02),
    "bulk":          (0.25, 0.25),
    "encapsulation": (0.089, 0.089),
}
TISSUES = tuple(CONDUCTIVITY)

# Lead: 1.3 mm diameter, 3 mm contacts with 4 mm between them (7 mm pitch),
# as in Brucker-Hahn et al. 2023.
CONTACT_LENGTH = 3.0
CONTACT_PITCH = 7.0

# Fiber sites: a block of the dorsal columns, given as lateral offset from the
# midline and depth below the back surface of the cord. The block is mirrored
# across the midline, so only one side is listed.
SITE_X = (0.2, 0.6, 1.0)
SITE_DEPTH = (0.2, 0.6, 1.0, 1.4, 1.8)
BLOCK_SITES = tuple((x, depth) for depth in SITE_DEPTH for x in SITE_X)
SITE_STEP = 0.4               # spacing of the site grid in both directions


@dataclass(frozen=True)
class Canal:
    dcsf: float = 3.2             # dorsal CSF thickness: the posture variable
    sac_radius: float = 7.0       # inner radius of the dura
    dura: float = 0.3
    cord_half_width: float = 4.25
    cord_half_depth: float = 3.25
    canal_radius: float = 10.0    # outer radius of the epidural space
    bone_radius: float = 17.0
    outer_radius: float = 70.0
    lead_radius: float = 0.65
    encapsulation: float = 0.3
    lead_gap: float = 0.2         # epidural tissue between encapsulation and dura
    site_xd: tuple = BLOCK_SITES  # fiber sites as (lateral offset, depth below the cord surface)
    fine_half_width: float = 1.3  # the mesh is fine over the fiber sites: out to this lateral offset
    fine_depth: float = 2.2       # and down to this depth below the top of the cord
    conductivity: dict = field(default_factory=lambda: dict(CONDUCTIVITY))

    @property
    def cord_y(self):
        return self.sac_radius - self.dcsf - self.cord_half_depth

    @property
    def lead_y(self):
        return self.sac_radius + self.dura + self.lead_gap + self.encapsulation + self.lead_radius

    def gray_parts(self):
        """Gray matter as three ellipses (x, y, half-width, half-height):
        a lobe on each side and the bridge between them."""
        y = self.cord_y - 0.2
        return [(-1.6, y, 0.55, 2.3), (1.6, y, 0.55, 2.3), (0.0, y, 1.3, 0.45)]

    def cord_surface(self, x):
        """y of the back surface of the cord at lateral position x."""
        return self.cord_y + self.cord_half_depth * np.sqrt(1 - (np.asarray(x) / self.cord_half_width) ** 2)

    def sites(self):
        """Fiber sites (x, y), one row per site, in the order of site_xd."""
        return np.array([(x, self.cord_surface(x) - depth) for x, depth in self.site_xd])

    def site_distances(self):
        """Distance of each site from the lead axis [mm]."""
        x, y = self.sites().T
        return np.hypot(x, y - self.lead_y)

    def tissue(self, xy):
        """Index into TISSUES of each point; -1 inside the lead."""
        x, y = np.asarray(xy, float).T
        r = np.hypot(x, y)
        lead = np.hypot(x, y - self.lead_y)
        in_ellipse = lambda cx, cy, a, b: ((x - cx) / a) ** 2 + ((y - cy) / b) ** 2 < 1
        out = np.full(len(x), TISSUES.index("bulk"))
        out[r < self.bone_radius] = TISSUES.index("bone")
        out[r < self.canal_radius] = TISSUES.index("epidural")
        out[r < self.sac_radius + self.dura] = TISSUES.index("dura")
        out[r < self.sac_radius] = TISSUES.index("csf")
        out[in_ellipse(0, self.cord_y, self.cord_half_width, self.cord_half_depth)] = TISSUES.index("white")
        for part in self.gray_parts():
            out[in_ellipse(*part)] = TISSUES.index("gray")
        out[lead < self.lead_radius + self.encapsulation] = TISSUES.index("encapsulation")
        out[lead < self.lead_radius] = -1
        return out

    def sigma(self, xy):
        """(across, along) conductivity of each point [S/mm]."""
        table = np.array([self.conductivity[name] for name in TISSUES]) * 1e-3
        return table[self.tissue(xy)]

    def mesh_size(self, x, y, fineness=1.0):
        """Target element size [mm]: fine at the lead and in the dorsal
        columns, growing with distance from both."""
        to_lead = max(0.0, np.hypot(x, y - self.lead_y) - self.lead_radius)
        top = self.cord_y + self.cord_half_depth
        dx = max(0.0, abs(x) - self.fine_half_width)
        dy = max(0.0, y - top, (top - self.fine_depth) - y)
        to_fibers = np.hypot(dx, dy)
        to_dura = abs(np.hypot(x, y) - self.sac_radius - self.dura / 2)
        size = min(0.08 + 0.13 * to_lead, 0.22 + 0.22 * to_fibers, 0.3 + 0.35 * to_dura + 0.25 * to_lead)
        return fineness * min(size, 12.0)


def dorsal_half_sites(step=SITE_STEP, margin=0.1):
    """Sites on a regular grid over the white matter of the dorsal half of
    the cord, on one side of the midline (the other side mirrors it). The
    grid contains the block of BLOCK_SITES. Sites closer than `margin` to
    gray matter or to the middle of the cord are left out."""
    canal = Canal()
    white = TISSUES.index("white")
    sites = []
    for depth in np.arange(0.2, 2 * canal.cord_half_depth, step):
        for x in np.arange(0.2, canal.cord_half_width, step):
            y = canal.cord_surface(x) - depth
            around = [(x + dx, y + dy) for dx in (-margin, 0, margin) for dy in (-margin, 0, margin)]
            if y >= canal.cord_y + margin and np.all(canal.tissue(around) == white):
                sites.append((round(float(x), 3), round(float(depth), 3)))
    return tuple(sites)


def dense_sites(sub=4, margin=0.03):
    """A finer set of sites: up to sub x sub points spread over the cell of
    each site of dorsal_half_sites() (the square of side SITE_STEP around
    it), leaving out points in or within `margin` of gray matter. Returns
    (sites, cell): the points and the index of the site whose cell each is in."""
    canal = Canal()
    white = TISSUES.index("white")
    offsets = ((np.arange(sub) + 0.5) / sub - 0.5) * SITE_STEP
    sites, cell = [], []
    for i, (x, depth) in enumerate(dorsal_half_sites()):
        for dz in offsets:
            for dx in offsets:
                px, y = x + dx, canal.cord_surface(x + dx) - (depth + dz)
                around = [(px + a, y + b) for a in (-margin, 0, margin) for b in (-margin, 0, margin)]
                if np.all(canal.tissue(around) == white):
                    sites.append((round(float(px), 3), round(float(depth + dz), 3)))
                    cell.append(i)
    return tuple(sites), np.array(cell)


def mesh_cross_section(canal, fineness=1.0):
    """Triangulate the cross-section. Returns (xy, triangles, site nodes,
    lead nodes): the lead interior is a hole, and each fiber site is a node."""
    import gmsh

    gmsh.initialize()
    try:
        gmsh.option.setNumber("General.Terminal", 0)
        occ = gmsh.model.occ

        def ellipse(cx, cy, a, b):
            if a >= b:
                return occ.addDisk(cx, cy, 0, a, b)
            tag = occ.addDisk(cx, cy, 0, b, a)
            occ.rotate([(2, tag)], cx, cy, 0, 0, 0, 1, np.pi / 2)
            return tag

        outer = occ.addDisk(0, 0, 0, canal.outer_radius, canal.outer_radius)
        inner = [occ.addDisk(0, 0, 0, r, r) for r in (canal.bone_radius, canal.canal_radius,
                                                      canal.sac_radius + canal.dura, canal.sac_radius)]
        inner.append(ellipse(0, canal.cord_y, canal.cord_half_width, canal.cord_half_depth))
        inner += [ellipse(*part) for part in canal.gray_parts()]
        inner += [occ.addDisk(0, canal.lead_y, 0, r, r)
                  for r in (canal.lead_radius + canal.encapsulation, canal.lead_radius)]
        sites = canal.sites()
        points = [occ.addPoint(x, y, 0) for x, y in sites]
        occ.fragment([(2, outer)], [(2, tag) for tag in inner] + [(0, tag) for tag in points])
        occ.synchronize()

        gmsh.model.mesh.setSizeCallback(lambda dim, tag, x, y, z, lc: canal.mesh_size(x, y, fineness))
        for name in ("MeshSizeFromPoints", "MeshSizeFromCurvature", "MeshSizeExtendFromBoundary"):
            gmsh.option.setNumber(f"Mesh.{name}", 0)
        gmsh.option.setNumber("Mesh.Algorithm", 6)        # frontal-Delaunay: well-shaped triangles
        gmsh.model.mesh.generate(2)

        tags, coords, _ = gmsh.model.mesh.getNodes()
        _, corner_tags = gmsh.model.mesh.getElementsByType(2)
    finally:
        gmsh.finalize()

    lookup = np.full(int(tags.max()) + 1, -1)
    lookup[tags.astype(int)] = np.arange(len(tags))
    xy = coords.reshape(-1, 3)[:, :2]
    triangles = lookup[corner_tags.astype(int)].reshape(-1, 3)
    triangles = triangles[canal.tissue(xy[triangles].mean(axis=1)) >= 0]      # the lead is a hole

    used = np.unique(triangles)
    renumber = np.full(len(xy), -1)
    renumber[used] = np.arange(len(used))
    xy, triangles = xy[used], renumber[triangles]

    gaps = np.linalg.norm(xy[None, :, :] - sites[:, None, :], axis=2)
    site_nodes = gaps.argmin(axis=1)
    if gaps.min(axis=1).max() > 1e-6:
        raise RuntimeError("a fiber site is not a mesh node")
    lead_nodes = np.flatnonzero(np.hypot(xy[:, 0], xy[:, 1] - canal.lead_y) < canal.lead_radius * (1 + 1e-6))
    return xy, triangles, site_nodes, lead_nodes


def layers(half_length=90.0, fine=0.25, fine_to=6.0, growth=1.12, coarsest=3.0):
    """Layer positions along the cord, symmetric about the contact at z = 0:
    `fine` spacing out to `fine_to`, then growing geometrically. The contact
    edges fall on layers."""
    z = list(np.arange(0.0, fine_to + fine / 2, fine))
    step = fine
    while z[-1] < half_length:
        step = min(step * growth, coarsest)
        z.append(min(z[-1] + step, half_length))
    z = np.round(np.array(z), 9)
    if not np.any(np.isclose(z, CONTACT_LENGTH / 2)):
        raise ValueError("the contact edge must fall on a layer")
    return np.concatenate([-z[:0:-1], z])
