"""Solve the field of one lead contact for a range of postures.

    python -m fem.build        # writes fem/data/fields.npz, about 5 minutes

For each dorsal CSF thickness the cross-section is meshed, 1 mA is injected
through one contact, and the potential is kept along every fiber site. Needs
gmsh, scikit-fem and pyamg; reading the result (fem/fields.py) needs only numpy
and scipy.
"""
import argparse
import time
from pathlib import Path

import numpy as np

from fem import geometry, solve

DATA_PATH = Path(__file__).parent / "data" / "fields.npz"
DORSAL_HALF_PATH = Path(__file__).parent / "data" / "fields_dorsal_half.npz"
DENSE_PATH = Path(__file__).parent / "data" / "fields_dense.npz"       # 5 MB, not kept in git
DCSF_GRID = np.round(np.arange(1.5, 5.2501, 0.25), 3)


def contact_field(canal, fineness=1.0, ground_ends=True, **layer_options):
    """Potential [mV per mA] along each fiber site for 1 mA through a contact
    centred at z = 0, with the outside of the model grounded.

    Returns (z, potential (sites, layers), mesh statistics)."""
    xy, triangles, site_nodes, lead_nodes = geometry.mesh_cross_section(canal, fineness)
    z = geometry.layers(**layer_options)
    n = len(xy)
    _, rim = solve.boundary_nodes(xy, triangles, len(z))
    outside = np.setdiff1d(rim, lead_nodes)
    ground = (np.arange(len(z))[:, None] * n + outside[None, :]).ravel()
    if ground_ends:
        ground = np.unique(np.concatenate([ground, np.arange(n), (len(z) - 1) * n + np.arange(n)]))

    conductor = solve.Conductor(xy, triangles, z, canal.sigma(xy[triangles].mean(axis=1)), ground)
    on_contact = lambda x: ((np.hypot(x[0], x[1] - canal.lead_y) < canal.lead_radius * 1.001)
                            & (np.abs(x[2]) < geometry.CONTACT_LENGTH / 2))
    load, area = conductor.surface_source(on_contact)
    potential = conductor.solve(load)
    stats = dict(nodes=conductor.mesh.p.shape[1], elements=conductor.mesh.t.shape[1],
                 iterations=conductor.iterations, contact_area=float(area))
    return z, np.stack([conductor.line(potential, node) for node in site_nodes]), stats


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--dorsal-half", action="store_true",
                        help="fiber sites across the dorsal half of the cord instead of the block in the dorsal columns")
    parser.add_argument("--dense", action="store_true",
                        help="sixteen points in the cell of every dorsal-half site (validation/calibrate.py)")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    out = args.out or (DENSE_PATH if args.dense else DORSAL_HALF_PATH if args.dorsal_half else DATA_PATH)
    layout, extra = {}, {}
    if args.dorsal_half or args.dense:
        layout = dict(site_xd=geometry.dorsal_half_sites(), fine_half_width=4.0, fine_depth=3.4)
    if args.dense:
        layout["site_xd"], extra["cell"] = geometry.dense_sites()

    fields, distances = [], []
    for dcsf in DCSF_GRID:
        start = time.perf_counter()
        canal = geometry.Canal(dcsf=float(dcsf), **layout)
        z, potential, stats = contact_field(canal)
        fields.append(potential)
        distances.append(canal.site_distances())
        print(f"dorsal CSF {dcsf:.2f} mm: {stats['elements'] / 1e6:.2f} M elements, "
              f"{stats['iterations']} iterations, {time.perf_counter() - start:.0f} s", flush=True)

    sites = np.array(canal.site_xd)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, dcsf_mm=DCSF_GRID, z_mm=z, potential_mv_per_ma=np.stack(fields).astype(np.float32),
                        site_x_mm=sites[:, 0], site_depth_mm=sites[:, 1], site_distance_mm=np.stack(distances),
                        **extra)
    print(f"wrote {out} ({out.stat().st_size / 1e6:.2f} MB)")


if __name__ == "__main__":
    main()
