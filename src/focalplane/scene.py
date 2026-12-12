"""3D geometry of a populated focal plane: module outlines and bodies, the clearance between neighbouring bodies,
and the self-contained HTML viewer.

A module body is a convex prism behind its plate: the plate outline (the triangle with its corners cut by the
fiducials) carried along the module's normal towards -z, away from the light, by `Module.body_length`. Its back face
is the front outline scaled about the module axis to `Module.body_back_side`. Two bodies collide when the prisms
overlap. All lengths in mm.
"""
import json
from importlib.resources import files

import numpy as np

from .module import triangle_mesh
from .populate import ALIGNMENTS, _rotation_to, on_modules
from .surface import Surface

THREE_JS = "three.min.js"           # three.js and its OrbitControls, made by tools/build_three.sh
TEMPLATE = "viewer.html"


def outlines(corners, corner_cut, height: float) -> np.ndarray:
    """Outline (n, 6, 3) of each module plate: its triangle with the 3 corners cut.

    Parameters
    ----------
    corners : array (n, 3, 3)
        Corners of each module plate (mm).
    corner_cut : array (n, 3)
        Depth of the cut at each corner (mm), from the corner along its median; the cut line is parallel to the
        opposite side. A negative depth leaves the corner whole.
    height : float
        Height of the triangle (mm).

    Returns
    -------
    array (n, 6, 3)
        Two points per corner, on its two sides, going round the triangle.
    """
    corners = np.asarray(corners, dtype=float)
    b = np.clip(np.asarray(corner_cut, dtype=float) / height, 0, None)[..., None]
    towards_previous = (1 - b) * corners + b * np.roll(corners, 1, axis=1)
    towards_next = (1 - b) * corners + b * np.roll(corners, -1, axis=1)
    return np.stack([towards_previous, towards_next], axis=2).reshape(len(corners), 6, 3)


def bodies(outline, centres, normals, length: float, back_scale: float = 1.0) -> np.ndarray:
    """Front and back outlines (n, 12, 3) of the module bodies.

    Parameters
    ----------
    outline : array (n, 6, 3)
        Plate outlines (mm), the front of the bodies.
    centres : array (n, 3)
        Module centres (mm), on the body axes.
    normals : array (n, 3)
        Unit normals of the plates, towards +z; the bodies go the other way.
    length : float
        Body length (mm).
    back_scale : float, optional
        Size of the back face over the front one.

    Returns
    -------
    array (n, 12, 3)
        The 6 front points, then the 6 back points in the same order (mm).
    """
    outline, centres, normals = (np.asarray(a, dtype=float) for a in (outline, centres, normals))
    back = (centres - length * normals)[:, None] + back_scale * (outline - centres[:, None])
    return np.concatenate([outline, back], axis=1)


def neighbour_pairs(centres, radius: float) -> np.ndarray:
    """Pairs (k, 2) of module indices whose centres (n, 3) are closer than `radius` (mm), first index smaller."""
    from scipy.spatial import cKDTree

    return np.array(sorted(cKDTree(centres).query_pairs(radius)), dtype=int).reshape(-1, 2)


def clearance(a, b) -> np.ndarray:
    """Clearance between pairs of bodies by the separating-axis test.

    Each body is a convex prism given by its front and back outlines, the back a scaled copy of the front. The
    candidate axes are the face normals of both bodies and the cross products of their edge directions; along each,
    the gap between the two projections is a lower bound of the distance between the bodies. The largest gap is
    > 0 exactly when the bodies do not touch, and equals their distance when the nearest features are two faces.
    When the bodies overlap, every gap is negative and the largest is minus the overlap depth.

    Parameters
    ----------
    a, b : array (k, 12, 3)
        Bodies, as from `bodies` (mm).

    Returns
    -------
    array (k,)
        Clearance (mm); negative for overlapping bodies.
    """
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    crossed = np.cross(_edges(a)[:, :, None], _edges(b)[:, None, :]).reshape(len(a), -1, 3)
    axes = _unit(np.concatenate([_face_normals(a), _face_normals(b), crossed], axis=1))
    valid = np.linalg.norm(axes, axis=-1) > 0.5                  # degenerate axes (parallel edges) are zero
    pa, pb = np.einsum("kxd,kvd->kxv", axes, a), np.einsum("kxd,kvd->kxv", axes, b)
    gap = np.maximum(pb.min(axis=-1) - pa.max(axis=-1), pa.min(axis=-1) - pb.max(axis=-1))
    return np.where(valid, gap, -np.inf).max(axis=1)


def _unit(v, tiny: float = 1e-9):
    """Vectors `v` (..., 3) scaled to length 1; zero where shorter than `tiny`."""
    norm = np.linalg.norm(v, axis=-1, keepdims=True)
    return np.where(norm > tiny, v / np.where(norm > tiny, norm, 1), 0.0)


def _edges(body):
    """Unit directions (k, 12, 3) of the front edges and the side edges of bodies (k, 12, 3)."""
    front, back = body[:, :6], body[:, 6:]
    return _unit(np.concatenate([np.roll(front, -1, axis=1) - front, back - front], axis=1))


def _face_normals(body):
    """Unit normals (k, 7, 3) of the front face and the 6 side faces of bodies (k, 12, 3); zero for flat sides."""
    front, back = body[:, :6], body[:, 6:]
    cap = np.cross(front[:, 2] - front[:, 0], front[:, 4] - front[:, 0])[:, None]
    following = np.roll(np.arange(6), -1)
    sides = np.cross(_unit(back[:, following] - front), _unit(back - front[:, following]))   # quad diagonals
    return _unit(np.concatenate([_unit(cap), sides], axis=1))


def fiducial_hexagons(fiducials, side: float, surface: Surface) -> np.ndarray:
    """Corners (n, 6, 3) of flat fiducial hexagons tangent to `surface` at their centres.

    Parameters
    ----------
    fiducials : array (n, 2)
        Centres in the plane of the plate (mm).
    side : float
        Side of the hexagons (mm). Their corners point at 0°, 60°, ... from the x axis, so that their flats face
        the module corners around them.
    surface : Surface

    Returns
    -------
    array (n, 6, 3)
    """
    fiducials = np.asarray(fiducials, dtype=float)
    angles = np.radians(np.arange(0, 360, 60))
    offsets = side * np.column_stack([np.cos(angles), np.sin(angles), np.zeros(6)])
    centres = np.column_stack([fiducials, surface.z(fiducials)])
    return centres[:, None] + np.einsum("nij,vj->nvi", _rotation_to(surface.normal(fiducials)), offsets)


def body_clearances(fp) -> tuple[np.ndarray, np.ndarray]:
    """Neighbouring module pairs of a focal plane and the clearance between their bodies (see `FocalPlane.clearances`)."""
    module = fp.module
    if module.body_length is None:
        raise ValueError("the module has no body: set body_length (mm) in the module section of the configuration")
    body = _module_bodies(fp)
    widest = max(module.side, module.body_back_side or 0.0)
    pairs = neighbour_pairs(fp.centres, 2 * widest / np.sqrt(3) + 2 * fp.paving.group_gap)   # modules sharing a corner
    return pairs, clearance(body[pairs[:, 0]], body[pairs[:, 1]])


def _module_bodies(fp) -> np.ndarray:
    """Bodies (n, 12, 3) of the modules of a focal plane whose module has a body length."""
    module = fp.module
    scale = 1.0 if module.body_back_side is None else module.body_back_side / module.side
    plate = outlines(fp.corners, fp.paving.corner_cut, module.height)
    return bodies(plate, fp.centres, fp.normals, module.body_length, scale)


def scene_data(fp, mesh: int = 24) -> dict:
    """Everything the viewer draws and prints, as plain lists (mm, and µm for heights against the surface).

    Parameters
    ----------
    fp : FocalPlane
    mesh : int, optional
        The defocus colours are drawn on mesh² triangles per module.

    Returns
    -------
    dict
    """
    import llplot

    from .focalplane import NEED_RADIUS, describe

    module, r = fp.module, fp.paving.diameter / 2
    bary = triangle_mesh(mesh)
    defocus = 1e3 * fp.defocus_at(bary.mean(axis=1))
    tips = on_modules(fp.corners, module.positioners)
    tips[..., 2] += fp.lift
    radius, angle = np.meshgrid(np.linspace(0, r, 41), np.radians(np.arange(0, 361, 5)), indexing="ij")
    grid = np.stack([radius * np.cos(angle), radius * np.sin(angle)], axis=-1)
    data = {
        "description": fp.description,
        "alignment": fp.alignment,
        "strategy": fp.strategy,
        "alignments": {name: describe(name, fp.sphere_radius, fp.fit_over) for name in ALIGNMENTS},
        "unavailable": [name for name in NEED_RADIUS if fp.sphere_radius is None],
        "surface_type": fp.surface.to_dict()["type"],
        "sphere_radius": fp.sphere_radius,
        "shift_surface": _rounded(1e3 * fp.shift_from_surface, 2),
        "shift_sphere": None if fp.sphere_radius is None else _rounded(1e3 * fp.shift_from_sphere, 2),
        "diameter": fp.paving.diameter,
        "tolerance": 1e3 * fp.tolerance,
        "plates": _rounded(outlines(fp.corners, fp.paving.corner_cut, module.height), 3),
        "corners": _rounded(fp.corners, 3),
        "limits": _rounded(1 - fp.paving.corner_cut / module.height, 6),   # largest weight on each corner, as `uncut`
        "backs": None,
        "centres": _rounded(fp.centres, 3),
        "normals": _rounded(fp.normals, 6),
        "tips": _rounded(tips, 2),
        "patrol_radius": module.patrol_radius,
        "fiducials": _rounded(fiducial_hexagons(fp.paving.fiducials, fp.paving.fiducial_side, fp.surface), 3),
        "surface": _rounded(np.concatenate([grid, fp.surface.z(grid)[..., None]], axis=-1), 3),
        "mesh": _rounded(bary, 6),
        "defocus": _rounded(defocus, 1),
        "limit": float(np.nanmax(np.abs(defocus))),
        "colours": list(llplot.DIVERGING),
        "distance": _rounded(fp.centre_distance, 1),
        "tilt": _rounded(np.degrees(fp.tilt), 3),
        "worst": _rounded(1e3 * fp.worst_per_module(), 1),
        "pairs": [],
        "clearance": [],
    }
    if module.body_length is not None:
        pairs, gaps = body_clearances(fp)
        data.update(backs=_rounded(_module_bodies(fp)[:, 6:], 3), pairs=pairs.tolist(), clearance=_rounded(gaps, 4))
    return data


def _rounded(values, decimals: int) -> list:
    """`values` rounded, as nested lists, with None for NaN (and 0 for -0)."""
    values = np.round(np.asarray(values, dtype=float), decimals) + 0.0
    if not np.isnan(values).any():
        return values.tolist()
    out = values.astype(object)
    out[np.isnan(values)] = None
    return out.tolist()


def scene_json(fp, mesh: int = 24) -> str:
    """`scene_data` as compact JSON, safe to inline in a <script> element."""
    return json.dumps(scene_data(fp, mesh), separators=(",", ":")).replace("</", "<\\/")


def write_viewer(fp, path, mesh: int = 24):
    """Write the viewer of `fp` as one HTML file holding three.js, the data and the viewer script (see `FocalPlane.view`)."""
    from .plotting import figure_path

    path = figure_path(path, ".html")
    data = scene_json(fp, mesh)
    package = files("focalplane")
    html = package.joinpath(TEMPLATE).read_text(encoding="utf-8")
    html = html.replace("__FOCALPLANE_DATA__", data).replace("__THREE_JS__", package.joinpath(THREE_JS).read_text(
        encoding="utf-8"))
    path.write_text(html, encoding="utf-8")
    return path
