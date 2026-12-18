"""Populating a focal plane: lay the modules out on the plate, then make them follow the focal surface.

The layout is drawn in the plane of the plate (x, y). Each module is then placed as a rigid flat triangle of its
true side, tangent to a surface at its centre, and an alignment strategy sets its height and the height of its
positioners. All lengths and heights in mm, heights along the optical axis z.

A positioner's *lift* is the height (along z) of its fibre-tip plane above the module plate: the fibre tip, reaching
a point q of the patrol disc, sits at the plate height at q plus the lift. The tips move in a plane parallel to the
module. A positive lift raises the tips towards the incoming light (+z, see `surface`).
"""
import warnings
from dataclasses import dataclass, field

import numpy as np

from .module import Module
from .surface import Asphere, Surface, fit_sphere, sphere_z

EZ = np.array([0.0, 0.0, 1.0])
CENTRES = ("vertex", "module")
OLD_NAMES = {"best_height": "flat_lsq_height", "own_sphere": "module_sphere_fit",
             "tangent_sphere": "fixed_radius_sphere", "common_sphere": "axial_sphere"}


@dataclass(frozen=True, eq=False)
class Paving:
    """Modules laid out in the plane of the plate (x, y), before they follow the focal surface.

    Made by `semi_frameless`; it keeps that function's arguments, so that it can be written back to a configuration.

    Parameters
    ----------
    diameter : float
        Diameter of the plate (mm); every module lies fully inside it.
    inner_gap, group_gap : float
        Spacing between the modules of a group of 4 and between neighbouring groups (mm): the distance between
        facing module edges, in the plane of the plate, before the modules follow the surface.
    fiducial_side : float
        Side of the fiducial hexagons (mm).
    centre : {"vertex", "module"}
        What sits at the plate centre.
    vertices : array (n, 3, 2)
        Corners of each module (mm).
    fiducials : array (n_fid, 2)
        Centres of the fiducial hexagons (mm).
    corner_cut : array (n, 3)
        Depth (mm) cut by the fiducials into each module corner, measured from the corner along its median.
    """

    diameter: float
    inner_gap: float
    group_gap: float
    fiducial_side: float
    centre: str
    vertices: np.ndarray = field(repr=False)
    fiducials: np.ndarray = field(repr=False)
    corner_cut: np.ndarray = field(repr=False)

    def to_dict(self) -> dict:
        """The arguments of `semi_frameless` that rebuild the paving, apart from the module."""
        return {"diameter": float(self.diameter), "inner_gap": float(self.inner_gap),
                "group_gap": float(self.group_gap), "fiducial_side": float(self.fiducial_side), "centre": self.centre}

    @property
    def centres(self) -> np.ndarray:
        """Centre (n, 2) of each module (mm)."""
        return self.vertices.mean(axis=1)

    @property
    def margin(self) -> float:
        """Distance (mm) from the outermost module corner to the plate edge."""
        return self.diameter / 2 - np.hypot(self.vertices[..., 0], self.vertices[..., 1]).max()


def semi_frameless(module: Module, diameter: float, inner_gap: float, group_gap: float, fiducial_side: float,
                   centre: str = "vertex") -> Paving:
    """Semi-frameless paving: groups of 4 modules on a triangular lattice, cut to the plate.

    A group is a triangle made of 3 corner modules and an inverted middle one, `inner_gap` apart. The groups tile a
    triangular lattice, `group_gap` apart. Only the modules fully inside the plate are kept. A fiducial hexagon
    sits wherever 6 module corners meet, its flats facing the modules, and cuts each of these corners along a line
    parallel to the opposite side.

    Parameters
    ----------
    module : Module
    diameter : float
        Diameter of the plate (mm).
    inner_gap : float
        Spacing between the modules of a group, edge to edge in the plane of the plate (mm).
    group_gap : float
        Spacing between neighbouring groups, edge to edge in the plane of the plate (mm).
    fiducial_side : float
        Side of the fiducial hexagons (mm).
    centre : {"vertex", "module"}, optional
        What sits at the plate centre: a lattice vertex, where the corners of 6 groups meet, or the middle module
        of a group.

    Returns
    -------
    Paving
    """
    if centre not in CENTRES:
        raise ValueError(f"unknown centre '{centre}': choose one of {', '.join(CENTRES)}")
    a = module.side
    group = 2 * a + np.sqrt(3) * inner_gap                  # side of a group of 4
    pitch = group + np.sqrt(3) * group_gap                  # side of the group lattice
    e1, e2 = np.array([pitch, 0.0]), np.array([pitch / 2, pitch * np.sqrt(3) / 2])

    n = int(np.ceil(diameter / pitch)) + 2
    i, j = np.meshgrid(np.arange(-n, n + 1), np.arange(-n, n + 1), indexing="ij")
    i, j = i.ravel(), j.ravel()
    v = lambda di, dj: (i + di)[:, None] * e1 + (j + dj)[:, None] * e2  # noqa: E731
    cells = np.concatenate([np.stack([v(0, 0), v(1, 0), v(0, 1)], axis=1),          # up and down lattice triangles
                            np.stack([v(1, 0), v(1, 1), v(0, 1)], axis=1)])
    cell_centre = cells.mean(axis=1, keepdims=True)
    outline = cell_centre + (group / pitch) * (cells - cell_centre)                  # outline of each group
    corner_modules = [outline[:, [k]] + (a / group) * (np.roll(outline, -k, axis=1) - outline[:, [k]]) for k in range(3)]
    middle_module = cell_centre - (a / group) * (outline - cell_centre)
    offset = np.zeros(2) if centre == "vertex" else -(e1 + e2) / 3
    vertices = np.concatenate(corner_modules + [middle_module]) + offset
    vertices = vertices[np.hypot(vertices[..., 0], vertices[..., 1]).max(axis=1) <= diameter / 2]

    # fiducials on the half-size lattice, one at each module corner
    half = np.column_stack([e1, e2]) / 2
    ij = np.rint(np.linalg.solve(half, (vertices - offset).reshape(-1, 2).T))
    fiducial_of_corner = (half @ ij).T.reshape(vertices.shape) + offset
    fiducials = np.unique(np.round(fiducial_of_corner.reshape(-1, 2), 6), axis=0)
    inward = vertices.mean(axis=1, keepdims=True) - vertices
    inward /= np.linalg.norm(inward, axis=-1, keepdims=True)
    corner_cut = np.sqrt(3) * fiducial_side / 2 - ((vertices - fiducial_of_corner) * inward).sum(-1)
    return Paving(diameter=diameter, inner_gap=inner_gap, group_gap=group_gap, fiducial_side=fiducial_side,
                  centre=centre, vertices=vertices, fiducials=fiducials, corner_cut=corner_cut)


def tangent_corners(vertices, surface: Surface) -> np.ndarray:
    """Flat modules with their centre on `surface` and tangent to it there, side kept.

    Each module of the layout is turned about its centre by the smallest rotation that takes the optical axis to
    the surface normal at the centre.

    Parameters
    ----------
    vertices : array (n, 3, 2)
        Corners of the modules in the plane of the plate (mm).
    surface : Surface

    Returns
    -------
    array (n, 3, 3)
        Corners of the placed modules (mm).
    """
    vertices = np.asarray(vertices, dtype=float)
    centre_xy = vertices.mean(axis=1)
    centre = np.column_stack([centre_xy, surface.z(centre_xy)])
    offsets = np.concatenate([vertices - centre_xy[:, None], np.zeros(vertices.shape[:2] + (1,))], axis=-1)
    return centre[:, None] + np.einsum("mij,mvj->mvi", _rotation_to(surface.normal(centre_xy)), offsets)


def _rotation_to(n) -> np.ndarray:
    """Smallest rotations (..., 3, 3) taking the z axis to the unit vectors `n` (..., 3)."""
    x, y, c = n[..., 0], n[..., 1], n[..., 2]
    k = 1 / (1 + c)
    return np.stack([np.stack([1 - k * x * x, -k * x * y, x], axis=-1),
                     np.stack([-k * x * y, 1 - k * y * y, y], axis=-1),
                     np.stack([-x, -y, c], axis=-1)], axis=-2)


def normals(corners) -> np.ndarray:
    """Unit normal (n, 3) of each flat module (corners (n, 3, 3) in mm), pointing towards +z."""
    corners = np.asarray(corners, dtype=float)
    n = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
    n *= np.sign(n[:, 2:3])
    return n / np.linalg.norm(n, axis=-1, keepdims=True)


def on_modules(corners, bary) -> np.ndarray:
    """Points (n, T, 3) with barycentric weights `bary` (T, 3) on every module (corners (n, 3, 3)), in mm."""
    return np.einsum("tv,mvk->mtk", np.asarray(bary, dtype=float), np.asarray(corners, dtype=float))


@dataclass
class Alignment:
    """Modules and positioners placed on the focal surface.

    Parameters
    ----------
    corners : array (n, 3, 3)
        Corners of each flat module (mm).
    lift : array (n, P)
        Height (mm, along z) of each positioner's fibre-tip plane above its module plate.
    spheres : array (n, 4) or None
        The sphere each module's positioners follow, centre x, y, z and radius (mm); None for flat modules.
    """

    corners: np.ndarray
    lift: np.ndarray
    spheres: np.ndarray | None = None


# alignment strategies. Same arguments for all:
#   paving, surface (the focal surface), module, points (T, 3) barycentric weights of the points the fits use,
#   weights (n, T) how much each point counts in the least-squares fits, sphere_radius (mm) when needed.

def tangent(paving: Paving, surface: Surface, module: Module, points, weights, sphere_radius=None) -> Alignment:
    """Flat modules tangent to the surface at their centre; the fibre tips move in the module plate."""
    corners = tangent_corners(paving.vertices, surface)
    return Alignment(corners, np.zeros((len(corners), len(module.positioners))))


def flat_lsq_height(paving: Paving, surface: Surface, module: Module, points, weights, sphere_radius=None) -> Alignment:
    """Flat modules tangent at their centre, then moved along z to their least-squares height on the surface.

    The height minimises the weighted sum of (plate - surface)² over the points: minus the weighted mean of
    (plate - surface). The fibre tips move in the module plate.
    """
    corners = tangent_corners(paving.vertices, surface)
    q = on_modules(corners, points)
    shift = -_weighted_mean(q[..., 2] - surface.z(q[..., :2]), weights)
    return Alignment(corners + shift[:, None, None] * EZ, np.zeros((len(corners), len(module.positioners))))


def module_sphere_fit(paving: Paving, surface: Surface, module: Module, points, weights,
                      sphere_radius=None) -> Alignment:
    """Flat modules tangent at their centre; each positioner on its module's least-squares sphere.

    The sphere of a module (centre and radius free) minimises the weighted sum of (sphere - surface)² over the
    points; the fit starts from the surface's mean radius of curvature at the module centre, which must be positive
    (centre of curvature at +z).
    """
    corners = tangent_corners(paving.vertices, surface)
    centre, normal = corners.mean(axis=1), normals(corners)
    with np.errstate(divide="ignore"):
        start = surface.mean_curvature_radius(centre[:, :2])
    bad = np.flatnonzero(~np.isfinite(start) | (start <= 0))
    if len(bad):
        m = bad[0]
        raise ValueError(f"module_sphere_fit fits spheres with their centre at +z, but the surface is flat or curves the other "
                         f"way at {len(bad)} module centres, e.g. module {m}, {np.hypot(*centre[m, :2]):.0f} mm from "
                         f"the axis (mean radius of curvature {start[m]:.4g} mm)")
    q = on_modules(corners, points)
    z = surface.z(q[..., :2])
    spheres = np.array([fit_sphere(q[m, w > 0, :2], z[m, w > 0], np.r_[centre[m] + start[m] * normal[m], start[m]],
                                   weights=w[w > 0])
                        for m, w in enumerate(np.asarray(weights, dtype=float))])
    p = on_modules(corners, module.positioners)
    return Alignment(corners, sphere_z(p[..., :2], spheres[:, None]) - p[..., 2], spheres)


def tangent_spheres(corners, radius: float) -> np.ndarray:
    """Spheres (n, 4) of radius `radius` (mm) touching each flat module (corners (n, 3, 3)) at its centre.

    Each sphere's centre lies on the module normal, towards +z: centre x, y, z and radius (mm).
    """
    corners = np.asarray(corners, dtype=float)
    return np.column_stack([corners.mean(axis=1) + radius * normals(corners), np.full(len(corners), radius)])


def sphere_shift(spheres, corners, surface: Surface, points, weights) -> np.ndarray:
    """Shift (n,) along z that brings each module's sphere to its least-squares height on `surface` (mm).

    Minus the weighted mean of (sphere - surface) over the points of the module: the shift that minimises the
    weighted sum of (sphere - surface)².

    Parameters
    ----------
    spheres : array (n, 4)
        One sphere per module: centre x, y, z and radius (mm).
    corners : array (n, 3, 3)
        Corners of the modules (mm).
    surface : Surface
    points : array (T, 3)
        Barycentric weights of the points.
    weights : array (n, T)
        How much each point counts.

    Returns
    -------
    array (n,)
    """
    q = on_modules(corners, points)
    return -_weighted_mean(sphere_z(q[..., :2], np.asarray(spheres)[:, None]) - surface.z(q[..., :2]), weights)


def fixed_radius_sphere(paving: Paving, surface: Surface, module: Module, points, weights,
                        sphere_radius=None) -> Alignment:
    """Flat modules tangent at their centre; positioners on a sphere of radius `sphere_radius` per module.

    Each module's sphere touches its plate at the centre. Module and sphere are then moved together along z to the
    height that minimises the weighted sum of (sphere - surface)² over the points (`sphere_shift`).
    """
    radius = _need_radius(sphere_radius, "fixed_radius_sphere")
    corners = tangent_corners(paving.vertices, surface)
    spheres = tangent_spheres(corners, radius)
    shift = sphere_shift(spheres, corners, surface, points, weights)
    p = on_modules(corners, module.positioners)
    lift = sphere_z(p[..., :2], spheres[:, None]) - p[..., 2]
    spheres[:, 2] += shift
    return Alignment(corners + shift[:, None, None] * EZ, lift, spheres)


def axial_sphere(paving: Paving, surface: Surface, module: Module, points, weights, sphere_radius=None) -> Alignment:
    """One sphere of radius `sphere_radius` centred on the optical axis; modules tangent to it, positioners on it.

    The sphere is moved along z to the height that minimises the weighted sum of (sphere - surface)² over the
    points of all modules.
    """
    radius = _need_radius(sphere_radius, "axial_sphere")
    sphere = Asphere(radius)
    corners = tangent_corners(paving.vertices, sphere)
    q = on_modules(corners, points)
    shift = -_weighted_mean((sphere.z(q[..., :2]) - surface.z(q[..., :2])).ravel(), np.ravel(weights))
    p = on_modules(corners, module.positioners)
    spheres = np.tile([0.0, 0.0, radius + shift, radius], (len(corners), 1))
    return Alignment(corners + shift * EZ, sphere.z(p[..., :2]) - p[..., 2], spheres)


ALIGNMENTS = {
    "tangent": tangent,
    "flat_lsq_height": flat_lsq_height,
    "module_sphere_fit": module_sphere_fit,
    "fixed_radius_sphere": fixed_radius_sphere,
    "axial_sphere": axial_sphere,
}


def alignment_name(name: str) -> str:
    """The name of an alignment in `ALIGNMENTS`, with a warning when it is given by its old name.

    Parameters
    ----------
    name : str
        An alignment name, current or old (`OLD_NAMES`).

    Returns
    -------
    str
    """
    if name in OLD_NAMES:
        warnings.warn(f"alignment '{name}' is now called '{OLD_NAMES[name]}'; the old name will stop working",
                      DeprecationWarning, stacklevel=4)          # the line that made the FocalPlane
        return OLD_NAMES[name]
    if name not in ALIGNMENTS:
        raise ValueError(f"unknown alignment '{name}': choose one of {', '.join(ALIGNMENTS)}")
    return name


def _weighted_mean(values, weights, axis=-1):
    weights = np.asarray(weights, dtype=float)
    return (weights * values).sum(axis=axis) / weights.sum(axis=axis)


def _need_radius(sphere_radius, alignment: str) -> float:
    if sphere_radius is None:
        raise ValueError(f"alignment '{alignment}' needs sphere_radius (mm)")
    if sphere_radius <= 0:
        raise ValueError(f"alignment '{alignment}' needs a positive sphere_radius (mm), centre of curvature at +z like "
                         f"the focal surface; got {sphere_radius}")
    return float(sphere_radius)
