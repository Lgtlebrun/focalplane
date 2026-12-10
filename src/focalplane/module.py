"""Geometry of one flat triangular module and the fibre positioners it holds.

Points inside a module are given by their barycentric weights (λ0, λ1, λ2) on its 3 corners: the point is
λ0 V0 + λ1 V1 + λ2 V2. The same weights then describe the point on every module, whatever its orientation on the
plate; since the modules are equilateral triangles of the same side, distances computed in the module's own frame
hold on every module. All lengths in mm.
"""
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Module:
    """Flat equilateral triangular module and its fibre positioners.

    The positioner centres lie on a triangular grid with `positioners_per_side` places along each side, spaced by
    `positioner_pitch` and centred in the module. The 3 corner places are left empty (the fiducials sit there), so
    11 places per side give 63 positioners. The patrol discs of the outer positioners can reach a little past the
    module edge (0.19 mm for MUST); points are only taken inside the module.

    Parameters
    ----------
    side : float
        Side of the module (mm).
    positioner_pitch : float
        Distance between neighbouring positioner centres (mm).
    positioners_per_side : int
        Number of grid places along a side, corners included.
    patrol_radius : float
        Radius (mm) of the disc each fibre can reach around its positioner centre.
    body_length : float, optional
        Length (mm) of the module body behind the plate, along the module's normal; None for no body (the 3D view
        then shows the plates only and there is no collision check).
    body_back_side : float, optional
        Side (mm) the body's triangle would have at its back end, before the fiducial cuts: a body wider (or
        narrower) at the back than at the plate. None for a straight body of the module's side.

    Examples
    --------
    >>> module = Module(side=73.8, positioner_pitch=6.2, positioners_per_side=11, patrol_radius=3.6)
    >>> len(module.positioners)
    63
    """

    side: float
    positioner_pitch: float
    positioners_per_side: int
    patrol_radius: float
    body_length: float | None = None
    body_back_side: float | None = None

    def __post_init__(self):
        grid = (self.positioners_per_side - 1) * self.positioner_pitch
        if grid > self.side:
            raise ValueError(f"the positioner grid ({self.positioners_per_side - 1} pitches of {self.positioner_pitch} "
                             f"mm = {grid:g} mm) is wider than the module side ({self.side} mm): give fewer "
                             f"positioners per side or a smaller pitch")
        for name in ("patrol_radius", "body_length", "body_back_side"):
            value = getattr(self, name)
            if value is not None and value <= 0:
                raise ValueError(f"{name} must be positive (mm), got {value}")

    @property
    def height(self) -> float:
        """Height of the triangle, from a corner to the opposite side (mm)."""
        return self.side * np.sqrt(3) / 2

    @property
    def corners(self) -> np.ndarray:
        """Corners (3, 2) of the module in its own frame (mm): centre at the origin, first corner on +y."""
        r = self.side / np.sqrt(3)
        angles = np.radians([90, 210, 330])
        return r * np.column_stack([np.cos(angles), np.sin(angles)])

    @property
    def positioners(self) -> np.ndarray:
        """Barycentric weights (P, 3) of the positioner centres."""
        n = self.positioners_per_side
        i, j = np.meshgrid(np.arange(n), np.arange(n), indexing="ij")
        on = i + j <= n - 1
        grid = np.column_stack([i[on], j[on], n - 1 - i[on] - j[on]]) / (n - 1)
        grid = grid[grid.max(axis=1) < 1]                        # corner places left empty
        scale = (n - 1) * self.positioner_pitch / self.side       # side of the positioner grid / side of the module
        return 1 / 3 + scale * (grid - 1 / 3)

    def local(self, bary) -> np.ndarray:
        """Coordinates (..., 2) in the module's own frame (mm) of the points with barycentric weights `bary` (..., 3)."""
        return np.asarray(bary, dtype=float) @ self.corners

    def patrol_pairs(self, points) -> tuple[np.ndarray, np.ndarray]:
        """Every (positioner, point) pair with the point inside the positioner's patrol disc.

        Parameters
        ----------
        points : array (T, 3)
            Barycentric weights of the points.

        Returns
        -------
        positioner, point : array of int
            Indices of the positioner and of the point of each pair.
        """
        distance = np.linalg.norm(self.local(points)[None] - self.local(self.positioners)[:, None], axis=-1)
        return np.nonzero(distance <= self.patrol_radius)

    def nearest_positioner(self, points) -> np.ndarray:
        """Index (T,) of the positioner whose centre is nearest to each point (barycentric weights (T, 3))."""
        distance = np.linalg.norm(self.local(points)[None] - self.local(self.positioners)[:, None], axis=-1)
        return np.argmin(distance, axis=0)

    def uncut(self, points, corner_cut) -> np.ndarray:
        """Which points lie outside the corners cut by the fiducials, on every module.

        Parameters
        ----------
        points : array (T, 3)
            Barycentric weights of the points.
        corner_cut : array (n, 3)
            Depth of the cut at each corner of each module (mm), measured from the corner along its median. The
            cut line is parallel to the opposite side.

        Returns
        -------
        array of bool (n, T)
        """
        limit = 1 - np.asarray(corner_cut, dtype=float) / self.height
        return np.all(np.asarray(points)[None] <= limit[:, None, :], axis=-1)

    def plot(self, figpath=None, corner_cut=None, mesh: int | None = None, ax=None):
        """Top view of the module in its own frame: outline, positioner centres and their patrol discs.

        Parameters
        ----------
        figpath : str or Path, optional
            Save the figure there (PDF when the path has no suffix).
        corner_cut : array (3,), optional
            Depth (mm) of the fiducial cut at each corner, measured from the corner along its median; the cut
            corners are shaded.
        mesh : int, optional
            Also draw the mesh of mesh² equal triangles.
        ax : matplotlib.axes.Axes, optional
            Draw there instead of on a new figure.

        Returns
        -------
        fig, ax
        """
        import llplot
        import matplotlib.pyplot as plt
        from matplotlib.collections import PatchCollection, PolyCollection
        from matplotlib.patches import Circle, Patch, Polygon

        from .plotting import save

        fig, ax = plt.subplots(figsize=(5, 4.6)) if ax is None else (ax.figure, ax)
        corners, colour = self.corners, llplot.CATEGORICAL[0]
        handles = []
        if mesh:
            ax.add_collection(PolyCollection(self.local(triangle_mesh(mesh)), facecolor="none", edgecolor="0.85",
                                             linewidth=0.3))
        if corner_cut is not None:
            b = np.asarray(corner_cut, dtype=float) / self.height
            for k in range(3):
                ends = [(1 - b[k]) * corners[k] + b[k] * corners[other] for other in range(3) if other != k]
                ax.add_patch(Polygon([corners[k], *ends], facecolor=llplot.MUTED, alpha=0.5, edgecolor="none"))
            handles.append(Patch(facecolor=llplot.MUTED, alpha=0.5, label="fiducial cut"))
        ax.add_patch(Polygon(corners, closed=True, fill=False, edgecolor=llplot.INK, linewidth=1.2))
        centres = self.local(self.positioners)
        ax.add_collection(PatchCollection([Circle(c, self.patrol_radius) for c in centres], facecolor=colour,
                                          alpha=0.15, edgecolor=colour, linewidth=0.5))
        handles.append(Patch(facecolor=colour, alpha=0.15, edgecolor=colour, label="patrol disc"))
        (dots,) = ax.plot(*centres.T, "o", color=colour, markersize=2.5, label="positioner centre")
        handles.append(dots)
        ax.set_aspect("equal")
        ax.set_xlim(corners[:, 0].min() - 3, corners[:, 0].max() + 3)
        ax.set_ylim(corners[:, 1].min() - 3, corners[:, 1].max() + 3)
        ax.set_xlabel("x in the module (mm)")
        ax.set_ylabel("y in the module (mm)")
        ax.legend(handles=handles, loc="upper left")
        save(fig, figpath)
        return fig, ax


def triangle_mesh(k: int) -> np.ndarray:
    """Barycentric weights (k², 3 corners, 3) of the k² equal triangles that cut a triangle into k parts per side."""
    bary = lambda i, j: np.array([1 - (i + j) / k, i / k, j / k])  # noqa: E731
    up = [[bary(i, j), bary(i + 1, j), bary(i, j + 1)] for i in range(k) for j in range(k - i)]
    down = [[bary(i + 1, j), bary(i + 1, j + 1), bary(i, j + 1)] for i in range(k - 1) for j in range(k - 1 - i)]
    return np.array(up + down)
