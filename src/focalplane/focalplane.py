"""A populated focal plane, built from a configuration file, and the defocus of its fibres.

The intrinsic defocus is the height of a fibre tip above the focal surface, along the optical axis, at every point
its fibre can reach: δ(q) = plate height at q + lift of the positioner - surface height at q. It is evaluated at the
centres of a mesh of equal triangles on each module, leaving out the corners cut by the fiducials. All lengths and
heights in mm.
"""
from dataclasses import dataclass, field

import numpy as np

from .module import Module, triangle_mesh
from .populate import ALIGNMENTS, Paving, normals, on_modules, semi_frameless
from .surface import Asphere, Surface, best_fit_sphere, surface_from_dict

FIT_OVER = ("module", "patrol_discs")
SECTIONS = ("surface", "module", "paving")


@dataclass
class FocalPlane:
    """Modules populated on a focal surface, and the defocus of their fibres.

    Parameters
    ----------
    surface : Surface
        The focal surface.
    module : Module
    paving : Paving
        Layout of the modules on the plate, e.g. from `semi_frameless`.
    tolerance : float
        Focus tolerance along the optical axis, ± mm.
    alignment : str, optional
        How the modules and their positioners follow the surface, one of `populate.ALIGNMENTS`: "tangent",
        "best_height", "own_sphere", "tangent_sphere" or "common_sphere" (see the functions of the same name).
    fit_over : {"module", "patrol_discs"}, optional
        Points the least-squares fits of the alignment use: every mesh triangle of a module outside the fiducial
        cuts once, or once for each patrol disc that contains it.
    sphere_radius : float, optional
        Sphere radius (mm) for "tangent_sphere" and "common_sphere".
    mesh : int, optional
        Each module is cut into mesh² equal triangles; the defocus is computed at their centres.

    Examples
    --------
    >>> fp = FocalPlane.from_config("configs/must.yaml")
    >>> fp.summary()
    >>> flat = dataclasses.replace(fp, alignment="best_height")
    >>> fp.plot_worst_vs_radius("figures/worst", others={"flat module": flat})
    """

    surface: Surface
    module: Module
    paving: Paving = field(repr=False)
    tolerance: float
    alignment: str = "tangent"
    fit_over: str = "module"
    sphere_radius: float | None = None
    mesh: int = 64
    corners: np.ndarray = field(init=False, repr=False)
    lift: np.ndarray = field(init=False, repr=False)
    spheres: np.ndarray | None = field(init=False, repr=False)
    points: np.ndarray = field(init=False, repr=False)
    kept: np.ndarray = field(init=False, repr=False)
    pairs: tuple = field(init=False, repr=False)

    def __post_init__(self):
        if self.alignment not in ALIGNMENTS:
            raise ValueError(f"unknown alignment '{self.alignment}': choose one of {', '.join(ALIGNMENTS)}")
        if self.fit_over not in FIT_OVER:
            raise ValueError(f"unknown fit_over '{self.fit_over}': choose one of {', '.join(FIT_OVER)}")
        self.points = triangle_mesh(self.mesh).mean(axis=1)
        self.kept = self.module.uncut(self.points, self.paving.corner_cut)
        self.pairs = self.module.patrol_pairs(self.points)
        weights = self.kept.astype(float)
        if self.fit_over == "patrol_discs":
            weights *= np.bincount(self.pairs[1], minlength=len(self.points))
        placed = ALIGNMENTS[self.alignment](self.paving, self.surface, self.module, self.points, weights,
                                            self.sphere_radius)
        self.corners, self.lift, self.spheres = placed.corners, placed.lift, placed.spheres

    @classmethod
    def from_dict(cls, config: dict) -> "FocalPlane":
        """Focal plane from a configuration dictionary.

        Parameters
        ----------
        config : dict
            Section "surface" holds the surface "type" (a key of `surface.SURFACES`) and the arguments of that
            class; sections "module" and "paving" hold the arguments of `Module` and `semi_frameless`; the other
            keys are arguments of `FocalPlane` ("tolerance" is required).

        Returns
        -------
        FocalPlane
        """
        missing = [key for key in (*SECTIONS, "tolerance") if key not in config]
        if missing:
            raise ValueError(f"the configuration misses {', '.join(missing)}")
        module = Module(**config["module"])
        settings = {key: value for key, value in config.items() if key not in SECTIONS}
        return cls(surface_from_dict(config["surface"]), module, semi_frameless(module, **config["paving"]), **settings)

    @classmethod
    def from_config(cls, path) -> "FocalPlane":
        """Focal plane from a YAML configuration file (see `from_dict` and configs/must.yaml)."""
        import yaml

        with open(path) as f:
            return cls.from_dict(yaml.safe_load(f))

    # geometry

    @property
    def n_modules(self) -> int:
        return len(self.corners)

    @property
    def centres(self) -> np.ndarray:
        """Centre (n, 3) of each module plate (mm)."""
        return self.corners.mean(axis=1)

    @property
    def centre_distance(self) -> np.ndarray:
        """Distance (n,) of each module centre from the optical axis (mm)."""
        return np.hypot(self.centres[:, 0], self.centres[:, 1])

    @property
    def normals(self) -> np.ndarray:
        """Unit normal (n, 3) of each module plate, pointing towards +z."""
        return normals(self.corners)

    @property
    def tilt(self) -> np.ndarray:
        """Angle (n,) between each module's normal and the optical axis (rad)."""
        return np.arccos(self.normals[:, 2])

    @property
    def positioners(self) -> np.ndarray:
        """Positioner centres (n, P, 3) on the module plates (mm)."""
        return on_modules(self.corners, self.module.positioners)

    def triangles(self) -> np.ndarray:
        """Corners (n, T, 3, 3) of the mesh triangles on every module (mm)."""
        return np.einsum("tvw,mwk->mtvk", triangle_mesh(self.mesh), self.corners)

    # defocus

    def plate_defocus(self) -> np.ndarray:
        """Plate - surface height (n, T) in mm at each mesh triangle centre; NaN in the fiducial cuts."""
        q = on_modules(self.corners, self.points)
        return np.where(self.kept, q[..., 2] - self.surface.z(q[..., :2]), np.nan)

    def fibre_defocus(self) -> np.ndarray:
        """Fibre tip - surface height (n, pairs) in mm, for every (positioner, mesh triangle in its patrol disc).

        The pairs are `self.pairs`; NaN for triangles in the fiducial cuts.
        """
        positioner, point = self.pairs
        q = on_modules(self.corners, self.points[point])
        dz = q[..., 2] + self.lift[:, positioner] - self.surface.z(q[..., :2])
        return np.where(self.kept[:, point], dz, np.nan)

    def defocus_map(self) -> np.ndarray:
        """Fibre tip - surface height (n, T) in mm at each mesh triangle, for the nearest positioner.

        NaN where no fibre reaches and in the fiducial cuts.
        """
        nearest = self.module.nearest_positioner(self.points)
        reached = np.zeros(len(self.points), dtype=bool)
        reached[self.pairs[1]] = True
        q = on_modules(self.corners, self.points)
        dz = q[..., 2] + self.lift[:, nearest] - self.surface.z(q[..., :2])
        return np.where(self.kept & reached, dz, np.nan)

    def worst_per_module(self) -> np.ndarray:
        """Largest |fibre tip - surface height| (n,) in each module, over its patrol discs (mm)."""
        return np.nanmax(np.abs(self.fibre_defocus()), axis=1)

    def summary(self) -> dict:
        """Fibre tip - surface height over all patrol discs.

        Returns
        -------
        dict
            "worst": largest |tip - surface| (mm), "rms": root mean square (mm), "within": fraction of the
            (positioner, triangle) pairs inside ± tolerance.
        """
        dz = self.fibre_defocus()
        dz = np.abs(dz[~np.isnan(dz)])
        return {"worst": float(dz.max()), "rms": float(np.sqrt(np.mean(dz**2))),
                "within": float(np.mean(dz <= self.tolerance))}

    @property
    def description(self) -> str:
        """The alignment in plain words, for legends."""
        text = {
            "tangent": "flat module, tangent at its centre",
            "best_height": "flat module, best height",
            "own_sphere": "positioners on the module's own sphere",
            "tangent_sphere": f"positioners on a {(self.sphere_radius or 0) / 1e3:.2f} m sphere, best height",
            "common_sphere": f"positioners on one {(self.sphere_radius or 0) / 1e3:.2f} m sphere",
        }[self.alignment]
        if self.fit_over == "patrol_discs" and self.alignment != "tangent":
            text += ", fit on the patrol discs"
        return text

    # plots

    def plot_module(self, m: int | None = None, figpath=None):
        """Top view of module `m` (default: the one nearest the plate centre) with its own fiducial cuts.

        Parameters
        ----------
        m : int, optional
            Index of the module.
        figpath : str or Path, optional
            Save the figure there (PDF when the path has no suffix).

        Returns
        -------
        fig, ax
        """
        m = int(np.argmin(self.centre_distance)) if m is None else m
        return self.module.plot(figpath, corner_cut=self.paving.corner_cut[m])

    def plot_layout(self, figpath=None):
        """Top view of the plate: modules coloured by their tilt from the optical axis, and the fiducials.

        Parameters
        ----------
        figpath : str or Path, optional
            Save the figure there (PDF when the path has no suffix).

        Returns
        -------
        fig, ax
        """
        import llplot
        import matplotlib.pyplot as plt
        from matplotlib.collections import PolyCollection

        from .plotting import SEQUENTIAL, save

        fig, ax = plt.subplots(figsize=(6.5, 5.5))
        modules = PolyCollection(self.corners[..., :2], array=np.degrees(self.tilt), cmap=SEQUENTIAL, edgecolor="none")
        modules.set_clim(0, None)
        ax.add_collection(modules)
        ax.plot(*self.paving.fiducials.T, "o", color=llplot.INK2, markersize=1.5, label="fiducial")
        self._plate(ax)
        ax.legend(loc="upper right")
        fig.colorbar(modules, ax=ax, label="module tilt from the optical axis (deg)")
        save(fig, figpath)
        return fig, ax

    def plot_defocus(self, figpath=None, kind: str = "fibres", zoom: bool = False):
        """Map of the defocus over the plate.

        Parameters
        ----------
        figpath : str or Path, optional
            Save the figure there (PDF when the path has no suffix).
        kind : {"fibres", "plate"}, optional
            "fibres": fibre tip - surface height of the nearest positioner, where a fibre reaches (`defocus_map`);
            "plate": plate - surface height over the whole module (`plate_defocus`).
        zoom : bool, optional
            Add a panel, left, on the module with the largest gap and its neighbour above or below.

        Returns
        -------
        fig, ax or fig, (ax_zoom, ax)
        """
        import matplotlib.pyplot as plt
        from matplotlib.collections import PolyCollection
        from matplotlib.patches import ConnectionPatch

        from .plotting import DIVERGING, save

        if kind == "fibres":
            values, label = self.defocus_map(), "fibre tip - surface height (µm), nearest positioner"
        elif kind == "plate":
            values, label = self.plate_defocus(), "module - surface height (µm)"
        else:
            raise ValueError(f"unknown kind '{kind}': choose fibres or plate")
        values = 1e3 * values
        xy = np.einsum("tvw,mwk->mtvk", triangle_mesh(self.mesh), self.corners[..., :2])
        shown = ~np.isnan(values)
        lim = np.nanmax(np.abs(values))

        def draw(ax, modules):
            selected = shown & np.isin(np.arange(self.n_modules), modules)[:, None]
            cells = PolyCollection(xy[selected], array=values[selected], cmap=DIVERGING, edgecolor="face",
                                   linewidth=0.2, rasterized=True)
            cells.set_clim(-lim, lim)
            ax.add_collection(cells)
            ax.set_aspect("equal")
            ax.set_xlabel("x (mm)")
            ax.set_ylabel("y (mm)")
            return cells

        if not zoom:
            fig, ax = plt.subplots(figsize=(7, 6))
            cells = draw(ax, np.arange(self.n_modules))
            self._plate(ax)
            fig.colorbar(cells, ax=ax, label=label)
            save(fig, figpath)
            return fig, ax

        centres = self.centres[:, :2]
        worst = np.argmax(np.nanmax(np.abs(values), axis=1))
        distance = np.hypot(*(centres - centres[worst]).T)
        neighbours = np.nonzero((distance > 0) & (distance < 0.8 * self.module.side))[0]
        neighbour = neighbours[np.argmax(np.abs(centres[neighbours, 1] - centres[worst, 1]))]  # a tall zoom
        box = self.corners[[worst, neighbour], :, :2].reshape(-1, 2)
        lo, hi = box.min(axis=0) - 5, box.max(axis=0) + 5
        in_box = np.nonzero(np.all((centres > lo - self.module.side) & (centres < hi + self.module.side), axis=1))[0]
        aspect = (hi - lo)[1] / (hi - lo)[0]
        fig, (ax_zoom, ax) = plt.subplots(1, 2, figsize=(4.6 * (1 + 1 / aspect) + 2.4, 5.6),
                                          width_ratios=[1 / aspect, 1])
        cells = draw(ax, np.arange(self.n_modules))
        draw(ax_zoom, in_box)
        if kind == "fibres":
            ax_zoom.plot(*self.positioners[in_box][..., :2].reshape(-1, 2).T, "o", color="k", markersize=1.5)
        self._plate(ax)
        ax_zoom.set_xlim(lo[0], hi[0])
        ax_zoom.set_ylim(lo[1], hi[1])
        ax.indicate_inset([*lo, *(hi - lo)], edgecolor="k")
        for y in (lo[1], hi[1]):                    # the zoom's right corners to the box's left ones
            fig.add_artist(ConnectionPatch((hi[0], y), (lo[0], y), "data", axesA=ax_zoom, axesB=ax, color="k", alpha=0.5))
        fig.colorbar(cells, cax=ax.inset_axes([1.04, 0, 0.04, 1]), label=label)
        save(fig, figpath)
        return fig, (ax_zoom, ax)

    def plot_worst_vs_radius(self, figpath=None, others: dict | None = None, label: str | None = None):
        """Largest fibre tip - surface gap in each module against the distance of its centre from the plate centre.

        Parameters
        ----------
        figpath : str or Path, optional
            Save the figure there (PDF when the path has no suffix).
        others : dict, optional
            Other focal planes on the same axes, `{label: FocalPlane}`.
        label : str, optional
            Legend label of this focal plane (default: its `description`).

        Returns
        -------
        fig, ax
        """
        import matplotlib.pyplot as plt

        from .plotting import colours_for, save

        planes = {label or self.description: self, **(others or {})}
        fig, ax = plt.subplots(figsize=(6, 4))
        top = self.tolerance
        for (name, plane), colour in zip(planes.items(), colours_for([p.alignment for p in planes.values()])):
            worst = plane.worst_per_module()
            ax.plot(plane.centre_distance, 1e3 * worst, "o", color=colour, markersize=4, label=name)
            top = max(top, worst.max())
        ax.axhline(1e3 * self.tolerance, color="0.5", linestyle="--", linewidth=1,
                   label=f"tolerance (±{1e3 * self.tolerance:.0f} µm)")
        ax.set_xlim(0, self.paving.diameter / 2)
        ax.set_ylim(0, 1.6e3 * top)                                     # room for the legend above the points
        ax.set_xlabel("distance of the module centre from the plate centre (mm)")
        ax.set_ylabel("largest fibre tip - surface height gap\nwithin the patrol discs (µm)")
        ax.legend(loc="upper left")
        save(fig, figpath)
        return fig, ax

    def plot_sphere_radii(self, figpath=None):
        """Radius of each module's sphere against its distance from the plate centre.

        For an `Asphere`, its radii of curvature along the plate radius and around the axis are drawn too.

        Parameters
        ----------
        figpath : str or Path, optional
            Save the figure there (PDF when the path has no suffix).

        Returns
        -------
        fig, ax
        """
        import matplotlib.pyplot as plt

        from .plotting import ALIGNMENT_COLOURS, CURVATURE_COLOURS, save

        if self.spheres is None:
            raise ValueError(f"alignment '{self.alignment}' has no spheres: use own_sphere, tangent_sphere or "
                             f"common_sphere")
        r_max = self.paving.diameter / 2
        plate_radius, _ = best_fit_sphere(self.surface, r_max)
        radii = self.spheres[:, 3]
        fig, ax = plt.subplots(figsize=(6, 4))
        if isinstance(self.surface, Asphere):
            r = np.linspace(1, r_max, 500)
            along, around = self.surface.curvature_radii(r)
            ax.plot(r, along / 1e3, color=CURVATURE_COLOURS["along"], marker="", label="asphere, along the plate radius")
            ax.plot(r, around / 1e3, color=CURVATURE_COLOURS["around"], marker="", label="asphere, around the axis")
        ax.plot(self.centre_distance, radii / 1e3, "o", color=ALIGNMENT_COLOURS[self.alignment], markersize=4,
                label="sphere of each module")
        ax.axhline(plate_radius / 1e3, color="k", linestyle="--", linewidth=1, label="best-fit sphere of the whole plate")
        ax.set_xlim(0, r_max)
        ax.set_ylim(0.8 * min(radii.min(), plate_radius) / 1e3, 1.5 * max(radii.max(), plate_radius) / 1e3)
        ax.set_xlabel("distance from the plate centre (mm)")
        ax.set_ylabel("radius of curvature (m)")
        ax.legend(loc="upper left")
        save(fig, figpath)
        return fig, ax

    def _plate(self, ax):
        """Plate outline, equal axes and limits around the plate."""
        from matplotlib.patches import Circle

        r = self.paving.diameter / 2
        ax.add_patch(Circle((0, 0), r, fill=False, edgecolor="0.3", linewidth=1))
        ax.set_aspect("equal")
        ax.set_xlim(-r - 20, r + 20)
        ax.set_ylim(-r - 20, r + 20)
        ax.set_xlabel("x (mm)")
        ax.set_ylabel("y (mm)")
