"""A populated focal plane, built from a configuration file, and the defocus of its fibres.

The defocus δ is the height of a fibre tip above the focal surface, along the optical axis, at a point its fibre
reaches: δ(q) = plate height at q + lift of the positioner - surface height at q. δ > 0 puts the tip in front of the
surface, towards the incoming light (+z, see `surface`). It is evaluated at the centres of a mesh of equal triangles
on each module, leaving out the corners cut by the fiducials. The piston of a module is the height of its plate
centre above the focal surface, along z. All lengths and heights in mm.
"""
from dataclasses import asdict, dataclass, field

import numpy as np

from .module import Module, triangle_mesh
from .populate import ALIGNMENTS, Paving, alignment_name, normals, on_modules, semi_frameless
from .surface import Asphere, Surface, axial_lsq_sphere, surface_from_dict

FIT_OVER = ("module", "patrol_discs")
SECTIONS = ("surface", "module", "paving")


def describe(alignment: str, sphere_radius: float | None = None, fit_over: str = "module") -> str:
    """An alignment in plain words, for legends.

    Parameters
    ----------
    alignment : str
        One of `populate.ALIGNMENTS`.
    sphere_radius : float, optional
        Sphere radius (mm) of "fixed_radius_sphere" and "axial_sphere", given in the text.
    fit_over : {"module", "patrol_discs"}, optional

    Returns
    -------
    str
    """
    radius = "" if sphere_radius is None else f"{sphere_radius / 1e3:.2f} m "
    text = {
        "tangent": "flat modules, tangent at their centre",
        "flat_lsq_height": "flat modules, least-squares height",
        "module_sphere_fit": "positioners on each module's least-squares sphere",
        "fixed_radius_sphere": f"positioners on a {radius}sphere per module",
        "axial_sphere": f"positioners on one {radius}sphere on the axis",
    }[alignment]
    if fit_over == "patrol_discs" and alignment != "tangent":
        text += ", fit on the patrol discs"
    return text


@dataclass(frozen=True, eq=False)
class FocalPlane:
    """Modules populated on a focal surface, and the defocus of their fibres.

    The placement is computed once, when the focal plane is made, and cannot be changed afterwards: make variants
    with `dataclasses.replace`, which places the modules again.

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
        "flat_lsq_height", "module_sphere_fit", "fixed_radius_sphere" or "axial_sphere" (see the functions of the
        same name). The old names "best_height", "own_sphere", "tangent_sphere" and "common_sphere" still work, with
        a warning.
    fit_over : {"module", "patrol_discs"}, optional
        Points the least-squares fits of the alignment use: every mesh triangle of a module outside the fiducial
        cuts once, or once for each patrol disc that contains it.
    sphere_radius : float or "fit", optional
        Radius (mm) of the spheres of "fixed_radius_sphere" and "axial_sphere". "fit": the radius of the focal
        surface's least-squares sphere over the plate (`surface.axial_lsq_sphere`: centred on the axis, radius and
        height free, each ring of the disc weighted by its area).
    mesh : int, optional
        Each module is cut into mesh² equal triangles; the defocus is computed at their centres. Every patrol disc
        must hold at least one triangle centre.

    Attributes
    ----------
    fixed_sphere_radius : float
        The radius `sphere_radius` stands for (mm).
    corners : array (n, 3, 3)
        Corners of each placed module plate (mm).
    lift : array (n, P)
        Height (mm, along z) of each positioner's fibre-tip plane above its module plate.
    spheres : array (n, 4) or None
        The sphere each module's positioners follow, centre x, y, z and radius (mm); None for flat modules.
    points : array (T, 3)
        Barycentric weights of the mesh triangle centres.
    uncut : array of bool (n, T)
        Which mesh triangles of each module lie outside the fiducial cuts.
    weights : array (n, T)
        How much each mesh triangle centre of each module counts in the least-squares fits of the alignment (0 in the fiducial
        cuts; with fit_over "patrol_discs", the number of patrol discs that hold it).
    pairs : tuple of 2 arrays of int
        Positioner and point indices of every mesh triangle centre inside a patrol disc (`Module.patrol_pairs`).

    Examples
    --------
    >>> fp = FocalPlane.from_config("configs/must.yaml")
    >>> fp.summary()
    >>> flat = dataclasses.replace(fp, alignment="flat_lsq_height")
    >>> fp.plot_worst_vs_radius("figures/worst", others={"flat modules": flat})
    """

    surface: Surface
    module: Module
    paving: Paving = field(repr=False)
    tolerance: float
    alignment: str = "tangent"
    fit_over: str = "module"
    sphere_radius: float | str = "fit"
    mesh: int = 64
    fixed_sphere_radius: float = field(init=False, repr=False)
    corners: np.ndarray = field(init=False, repr=False)
    lift: np.ndarray = field(init=False, repr=False)
    spheres: np.ndarray | None = field(init=False, repr=False)
    points: np.ndarray = field(init=False, repr=False)
    uncut: np.ndarray = field(init=False, repr=False)
    weights: np.ndarray = field(init=False, repr=False)
    pairs: tuple = field(init=False, repr=False)

    def __post_init__(self):
        object.__setattr__(self, "alignment", alignment_name(self.alignment))      # the dataclass is frozen
        if self.fit_over not in FIT_OVER:
            raise ValueError(f"unknown fit_over '{self.fit_over}': choose one of {', '.join(FIT_OVER)}")
        if self.sphere_radius == "fit":
            radius, _ = axial_lsq_sphere(self.surface, self.paving.diameter / 2)
        elif isinstance(self.sphere_radius, (int, float)):
            radius = float(self.sphere_radius)
        else:
            raise ValueError(f"sphere_radius must be a radius in mm or 'fit', not {self.sphere_radius!r}")
        points = triangle_mesh(self.mesh).mean(axis=1)
        pairs = self.module.patrol_pairs(points)
        n_positioners = len(self.module.positioners)
        empty = n_positioners - len(np.unique(pairs[0]))
        if empty:
            # a disc holds the centre of the mesh triangle its own centre lies in once the triangle's circumradius,
            # side / mesh / √3, is below the patrol radius
            enough = int(np.ceil(self.module.side / (np.sqrt(3) * self.module.patrol_radius)))
            raise ValueError(f"mesh {self.mesh} leaves {empty} of the {n_positioners} patrol discs without a mesh "
                             f"triangle centre: use mesh >= {enough}")
        uncut = self.module.uncut(points, self.paving.corner_cut)
        weights = uncut.astype(float)
        if self.fit_over == "patrol_discs":
            weights *= np.bincount(pairs[1], minlength=len(points))
        placed = ALIGNMENTS[self.alignment](self.paving, self.surface, self.module, points, weights, radius)
        computed = dict(fixed_sphere_radius=radius, points=points, uncut=uncut, weights=weights, pairs=pairs,
                        corners=placed.corners, lift=placed.lift, spheres=placed.spheres)
        for name, value in computed.items():
            object.__setattr__(self, name, value)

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

    def to_dict(self) -> dict:
        """The configuration that rebuilds this focal plane with `from_dict`.

        Examples
        --------
        >>> with open("figures/focalplane.yaml", "w") as f:      # next to the figures made from `fp`
        ...     yaml.safe_dump(fp.to_dict(), f, sort_keys=False)
        """
        return {"surface": self.surface.to_dict(), "module": asdict(self.module), "paving": self.paving.to_dict(),
                "tolerance": float(self.tolerance), "alignment": self.alignment, "fit_over": self.fit_over,
                "sphere_radius": self.sphere_radius if self.sphere_radius == "fit" else float(self.sphere_radius),
                "mesh": int(self.mesh)}

    # geometry

    @property
    def n_modules(self) -> int:
        """Number of modules on the plate."""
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

    @property
    def piston(self) -> np.ndarray:
        """Piston (n,) of each module: height of its plate centre above the focal surface, along z (mm)."""
        centres = self.centres
        return centres[:, 2] - self.surface.z(centres[:, :2])

    def triangles(self) -> np.ndarray:
        """Corners (n, T, 3, 3) of the mesh triangles on every module (mm)."""
        return np.einsum("tvw,mwk->mtvk", triangle_mesh(self.mesh), self.corners)

    # defocus

    def plate_defocus(self) -> np.ndarray:
        """Plate - surface height (n, T) in mm at each mesh triangle centre; NaN in the fiducial cuts."""
        q = on_modules(self.corners, self.points)
        return np.where(self.uncut, q[..., 2] - self.surface.z(q[..., :2]), np.nan)

    def fibre_defocus(self) -> np.ndarray:
        """Fibre tip - surface height (n, pairs) in mm, for every (positioner, mesh triangle in its patrol disc).

        The pairs are `self.pairs`; NaN for triangles in the fiducial cuts.
        """
        positioner, point = self.pairs
        q = on_modules(self.corners, self.points[point])
        dz = q[..., 2] + self.lift[:, positioner] - self.surface.z(q[..., :2])
        return np.where(self.uncut[:, point], dz, np.nan)

    def defocus_at(self, points) -> np.ndarray:
        """Fibre tip - surface height (n, T) in mm at the same points of every module, for the nearest positioner.

        Parameters
        ----------
        points : array (T, 3)
            Barycentric weights of the points.

        Returns
        -------
        array (n, T)
            NaN where no fibre reaches and in the fiducial cuts.
        """
        points = np.asarray(points, dtype=float)
        nearest = self.module.nearest_positioner(points)
        reached = np.zeros(len(points), dtype=bool)
        reached[self.module.patrol_pairs(points)[1]] = True
        q = on_modules(self.corners, points)
        dz = q[..., 2] + self.lift[:, nearest] - self.surface.z(q[..., :2])
        return np.where(self.module.uncut(points, self.paving.corner_cut) & reached, dz, np.nan)

    def defocus_map(self) -> np.ndarray:
        """Fibre tip - surface height (n, T) in mm at each mesh triangle, for the nearest positioner.

        NaN where no fibre reaches and in the fiducial cuts.
        """
        return self.defocus_at(self.points)

    def worst_per_module(self) -> np.ndarray:
        """Worst |defocus| (n,) in each module (mm): the largest over every fibre, at every point it reaches."""
        return np.nanmax(np.abs(self.fibre_defocus()), axis=1)

    def summary(self) -> dict:
        """Defocus over the whole focal plane.

        The worst value is taken over every fibre at every point it reaches (`fibre_defocus`). The rms and the share
        in focus are taken over the reachable area, each mesh triangle once, for its nearest positioner
        (`defocus_map`); the triangles are equal, so shares of triangles are shares of area.

        Returns
        -------
        dict
            "worst": worst |defocus| (mm); "worst_module": index of the module where it is; "rms": rms defocus
            over the reachable area (mm); "in_focus": share of the reachable area with |defocus| <= tolerance.
        """
        worst = self.worst_per_module()
        dz = self.defocus_map()
        dz = np.abs(dz[~np.isnan(dz)])
        return {"worst": float(worst.max()), "worst_module": int(np.argmax(worst)),
                "rms": float(np.sqrt(np.mean(dz**2))), "in_focus": float(np.mean(dz <= self.tolerance))}

    def clearances(self) -> tuple[np.ndarray, np.ndarray]:
        """Clearance between the bodies of neighbouring modules (`Module.body_length` must be set).

        Each body is the plate outline carried `body_length` behind the plate along its normal (see `scene`); the
        neighbours are the modules sharing a corner region.

        Returns
        -------
        pairs : array of int (k, 2)
            The two modules of each neighbouring pair.
        clearance : array (k,)
            Gap between the two bodies (mm), from the separating-axis test: their distance when the nearest
            features are two faces, a lower bound otherwise; negative when they overlap, by that depth.
        """
        from .scene import body_clearances

        return body_clearances(self)

    def view(self, path, mesh: int = 24):
        """Write a 3D viewer of the focal plane: one HTML file, which opens offline in any browser.

        The viewer colours the modules by the defocus, the worst |defocus| per module, the body clearance, the
        piston or the positioner lift; it rotates, zooms and pans, a cut hides the modules on one side of a plane,
        and clicking a module shows its numbers.

        Parameters
        ----------
        path : str or Path
            Where to write it (".html" added when the path has no suffix).
        mesh : int, optional
            The defocus colours are drawn on mesh² triangles per module.

        Returns
        -------
        Path
        """
        from .scene import write_viewer

        return write_viewer(self, path, mesh)

    @property
    def description(self) -> str:
        """The alignment in plain words, for legends (see `describe`)."""
        return describe(self.alignment, self.fixed_sphere_radius, self.fit_over)

    @property
    def strategy(self) -> list[str]:
        """How the modules and their positioners follow the surface, in plain sentences."""
        radius = f"{self.fixed_sphere_radius / 1e3:.2f} m"
        tangent = "Modules: flat, tangent to the focal surface at their centre"
        lsq = "least-squares height (minimum of the summed (sphere - surface)² over the module)"
        modules, positioners = {
            "tangent": (tangent, "in the module plate"),
            "flat_lsq_height": (tangent + ", then moved along z to their least-squares height (minimum of the summed "
                                "(plate - surface)² over the module)", "in the module plate"),
            "module_sphere_fit": (tangent, "on each module's least-squares sphere (centre and radius free)"),
            "fixed_radius_sphere": (tangent + f", then moved along z with their sphere to its {lsq}",
                                    f"on a {radius} sphere touching the module at its centre"),
            "axial_sphere": (f"Modules: flat, tangent to one {radius} sphere centred on the optical axis, at its "
                             f"{lsq.replace('module', 'plate')}", "on that sphere"),
        }[self.alignment]
        if self.fit_over == "patrol_discs" and self.alignment != "tangent":
            modules += "; fits over the patrol discs"
        lines = [modules + ".", f"Positioners: {positioners}; the fibre tips move parallel to the plate."]
        if self.alignment in ("fixed_radius_sphere", "axial_sphere"):
            lines.append(f"Sphere radius {self.fixed_sphere_radius:.1f} mm: " + (
                "the focal surface's least-squares sphere over the plate." if self.sphere_radius == "fit"
                else "given in the configuration."))
        return lines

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

    def plot_layout(self, figpath=None, values=None, label: str | None = None):
        """Top view of the plate, each module coloured by one value.

        Parameters
        ----------
        figpath : str or Path, optional
            Save the figure there (PDF when the path has no suffix).
        values : array (n,), optional
            One value per module, with `label`. Default: the worst |defocus| per module (µm), on a scale from 0 to
            the tolerance.
        label : str, optional
            Colour-bar label of `values`, in plain words with the unit.

        Returns
        -------
        fig, ax
        """
        import matplotlib.pyplot as plt
        from matplotlib.collections import PolyCollection

        from .plotting import DIVERGING, SEQUENTIAL, save

        extend = "neither"
        if values is None:
            values, label = 1e3 * self.worst_per_module(), "worst defocus in the module, either sign (µm)"
            lo, hi, cmap = 0.0, 1e3 * self.tolerance, SEQUENTIAL
            extend = "max" if values.max() > hi else "neither"
        else:
            if label is None:
                raise ValueError("give the label of the values, in plain words with the unit")
            values = np.asarray(values, dtype=float)
            if values.min() < 0 < values.max():
                hi = np.abs(values).max()
                lo, cmap = -hi, DIVERGING
            else:
                lo, hi, cmap = values.min(), values.max(), SEQUENTIAL
        fig, ax = plt.subplots(figsize=(6.5, 5.5))
        modules = PolyCollection(self.corners[..., :2], array=values, cmap=cmap, edgecolor="none")
        modules.set_clim(lo, hi)
        ax.add_collection(modules)
        self._plate(ax)
        fig.colorbar(modules, ax=ax, label=label, extend=extend)
        save(fig, figpath)
        return fig, ax

    def plot_defocus(self, figpath=None, kind: str = "fibres", zoom: bool = False, pixel: float = 1.0,
                     vmax: float | None = None):
        """Map of the defocus over the plate.

        The whole plate is drawn as an image of square pixels, each with the value of the mesh triangle it falls in;
        the zoom panel draws the mesh triangles themselves.

        Parameters
        ----------
        figpath : str or Path, optional
            Save the figure there (PDF when the path has no suffix).
        kind : {"fibres", "plate"}, optional
            "fibres": defocus of the nearest positioner, where a fibre reaches (`defocus_map`); "plate": height of
            the module plate above the focal surface, over the whole module (`plate_defocus`).
        zoom : bool, optional
            Add a panel, left, on the module with the largest |value| and its neighbour above or below.
        pixel : float, optional
            Pixel side of the whole-plate image (mm).
        vmax : float, optional
            The colour scale runs from -vmax to +vmax (µm); default the tolerance, so that maps of different focal
            planes compare. Values beyond it take the end colours.

        Returns
        -------
        fig, ax or fig, (ax_zoom, ax)
        """
        import matplotlib.pyplot as plt
        from matplotlib.collections import PolyCollection
        from matplotlib.patches import ConnectionPatch

        from .plotting import DIVERGING, save

        if kind == "fibres":
            values, label = self.defocus_map(), "defocus, nearest positioner (µm)\n+ = fibre tip towards the light"
        elif kind == "plate":
            values, label = self.plate_defocus(), "plate height above the focal surface (µm)\n+ = towards the light"
        else:
            raise ValueError(f"unknown kind '{kind}': choose fibres or plate")
        values = 1e3 * values
        lim = 1e3 * self.tolerance if vmax is None else vmax
        extend = "both" if np.nanmax(np.abs(values)) > lim else "neither"

        def draw_plate(ax):
            image, extent = self._raster(values, pixel)
            shown = ax.imshow(image, extent=extent, origin="lower", cmap=DIVERGING, vmin=-lim, vmax=lim,
                              interpolation="antialiased", interpolation_stage="rgba")   # no speckle when shrunk
            self._plate(ax)
            return shown

        if not zoom:
            fig, ax = plt.subplots(figsize=(7, 6))
            shown = draw_plate(ax)
            fig.colorbar(shown, ax=ax, label=label, extend=extend)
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
        shown = draw_plate(ax)
        xy = np.einsum("tvw,mwk->mtvk", triangle_mesh(self.mesh), self.corners[in_box, :, :2])
        drawn = ~np.isnan(values[in_box])
        cells = PolyCollection(xy[drawn], array=values[in_box][drawn], cmap=DIVERGING, edgecolor="face", linewidth=0.2,
                               rasterized=True)
        cells.set_clim(-lim, lim)
        ax_zoom.add_collection(cells)
        ax_zoom.set_aspect("equal")
        ax_zoom.set_xlabel("x (mm)")
        ax_zoom.set_ylabel("y (mm)")
        if kind == "fibres":
            ax_zoom.plot(*self.positioners[in_box][..., :2].reshape(-1, 2).T, "o", color="k", markersize=1.5)
        ax_zoom.set_xlim(lo[0], hi[0])
        ax_zoom.set_ylim(lo[1], hi[1])
        ax.indicate_inset([*lo, *(hi - lo)], edgecolor="k")
        for y in (lo[1], hi[1]):                    # the zoom's right corners to the box's left ones
            fig.add_artist(ConnectionPatch((hi[0], y), (lo[0], y), "data", axesA=ax_zoom, axesB=ax, color="k", alpha=0.5))
        fig.colorbar(shown, cax=ax.inset_axes([1.04, 0, 0.04, 1]), label=label, extend=extend)
        save(fig, figpath)
        return fig, (ax_zoom, ax)

    def plot_worst_vs_radius(self, figpath=None, others: dict | None = None, label: str | None = None):
        """Worst |defocus| in each module against the distance of its centre from the optical axis.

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

        from .plotting import MARKERS, colours_for, save

        name, others = label or self.description, others or {}
        if name in others:
            raise ValueError(f"'{name}' labels this focal plane and one of `others`: give each a different label")
        planes = {name: self, **others}
        colours = colours_for([plane.alignment for plane in planes.values()])
        rows = int(np.ceil((len(planes) + 1) / 2))                      # legend rows, below the axes
        fig, ax = plt.subplots(figsize=(6, 3.4 + 0.25 * rows), layout="constrained")
        top = self.tolerance
        for (name, plane), colour, marker in zip(planes.items(), colours, MARKERS):
            worst = plane.worst_per_module()
            ax.plot(plane.centre_distance, 1e3 * worst, marker, color=colour, markersize=4, linestyle="none", label=name)
            top = max(top, worst.max())
        ax.axhline(1e3 * self.tolerance, color="0.5", linestyle="--", linewidth=1, marker="",
                   label=f"tolerance (±{1e3 * self.tolerance:.0f} µm)")
        ax.set_xlim(0, self.paving.diameter / 2)
        ax.set_ylim(0, 1.1e3 * top)
        ax.set_xlabel("distance of the module centre from the optical axis (mm)")
        ax.set_ylabel("worst defocus in the module,\neither sign (µm)")
        fig.legend(loc="outside lower center", ncols=2)
        save(fig, figpath)
        return fig, ax

    def plot_sphere_radii(self, figpath=None):
        """Radius of each module's least-squares sphere ("module_sphere_fit") against its distance from the axis.

        The radius of the focal surface's least-squares sphere over the plate is drawn as a line and, for an
        `Asphere`, its radii of curvature along the plate radius and around the axis as curves.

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

        if self.alignment != "module_sphere_fit":
            raise ValueError(f"alignment '{self.alignment}' does not fit a sphere per module: use module_sphere_fit")
        r_max = self.paving.diameter / 2
        plate_radius, _ = axial_lsq_sphere(self.surface, r_max)
        radii = self.spheres[:, 3]
        fig, ax = plt.subplots(figsize=(6, 4))
        if isinstance(self.surface, Asphere):
            r = np.linspace(1, r_max, 500)
            along, around = self.surface.curvature_radii(r)
            ax.plot(r, along / 1e3, color=CURVATURE_COLOURS["along"], marker="",
                    label="focal surface, along the plate radius")
            ax.plot(r, around / 1e3, color=CURVATURE_COLOURS["around"], marker="",
                    label="focal surface, around the axis")
        ax.plot(self.centre_distance, radii / 1e3, "o", color=ALIGNMENT_COLOURS[self.alignment], markersize=4,
                label="least-squares sphere of each module")
        ax.axhline(plate_radius / 1e3, color="k", linestyle="--", linewidth=1,
                   label=f"least-squares sphere of the focal surface over the plate ({plate_radius / 1e3:.2f} m)")
        ax.set_xlim(0, r_max)
        ax.set_ylim(0.8 * min(radii.min(), plate_radius) / 1e3, 1.5 * max(radii.max(), plate_radius) / 1e3)
        ax.set_xlabel("distance from the optical axis (mm)")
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

    def _raster(self, values, pixel: float):
        """Image of `values` (n, T) over the plate, in square pixels of side `pixel` (mm); NaN off the modules.

        A pixel takes the value of the mesh triangle its centre lies in: the module is the one where the centre's
        barycentric weights on the module's (x, y) outline are all positive, the triangle the one whose centre is
        nearest in the module (with equal triangles, the one that holds the point).

        Returns
        -------
        image : array (ny, nx)
        extent : tuple
            Left, right, bottom and top edges of the image (mm), for `imshow`.
        """
        from scipy.spatial import cKDTree

        r = self.paving.diameter / 2
        n = int(np.ceil(2 * r / pixel))
        centres = -r + pixel * (np.arange(n) + 0.5)
        image = np.full((n, n), np.nan)
        triangle_centres = cKDTree(self.module.local(self.points))
        outline = self.corners[..., :2]
        for m in range(self.n_modules):
            lo, hi = outline[m].min(axis=0), outline[m].max(axis=0)
            rows = np.flatnonzero((centres >= lo[1]) & (centres <= hi[1]))
            cols = np.flatnonzero((centres >= lo[0]) & (centres <= hi[0]))
            row, col = (a.ravel() for a in np.meshgrid(rows, cols, indexing="ij"))
            bary = np.linalg.solve(np.vstack([outline[m].T, np.ones(3)]),
                                   np.stack([centres[col], centres[row], np.ones(len(row))])).T
            inside = (bary >= 0).all(axis=1)
            _, t = triangle_centres.query(self.module.local(bary[inside]))
            image[row[inside], col[inside]] = values[m, t]
        return image, (-r, -r + n * pixel, -r, -r + n * pixel)
