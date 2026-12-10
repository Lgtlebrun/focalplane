"""Analytical focal surfaces and sphere fits.

A focal surface gives its height z(x, y) along the optical axis and the gradient of that height; normals, the mean
radius of curvature and the plots follow from these two. All lengths in mm.

Direction of z: +z points against the incoming light, from the focal surface towards the corrector, as in the
even-asphere equation of Cai et al. (2025, eq. 1) whose MUST coefficients the configurations copy. The focal surface
is then concave towards the light, with a positive radius, and the module bodies sit behind it, at -z. Optical-design
programs such as Zemax put +z along the light: there the same surface has all signs flipped (for MUST,
R = -11698.7 mm, a4 = -3.76762e-11, a6 = +5.86796e-17). A height "fibre tip - surface" > 0 means the tip is in front
of the surface, towards the corrector.
"""
from abc import ABC, abstractmethod
from dataclasses import dataclass

import numpy as np
from scipy.optimize import least_squares


class Surface(ABC):
    """Focal surface z(x, y), heights along the optical axis (mm).

    A subclass gives `z`, `gradient` and `to_dict`; `normal`, `mean_curvature_radius` and the plots work from them.
    A new subclass is added to `SURFACES` so that configurations can name it.
    """

    @abstractmethod
    def z(self, xy):
        """Height of the surface (mm) at points `xy` (..., 2) in mm."""

    @abstractmethod
    def gradient(self, xy):
        """Slopes (..., 2) dz/dx and dz/dy of the surface at points `xy` (..., 2) in mm."""

    @abstractmethod
    def to_dict(self) -> dict:
        """The configuration section that rebuilds the surface: its "type" (a key of `SURFACES`) and arguments."""

    def normal(self, xy):
        """Unit normal (..., 3) of the surface at points `xy` (..., 2) in mm, pointing towards +z."""
        g = self.gradient(xy)
        n = np.concatenate([-g, np.ones(g.shape[:-1] + (1,))], axis=-1)
        return n / np.linalg.norm(n, axis=-1, keepdims=True)

    def mean_curvature_radius(self, xy, step: float = 0.01):
        """Radius (mm) of the mean curvature of the surface at points `xy` (..., 2) in mm.

        1 / H, with H the mean of the two principal curvatures, from central differences of the gradient.

        Parameters
        ----------
        xy : array (..., 2)
            Points (mm).
        step : float, optional
            Step of the differences (mm).

        Returns
        -------
        array (...)
        """
        xy = np.asarray(xy, dtype=float)
        dx, dy = np.array([step, 0.0]), np.array([0.0, step])
        d_dx = (self.gradient(xy + dx) - self.gradient(xy - dx)) / (2 * step)     # z_xx, z_xy
        d_dy = (self.gradient(xy + dy) - self.gradient(xy - dy)) / (2 * step)     # z_xy, z_yy
        p, q = np.moveaxis(self.gradient(xy), -1, 0)
        twice_h = (((1 + q**2) * d_dx[..., 0] - p * q * (d_dx[..., 1] + d_dy[..., 0]) + (1 + p**2) * d_dy[..., 1])
                   / (1 + p**2 + q**2) ** 1.5)
        return 2 / twice_h

    def plot_3d(self, r_max: float, figpath=None, elevation: float = 25.0, azimuth: float = -60.0):
        """3D view of the surface height over the disc r <= `r_max`.

        Parameters
        ----------
        r_max : float
            Radius of the plotted disc (mm).
        figpath : str or Path, optional
            Save the figure there (PDF when the path has no suffix).
        elevation, azimuth : float, optional
            Viewing angles (deg).

        Returns
        -------
        fig, ax
        """
        from .plotting import save

        fig, ax = _surface_figure(self, r_max)
        ax.view_init(elev=elevation, azim=azimuth)
        save(fig, figpath)
        return fig, ax

    def tilt_animation(self, r_max: float, figpath=None, elevations=range(5, 51, 5), azimuth: float = -60.0) -> str:
        """The 3D view of `plot_3d`, tilting through `elevations`.

        Parameters
        ----------
        r_max : float
            Radius of the plotted disc (mm).
        figpath : str or Path, optional
            Save a back-and-forth GIF there (GIF when the path has no suffix).
        elevations : sequence of float, optional
            Viewing tilts above the plate (deg), one frame each.
        azimuth : float, optional
            Viewing azimuth (deg).

        Returns
        -------
        str
            HTML player of the animation; show it in a notebook with `IPython.display.HTML(html)`.
        """
        import matplotlib.pyplot as plt
        from matplotlib.animation import FuncAnimation

        from .plotting import figure_path

        fig, ax = _surface_figure(self, r_max)
        elevations = np.asarray(elevations, dtype=float)
        tilt = lambda e: ax.view_init(elev=e, azim=azimuth)  # noqa: E731
        with plt.rc_context({"animation.frame_format": "jpeg", "savefig.dpi": 100}):
            html = FuncAnimation(fig, tilt, frames=elevations, interval=150).to_jshtml(default_mode="reflect")
        if figpath is not None:
            frames = np.r_[elevations, elevations[-2:0:-1]]
            FuncAnimation(fig, tilt, frames=frames, interval=150).save(figure_path(figpath, ".gif"), writer="pillow", dpi=100)
        plt.close(fig)
        return html

    def plot_profile(self, r_max: float, spheres: dict | None = None, figpath=None):
        """Profile of the surface along the x axis and, for each sphere, the surface height above it.

        The spheres are drawn only as differences: at the scale of the profile they lie on the surface.

        Parameters
        ----------
        r_max : float
            Half-length of the plotted profile (mm).
        spheres : dict, optional
            Spheres centred on the optical axis, `{label: (radius, height on the axis)}` in mm. Without spheres
            only the profile is drawn.
        figpath : str or Path, optional
            Save the figure there (PDF when the path has no suffix).

        Returns
        -------
        fig, axes
            The profile panel, then the difference panel when spheres are given.
        """
        import llplot
        import matplotlib.pyplot as plt

        from .plotting import SURFACE_COLOUR, save

        spheres = spheres or {}
        x = np.linspace(-r_max, r_max, 6001)
        z = self.z(np.column_stack([x, np.zeros_like(x)]))
        fig, axes = plt.subplots(1, 2 if spheres else 1, figsize=(7.2 if spheres else 3.6, 2.8), layout="constrained",
                                 squeeze=False)
        axes = axes[0]
        axes[0].plot(x, z, color=SURFACE_COLOUR, marker="")
        axes[0].set_ylabel("surface height z (mm)")
        if spheres:
            lo = hi = 0.0
            for (label, (radius, height)), colour in zip(spheres.items(), llplot.CATEGORICAL[1:]):
                difference = 1e3 * (z - height - Asphere(radius).sag(np.abs(x)))
                axes[1].plot(x, difference, color=colour, marker="", label=label)
                lo, hi = min(lo, difference.min()), max(hi, difference.max())
            axes[1].axhline(0, color="0.5", linewidth=1)
            axes[1].set_ylim(lo - 0.05 * (hi - lo), hi + 0.18 * len(spheres) * (hi - lo))   # room for the legend
            axes[1].set_ylabel("surface - sphere (µm)")
            axes[1].legend(loc="upper center")
        for ax in axes:
            ax.set_xlim(-r_max, r_max)
            ax.set_xlabel("x (mm)")
        save(fig, figpath)
        return fig, axes


@dataclass(frozen=True)
class Asphere(Surface):
    """Even aspheric surface, rotationally symmetric about the optical axis.

    z(r) = r² / R / (1 + sqrt(1 - (1 + k) r² / R²)) + a2 r² + a4 r⁴ + a6 r⁶ + ...

    With no conic constant and no coefficients it is the sphere of radius R through the vertex.

    Parameters
    ----------
    radius : float
        Vertex radius of curvature R (mm), positive when the centre of curvature is at +z (see the module notes).
    conic : float, optional
        Conic constant k.
    coefficients : sequence of float, optional
        Coefficients (a2, a4, a6, ...) of r², r⁴, r⁶, ... (mm^-1, mm^-3, mm^-5, ...).

    Examples
    --------
    >>> surface = Asphere(radius=11698.7, coefficients=(0.0, 3.76762e-11, -5.86796e-17))
    >>> surface.sag(592.2)                       # height at the plate edge, mm
    >>> sphere = Asphere(radius=10477.594)       # sphere through the vertex
    """

    radius: float
    conic: float = 0.0
    coefficients: tuple = ()

    def __post_init__(self):
        object.__setattr__(self, "coefficients", tuple(float(a) for a in self.coefficients))

    def sag(self, r):
        """Height of the surface (mm) at distance `r` (mm) from the optical axis."""
        r = np.asarray(r, dtype=float)
        c = 1 / self.radius
        z = c * r**2 / (1 + np.sqrt(1 - (1 + self.conic) * c**2 * r**2))
        for i, a in enumerate(self.coefficients, start=1):
            z = z + a * r ** (2 * i)
        return z

    def slope(self, r):
        """Radial slope dz/dr of the surface at distance `r` (mm) from the optical axis."""
        r = np.asarray(r, dtype=float)
        c = 1 / self.radius
        s = c * r / np.sqrt(1 - (1 + self.conic) * c**2 * r**2)
        for i, a in enumerate(self.coefficients, start=1):
            s = s + 2 * i * a * r ** (2 * i - 1)
        return s

    def second_derivative(self, r):
        """Radial second derivative d²z/dr² (1/mm) of the surface at distance `r` (mm) from the optical axis."""
        r = np.asarray(r, dtype=float)
        c = 1 / self.radius
        d = c / (1 - (1 + self.conic) * c**2 * r**2) ** 1.5
        for i, a in enumerate(self.coefficients, start=1):
            d = d + 2 * i * (2 * i - 1) * a * r ** (2 * i - 2)
        return d

    def curvature_radii(self, r):
        """Radii of curvature of the surface along the plate radius and around the optical axis.

        Parameters
        ----------
        r : float or array
            Distance from the optical axis (mm).

        Returns
        -------
        along, around : array
            Radii of curvature (mm) in the plane through the axis and in the perpendicular direction. Both equal
            1 / z''(0) on the axis.
        """
        r = np.asarray(r, dtype=float)
        s = self.slope(r)
        along = (1 + s**2) ** 1.5 / self.second_derivative(r)
        with np.errstate(invalid="ignore", divide="ignore"):
            around = np.where(r > 0, r * np.sqrt(1 + s**2) / s, along)
        return along, around

    def z(self, xy):
        """Height of the surface (mm) at points `xy` (..., 2) in mm."""
        xy = np.asarray(xy, dtype=float)
        return self.sag(np.hypot(xy[..., 0], xy[..., 1]))

    def gradient(self, xy):
        """Slopes (..., 2) dz/dx and dz/dy of the surface at points `xy` (..., 2) in mm."""
        xy = np.asarray(xy, dtype=float)
        r = np.hypot(xy[..., 0], xy[..., 1])
        with np.errstate(invalid="ignore", divide="ignore"):
            return np.where(r[..., None] > 0, (self.slope(r) / r)[..., None] * xy, 0.0)

    def to_dict(self) -> dict:
        """The configuration section that rebuilds the surface (see `surface_from_dict`)."""
        return {"type": "asphere", "radius": float(self.radius), "conic": float(self.conic),
                "coefficients": list(self.coefficients)}


SURFACES = {"asphere": Asphere}


def _surface_figure(surface: Surface, r_max: float):
    """3D figure of the surface height over the disc r <= r_max, without a viewing angle."""
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MaxNLocator

    from .plotting import SEQUENTIAL

    r = np.linspace(0, r_max, 60)
    theta = np.linspace(0, 2 * np.pi, 91)
    rr, tt = np.meshgrid(r, theta)
    x, y = rr * np.cos(tt), rr * np.sin(tt)
    fig = plt.figure(figsize=(7.5, 5.5))
    ax = fig.add_subplot(projection="3d")
    surf = ax.plot_surface(x, y, surface.z(np.stack([x, y], axis=-1)), cmap=SEQUENTIAL, rstride=1, cstride=1,
                           linewidth=0, antialiased=False)
    ax.set_box_aspect((1, 1, 0.25), zoom=0.9)            # the height has its own scale
    ax.set_xlabel("x (mm)", labelpad=16)
    ax.set_ylabel("y (mm)", labelpad=16)
    ax.set_zlabel("surface height z (mm)")
    ax.xaxis.set_major_locator(MaxNLocator(3))
    ax.yaxis.set_major_locator(MaxNLocator(3))
    ax.zaxis.set_major_locator(MaxNLocator(2))
    fig.colorbar(surf, ax=ax, shrink=0.6, pad=0.08, label="surface height z (mm)")
    fig.subplots_adjust(left=0, right=0.95, bottom=0, top=1)
    return fig, ax


def surface_from_dict(config: dict) -> Surface:
    """Surface from a configuration section: its "type" (a key of `SURFACES`) and the arguments of that class.

    Parameters
    ----------
    config : dict
        For example `{"type": "asphere", "radius": 11698.7}`.

    Returns
    -------
    Surface
    """
    settings = dict(config)
    kind = settings.pop("type", None)
    if kind not in SURFACES:
        raise ValueError(f"surface type '{kind}' unknown: give 'type' as one of {', '.join(SURFACES)}")
    return SURFACES[kind](**settings)


def sphere_z(xy, sphere):
    """Height (mm) of the lower cap of a sphere at points `xy`.

    Parameters
    ----------
    xy : array (..., 2)
        Points (mm).
    sphere : array (..., 4)
        Centre x, y, z and radius (mm), broadcast against `xy[..., 0]`.

    Returns
    -------
    array
    """
    xy, sphere = np.asarray(xy, dtype=float), np.asarray(sphere, dtype=float)
    return sphere[..., 2] - np.sqrt(sphere[..., 3] ** 2 - ((xy - sphere[..., :2]) ** 2).sum(-1))


def fit_sphere(xy, z, start, weights=None, radius: float | None = None) -> np.ndarray:
    """Sphere closest to the heights `z` at points `xy`, by least squares along the optical axis.

    Parameters
    ----------
    xy : array (N, 2)
        Points (mm).
    z : array (N,)
        Heights to fit (mm).
    start : array (4,)
        Starting sphere: centre x, y, z and radius (mm).
    weights : array (N,), optional
        Weight of each point in the sum of squares.
    radius : float, optional
        Keep the radius at this value (mm) and fit only the centre.

    Returns
    -------
    array (4,)
        Centre x, y, z and radius (mm).
    """
    xy, z, start = np.asarray(xy, dtype=float), np.asarray(z, dtype=float), np.asarray(start, dtype=float)
    w = np.ones(len(z)) if weights is None else np.sqrt(np.asarray(weights, dtype=float))
    tolerances = dict(x_scale="jac", xtol=1e-14, ftol=1e-14, gtol=1e-14)
    if radius is None:
        return least_squares(lambda p: w * (sphere_z(xy, p) - z), start, **tolerances).x
    centre = least_squares(lambda q: w * (sphere_z(xy, np.r_[q, radius]) - z), start[:3], **tolerances).x
    return np.r_[centre, radius]


def best_fit_sphere(surface: Surface, r_max: float, through_vertex: bool = False) -> tuple[float, float]:
    """Sphere centred on the optical axis closest to the surface over the disc r <= `r_max`.

    Least squares along the optical axis over rings of points, each ring weighted by its area.

    Parameters
    ----------
    surface : Surface
    r_max : float
        Radius of the disc (mm).
    through_vertex : bool, optional
        Keep the sphere through the surface point on the axis and fit only its radius.

    Returns
    -------
    radius, height : float
        Radius of the sphere and its height on the axis (mm).
    """
    r = np.linspace(0, r_max, 3001)
    theta = np.linspace(0, 2 * np.pi, 36, endpoint=False)
    xy = r[:, None, None] * np.stack([np.cos(theta), np.sin(theta)], axis=-1)
    z = surface.z(xy)
    w = np.sqrt(r / r.sum() / len(theta))[:, None]
    z_axis = float(surface.z(np.zeros(2)))

    def residual(p):
        height = z_axis if through_vertex else p[1]
        return (w * (z - height - Asphere(1 / p[0]).sag(r)[:, None])).ravel()

    curvature = 1 / surface.mean_curvature_radius(np.zeros(2))
    p = least_squares(residual, [curvature] if through_vertex else [curvature, z_axis]).x
    return 1 / p[0], (z_axis if through_vertex else p[1])


def vertex_edge_radius(surface: Surface, r_edge: float) -> float:
    """Radius (mm) of the sphere through the surface point on the axis and the one at x = `r_edge` (mm), y = 0."""
    z = float(surface.z(np.array([r_edge, 0.0])) - surface.z(np.zeros(2)))
    return (r_edge**2 + z**2) / (2 * z)
