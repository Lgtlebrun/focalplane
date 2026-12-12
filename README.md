# focalplane

Flat triangular fibre-positioner modules populated on a focal surface, and the defocus of their fibres.

A focal plane is built from a configuration file: the focal surface, the module (side, positioner grid, patrol
radius), the paving of the plate (groups of 4 modules, gaps, fiducials) and the way the modules and positioners
follow the surface. The package then computes the intrinsic defocus: the height of each fibre tip above the focal
surface, along the optical axis, everywhere the fibre can reach. All lengths in mm.

## Install

```bash
pip install -e .            # add --no-deps in an environment that already has an editable llplot
```

## Use

```python
import dataclasses
import llplot
from focalplane import FocalPlane

llplot.setup()
fp = FocalPlane.from_config("configs/must.yaml")
fp.summary()                                   # worst and rms tip - surface gap (mm), fraction within tolerance
flat = dataclasses.replace(fp, alignment="best_height")
fp.plot_worst_vs_radius("figures/worst", others={flat.description: flat})   # saved as figures/worst.pdf

import yaml
with open("figures/focalplane.yaml", "w") as f:   # the configuration of `fp`, next to its figures
    yaml.safe_dump(fp.to_dict(), f, sort_keys=False)
```

A `FocalPlane` is frozen: the modules are placed once, when it is made. Variants come from `dataclasses.replace`,
which places them again.

## Conventions

- **+z points against the incoming light**, from the focal surface towards the corrector, as in the even-asphere
  equation of Cai et al. (2025, eq. 1) whose MUST coefficients `configs/must.yaml` copies. The focal surface is
  concave towards the light, with a positive radius; the module bodies sit behind it, at -z. Optical-design programs
  such as Zemax put +z along the light: there the MUST surface reads R = -11698.7 mm, a4 = -3.76762e-11,
  a6 = +5.86796e-17.
- **Defocus** is fibre tip - surface height along z: > 0 puts the tip in front of the surface, towards the
  corrector. A positioner's lift > 0 raises its tips towards the light.
- **`summary()` counts every fibre at every point it reaches**: a mesh triangle inside two patrol discs counts twice.
  The same statistics with each reachable triangle counted once, for its nearest positioner, follow from
  `defocus_map()`.

## Modules

- `surface`: the `Surface` base class (a surface gives its height and gradient), `Asphere`, sphere fits.
- `module`: `Module`, one triangular module and its positioners, in barycentric coordinates of its corners.
- `populate`: the semi-frameless paving of the plate and the alignment strategies:

  | alignment | module plate | fibre-tip planes (parallel to the plate) |
  |---|---|---|
  | `tangent` | tangent to the surface at its centre | in the plate |
  | `best_height` | tangent, moved along z to its least-squares height | in the plate |
  | `own_sphere` | tangent | positioners on the module's best-fit sphere |
  | `tangent_sphere` | tangent, moved with its sphere to the least-squares height | positioners on a sphere of radius `sphere_radius` tangent at the centre |
  | `common_sphere` | tangent to one sphere of radius `sphere_radius` on the axis | positioners on that sphere |

- `focalplane`: `FocalPlane`, built from a configuration; defocus maps, summaries and plots.
- `scene`: the 3D geometry (plate outlines with cut corners, module bodies, fiducials), the clearance between
  neighbouring bodies and the HTML viewer.
- `cli`: the `focalplane-view` command.

Every plot method takes an optional `figpath` (saved as PDF when the path has no suffix) and returns the figure.

## 3D viewer and collisions

From the shell, after `pip install -e .`:

```bash
focalplane-view configs/must.yaml                              # writes figures/must.html and opens it
focalplane-view configs/must.yaml --alignment common_sphere    # figures/must_common_sphere.html
```

The command serves the page at http://127.0.0.1:8766/ (another free port when 8766 is taken) until Ctrl-C. In a VS
Code terminal, also on a remote machine, the page opens in the local browser by itself; over plain ssh, run
`ssh -L 8766:localhost:8766 HOST` and open the printed address. While it is served, the "Populate strategy" list
places the modules again with another alignment (about 2 s, 9 s for `own_sphere`, then kept). `--no-serve` only
writes the file, which opens offline in any browser, with the list disabled; `focalplane-view -h` lists the options.
From Python:

```python
fp.view("figures/must")                 # figures/must.html, one file of ~3 MB
pairs, clearance = fp.clearances()      # neighbouring modules and the gap between their bodies (mm, < 0: overlap)
```

The module body is the plate outline carried `body_length` behind the plate along the module normal, its back
scaled to `body_back_side` when that is set (both in the `module` section of the configuration). The clearance comes
from the separating-axis test: it is the true distance when the nearest features are two faces (neighbours side by
side), a lower bound otherwise, and minus the overlap depth when two bodies overlap.

The HTML file holds three.js, the data and the viewer: it opens offline in any browser (in VSCode: right-click,
Download, then open it). The panel names the populate strategy in plain words. Drag to rotate, right-drag to pan,
scroll to zoom; checkboxes show the plates, bodies, positioners (patrol discs), fiducials (amber), focal surface,
colliding bodies in red and the fibre tip - surface height; a cut hides the modules beyond a plane x or y = const.
Clicking a module turns its plate and body green, draws its edges through the neighbouring bodies and shows its
numbers, among them two shifts of the plate centre along z (+ towards the light): from the focal surface
(`FocalPlane.shift_from_surface`) and, when the configuration gives `sphere_radius`, from its best-fit sphere
(`FocalPlane.shift_from_sphere`: the sphere of that radius touching the plate at its centre, at its least-squares
height on the surface, as in `tangent_sphere`). The address sets the starting state, e.g.
`must.html#view=back&defocus=1&cut=x&at=0`, `#module=12&zoom=10` for a close view of module 12, or
`#alignment=common_sphere` on a served page (keys: `view` front/back/side/oblique, the checkbox names `plates`,
`bodies`, `positioners`, `fiducials`, `surface`, `collisions`, `defocus`, `orthographic` with 0 or 1, `cut` x/y,
`at` in mm, `flip`, `module`, `zoom`, `alignment`).

The bundled three.js (`src/focalplane/three.min.js`, MIT licence) is made by `tools/build_three.sh VERSION`.

## Tests

```bash
python -m pytest
```
