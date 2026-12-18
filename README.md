# focalplane

Flat triangular fibre-positioner modules populated on a focal surface, and the defocus of their fibres.

A focal plane is built from a configuration file: the focal surface, the module (side, positioner grid, patrol
radius), the paving of the plate (groups of 4 modules, spacings, fiducials) and the way the modules and positioners
follow the surface. The package then computes the defocus: the height of each fibre tip above the focal surface,
along the optical axis, everywhere the fibre can reach. All lengths in mm in the code and configuration; defocus,
piston and lift are shown in µm.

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
fp.summary()                                   # worst defocus (mm) and its module, rms (mm), share of area in focus
flat = dataclasses.replace(fp, alignment="flat_lsq_height")
fp.plot_worst_vs_radius("figures/worst", others={flat.description: flat})   # saved as figures/worst.pdf
fp.plot_defocus("figures/defocus", zoom=True)  # defocus map, colour scale ± the tolerance

import yaml
with open("figures/focalplane.yaml", "w") as f:   # the configuration of `fp`, next to its figures
    yaml.safe_dump(fp.to_dict(), f, sort_keys=False)
```

A `FocalPlane` is frozen: the modules are placed once, when it is made. Variants come from `dataclasses.replace`,
which places them again.

## Conventions

**+z points against the incoming light**, from the focal surface towards the corrector, as in the even-asphere
equation of Cai et al. (2025, eq. 1) whose MUST coefficients `configs/must.yaml` copies. The focal surface is concave
towards the light, with a positive radius; the module bodies sit behind it, at -z. Optical-design programs such as
Zemax put +z along the light: there the MUST surface reads R = -11698.7 mm, a4 = -3.76762e-11, a6 = +5.86796e-17.
Every height below is measured along z, and + means towards the light.

| quantity | definition | in the code |
|---|---|---|
| defocus | fibre tip z - focal surface z, at a point the fibre reaches | `fibre_defocus()`, `defocus_map()` (nearest positioner) |
| worst defocus | the largest defocus, either sign, over every fibre of a module at every point it reaches | `worst_per_module()` |
| in focus | share of the reachable area with a defocus within ± `tolerance`, each point once, for its nearest positioner | `summary()["in_focus"]` |
| piston | module plate centre z - focal surface z | `piston` |
| lift | fibre-tip plane z - plate z, at a positioner (the tips then move parallel to the plate) | `lift` |
| tilt | angle between the plate normal and the optical axis | `tilt` |
| module spacing | `inner_gap` (in a group of 4) and `group_gap` (between groups): distance between facing module edges, in the plane of the plate, before the modules follow the surface | `paving` section |
| body clearance | distance between the bodies of two neighbouring modules; < 0: overlap depth | `clearances()` |
| least-squares sphere of the surface | sphere centred on the optical axis, radius and height free, minimising the summed squared height differences over the plate, each ring weighted by its area | `surface.axial_lsq_sphere`, `sphere_radius: fit` |

The defocus is evaluated at the centres of a mesh of `mesh`² equal triangles per module, leaving out the corners cut
by the fiducials, so shares of triangles are shares of area. Module indices follow the order in which the paving
makes the modules; they are not physical labels.

## Modules

- `surface`: the `Surface` base class (a surface gives its height and gradient), `Asphere`, sphere fits.
- `module`: `Module`, one triangular module and its positioners, in barycentric coordinates of its corners.
- `populate`: the semi-frameless paving of the plate and the alignments. Every least-squares height or sphere
  minimises the summed squared height differences (along z) to the focal surface over the module's mesh points
  (over the whole plate for `axial_sphere`); with `fit_over: patrol_discs` a point counts once per patrol disc that
  holds it.

  | alignment | module plate | fibre-tip planes (parallel to the plate) |
  |---|---|---|
  | `tangent` | tangent to the surface at its centre | in the plate |
  | `flat_lsq_height` | tangent, moved along z to its least-squares height | in the plate |
  | `module_sphere_fit` | tangent | positioners on the module's own least-squares sphere (centre and radius free) |
  | `fixed_radius_sphere` | tangent, moved along z with its sphere to the sphere's least-squares height | positioners on a sphere of radius `sphere_radius` touching the plate at its centre |
  | `axial_sphere` | tangent to one sphere of radius `sphere_radius` centred on the axis, at its least-squares height | positioners on that sphere |

  `sphere_radius` is a radius in mm or `fit`, the radius of the surface's least-squares sphere (10112.7 mm for
  MUST). The old names `best_height`, `own_sphere`, `tangent_sphere` and `common_sphere` still work, with a warning.

- `focalplane`: `FocalPlane`, built from a configuration; defocus maps, summaries and plots.
- `scene`: the 3D geometry (plate outlines with cut corners, module bodies, fiducials), the clearance between
  neighbouring bodies and the HTML viewer.
- `cli`: the `focalplane-view` command.

Every plot method takes an optional `figpath` (saved as PDF when the path has no suffix) and returns the figure.

## 3D viewer and collisions

From the shell, after `pip install -e .`:

```bash
focalplane-view configs/must.yaml                              # writes figures/must.html and opens it
focalplane-view configs/must.yaml --alignment axial_sphere     # figures/must_axial_sphere.html
```

The command prints the main numbers in one line, e.g.
`module_sphere_fit: worst defocus 16.4 µm (module 279), 100.0 % of the reachable area within ±50 µm, smallest body
clearance 0.498 mm`, then serves the page at http://127.0.0.1:8766/ (another free port when 8766 is taken) until
Ctrl-C. In a VS Code terminal, also on a remote machine, the page opens in the local browser by itself; over plain
ssh, run `ssh -L 8766:localhost:8766 HOST` and open the printed address. While it is served, the "Module alignment"
list places the modules again with another alignment (a few seconds, then kept). `--no-serve` only writes the file,
which opens offline in any browser, with the list disabled; `focalplane-view -h` lists the options. From Python:

```python
fp.view("figures/must")                 # figures/must.html, one file of ~3 MB
pairs, clearance = fp.clearances()      # neighbouring modules and the clearance between their bodies (mm)
```

The page opens on the defocus, seen face-on from the light. "Colour modules by" picks what the modules show:

- **defocus** on a mesh over each module, on a fixed scale of ± the tolerance, so that alignments compare; values
  beyond take the end colours, and grey marks where no fibre reaches;
- **worst defocus** of each module, from 0 to the tolerance;
- **piston**, on the defocus scale (offered when some module centre is off the surface);
- **positioner lift**, drawn on each patrol disc (offered when the fibre tips are off the plate);
- **body clearance** to the nearest neighbour, red where bodies overlap.

The status line gives the worst defocus, with a link to its module, the share of the reachable area in focus and the
smallest body clearance. Clicking a module outlines it, through the neighbouring bodies too, and shows its centre,
distance from the axis, tilt, worst defocus, piston and lift when they are not zero, and its nearest body. Drag to
rotate, right-drag to pan, scroll to zoom; a cut hides the modules beyond a plane x or y = const. The address sets
the starting state, e.g. `must.html#colour=piston&view=back&cut=x&at=0`, `#module=12&zoom=10` for a close view of
module 12, or `#alignment=axial_sphere` on a served page (keys: `colour` defocus/worst/piston/lift/clearance/none,
`view` front/back/side/oblique, `bodies`, `positioners`, `fiducials`, `orthographic`, `flip` with 0 or 1, `cut` x/y,
`at` in mm, `module`, `zoom`, `alignment`).

The module body is the plate outline carried `body_length` behind the plate along the module normal, its back
scaled to `body_back_side` when that is set (both in the `module` section of the configuration). The clearance comes
from the separating-axis test: it is the true distance when the nearest features are two faces (neighbours side by
side), a lower bound otherwise, and minus the overlap depth when two bodies overlap. Straight bodies (no
`body_back_side`) move apart behind the curved plate, so their smallest clearance is the module spacing at the
plates: they collide only when they widen towards the back.

The HTML file holds three.js, the data and the viewer: it opens offline in any browser (in VSCode: right-click,
Download, then open it).

The bundled three.js (`src/focalplane/three.min.js`, MIT licence) is made by `tools/build_three.sh VERSION`.

## Tests

```bash
python -m pytest
```
