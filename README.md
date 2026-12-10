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

Every plot method takes an optional `figpath` (saved as PDF when the path has no suffix) and returns the figure.

## Tests

```bash
python -m pytest
```
