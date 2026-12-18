import numpy as np
import pytest

from focalplane import FocalPlane
from focalplane.module import Module
from focalplane.populate import normals, semi_frameless, tangent_corners
from focalplane.surface import Asphere

MUST_MODULE = Module(side=73.8, positioner_pitch=6.2, positioners_per_side=11, patrol_radius=3.6)
MUST_PAVING = dict(diameter=1184.428, inner_gap=0.5, group_gap=4.4, fiducial_side=12.0)


def test_must_paving_fits_372_modules_inside_the_plate():
    paving = semi_frameless(MUST_MODULE, **MUST_PAVING)
    assert len(paving.vertices) == 372 and paving.margin >= 0


def test_vertex_paving_is_six_fold_symmetric():
    centres = semi_frameless(MUST_MODULE, **MUST_PAVING).centres
    turn = np.radians(60)
    turned = centres @ np.array([[np.cos(turn), np.sin(turn)], [-np.sin(turn), np.cos(turn)]])
    distance = np.linalg.norm(turned[:, None] - centres[None], axis=-1)
    assert distance.min(axis=1).max() < 1e-6


def test_module_centred_paving_has_a_module_at_the_plate_centre():
    paving = semi_frameless(MUST_MODULE, **MUST_PAVING, centre="module")
    assert np.linalg.norm(paving.centres, axis=1).min() < 1e-9


def test_unknown_centre_raises():
    with pytest.raises(ValueError, match="centre"):
        semi_frameless(MUST_MODULE, **MUST_PAVING, centre="group")


def test_placed_modules_keep_their_side():
    corners = tangent_corners(semi_frameless(MUST_MODULE, **MUST_PAVING).vertices, Asphere(10000.0))
    sides = np.linalg.norm(corners - np.roll(corners, 1, axis=1), axis=-1)
    assert np.allclose(sides, 73.8)


def test_placed_modules_are_tangent_to_the_surface_at_their_centre():
    surface = Asphere(10000.0)
    corners = tangent_corners(semi_frameless(MUST_MODULE, **MUST_PAVING).vertices, surface)
    centre = corners.mean(axis=1)
    assert np.allclose(centre[:, 2], surface.z(centre[:, :2]))
    assert np.allclose(normals(corners), surface.normal(centre[:, :2]))


def test_axial_sphere_on_the_same_sphere_leaves_only_the_tip_plane_error(small_config):
    # positioners sit on the sphere; their tip plane, parallel to the module, is tilted by |p - c| / R against the
    # sphere at a positioner p distant |p - c| from the module centre, and misses its sag ρ² / 2R
    radius = small_config["surface"]["radius"]
    small_config["surface"] = {"type": "asphere", "radius": radius}
    plane = FocalPlane.from_dict({**small_config, "alignment": "axial_sphere", "sphere_radius": radius})
    patrol = small_config["module"]["patrol_radius"]
    offset = np.linalg.norm(plane.module.local(plane.module.positioners), axis=-1).max()
    assert abs(plane.spheres[0, 2] - radius) < 1e-9
    assert np.nanmax(np.abs(plane.fibre_defocus())) <= (offset * patrol + patrol**2 / 2) / radius


def test_module_sphere_fit_on_a_sphere_finds_that_sphere(small_config):
    small_config["surface"] = {"type": "asphere", "radius": 10000.0}
    plane = FocalPlane.from_dict({**small_config, "alignment": "module_sphere_fit"})
    assert np.allclose(plane.spheres[:, 3], 10000.0, rtol=1e-6)


def test_flat_lsq_height_leaves_no_mean_plate_defocus(small_config):
    plane = FocalPlane.from_dict({**small_config, "alignment": "flat_lsq_height"})
    assert np.allclose(np.nanmean(plane.plate_defocus(), axis=1), 0, atol=1e-12)


def test_on_a_sphere_the_fitted_axial_sphere_is_the_surface(small_config):
    small_config["surface"] = {"type": "asphere", "radius": 10000.0}
    plane = FocalPlane.from_dict({**small_config, "alignment": "axial_sphere"})
    assert np.isclose(plane.fixed_sphere_radius, 10000.0, rtol=1e-6)
    assert np.allclose(plane.piston, 0, atol=1e-9)


@pytest.mark.parametrize("alignment", ["fixed_radius_sphere", "axial_sphere"])
def test_a_negative_sphere_radius_raises(small_config, alignment):
    with pytest.raises(ValueError, match="positive sphere_radius"):
        FocalPlane.from_dict({**small_config, "alignment": alignment, "sphere_radius": -9000.0})


def test_module_sphere_fit_on_a_surface_curving_towards_minus_z_raises(small_config):
    small_config["surface"] = {"type": "asphere", "radius": -10000.0}
    with pytest.raises(ValueError, match="curves the other way"):
        FocalPlane.from_dict({**small_config, "alignment": "module_sphere_fit", "sphere_radius": 9000.0})


def test_without_gaps_the_fiducials_cut_each_corner_by_the_hexagon_apothem():
    paving = semi_frameless(MUST_MODULE, diameter=600.0, inner_gap=0.0, group_gap=0.0, fiducial_side=12.0)
    assert np.allclose(paving.corner_cut, np.sqrt(3) / 2 * 12.0)


def test_fixed_radius_sphere_touches_each_module_at_its_centre(small_config):
    plane = FocalPlane.from_dict({**small_config, "alignment": "fixed_radius_sphere", "sphere_radius": 9000.0})
    assert np.allclose(plane.spheres[:, :3] - plane.centres, 9000.0 * plane.normals)


def test_flat_lsq_height_on_the_patrol_discs_weights_each_triangle_by_its_discs(small_config):
    plane = FocalPlane.from_dict({**small_config, "alignment": "flat_lsq_height", "fit_over": "patrol_discs"})
    discs = np.bincount(plane.pairs[1], minlength=len(plane.points))
    assert np.allclose((np.nan_to_num(plane.plate_defocus()) * discs).sum(axis=1), 0, atol=1e-12)
