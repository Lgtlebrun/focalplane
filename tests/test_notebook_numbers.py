"""The numbers notebooks/focalPlane.ipynb printed for MUST (configs/must.yaml, mesh 64), at the precision printed.

The notebook kept each module's (x, y) corners from the paving, the package keeps its true side in 3D: two values
differ in their last printed digit (0.1 µm on a gap, 9 mm on a sphere radius) and are pinned to the package's own.
The notebook used a sphere radius of 10477.594 mm and counted every fibre at every point it reaches; the tests do the
same where they compare with it.
"""
import dataclasses
from pathlib import Path

import numpy as np
import pytest

from focalplane import FocalPlane, semi_frameless

CONFIG = Path(__file__).parents[1] / "configs" / "must.yaml"


def printed(value: float, text: str) -> bool:
    """Whether `value`, written with as many decimals as `text`, reads `text`."""
    return f"{value:.{len(text.partition('.')[2])}f}" == text


def statistics(dz):
    """Largest |dz| (µm), its rms (µm) and the percentage within ±50 µm, NaN left out."""
    dz = 1e3 * np.abs(dz[~np.isnan(dz)])
    return dz.max(), np.sqrt(np.mean(dz**2)), 100 * np.mean(dz <= 50)


def raised(plane, tangent):
    """Lowest and highest height (µm) of the module centres above the tangent ones."""
    shift = 1e3 * (plane.centres[:, 2] - tangent.centres[:, 2])
    return shift.min(), shift.max()


NOTEBOOK_RADIUS = 10477.594


@pytest.fixture(scope="module")
def module_sphere_fit():
    return FocalPlane.from_config(CONFIG)


@pytest.fixture(scope="module")
def tangent(module_sphere_fit):
    return dataclasses.replace(module_sphere_fit, alignment="tangent")


@pytest.fixture(scope="module")
def flat(module_sphere_fit):
    return dataclasses.replace(module_sphere_fit, alignment="flat_lsq_height")


@pytest.fixture(scope="module")
def flat_discs(module_sphere_fit):
    return dataclasses.replace(module_sphere_fit, alignment="flat_lsq_height", fit_over="patrol_discs")


@pytest.fixture(scope="module")
def axial_sphere(module_sphere_fit):
    return dataclasses.replace(module_sphere_fit, alignment="axial_sphere", sphere_radius=NOTEBOOK_RADIUS)


def test_372_modules_fit_the_plate_with_a_5_2_mm_margin_and_tilt_up_to_3_1_deg(tangent):
    assert tangent.n_modules == 372
    assert printed(tangent.paving.margin, "5.2") and printed(np.degrees(tangent.tilt.max()), "3.1")


def test_a_module_at_the_plate_centre_gives_373_modules(tangent):
    paving = semi_frameless(tangent.module, **{**tangent.paving.to_dict(), "centre": "module"})
    assert len(paving.vertices) == 373


def test_211_fiducials_cut_4_8_percent_of_the_module_area(tangent):
    assert len(tangent.paving.fiducials) == 211 and printed(100 * (1 - tangent.uncut.mean()), "4.8")


def test_a_patrol_disc_holds_71_triangles_and_the_fibres_reach_96_percent_of_the_uncut_area(tangent):
    reached = np.isin(np.arange(len(tangent.points)), tangent.pairs[1]) & tangent.uncut
    assert printed(len(tangent.pairs[0]) / len(tangent.module.positioners), "71")
    assert printed(100 * reached.sum() / tangent.uncut.sum(), "96")


def test_tangent_modules_leave_75_um_rms_25_um_on_the_module(tangent):
    worst, rms, within = statistics(tangent.plate_defocus())
    assert printed(worst, "75") and printed(rms, "25") and printed(within, "95.6")


def test_flat_lsq_height_raises_the_modules_16_to_22_um_and_leaves_54_um(tangent, flat):
    worst, rms, within = statistics(flat.plate_defocus())
    low, high = raised(flat, tangent)
    assert printed(low, "16") and printed(high, "22")
    assert printed(worst, "54") and printed(rms, "14") and printed(within, "100.0")


def test_tangent_modules_leave_66_5_um_where_the_fibres_reach(tangent):
    worst, rms, within = statistics(tangent.defocus_map())
    assert worst == pytest.approx(66.46, abs=0.01)                 # the notebook printed 67
    assert printed(rms, "24") and printed(within, "96.6")


def test_flat_lsq_height_leaves_45_um_where_the_fibres_reach(flat):
    worst, rms, within = statistics(flat.defocus_map())
    assert printed(worst, "45") and printed(rms, "14") and printed(within, "100.0")


def test_flat_lsq_height_on_the_patrol_discs_raises_the_modules_15_to_20_um_and_leaves_46_um(tangent, flat_discs):
    worst, rms, within = statistics(flat_discs.defocus_map())
    low, high = raised(flat_discs, tangent)
    assert printed(low, "15") and printed(high, "20")
    assert printed(worst, "46") and printed(rms, "14") and printed(within, "100.0")


def test_module_spheres_of_9_34_to_12_48_m_leave_16_4_um(module_sphere_fit):
    worst, rms, within = statistics(module_sphere_fit.fibre_defocus())
    assert printed(module_sphere_fit.spheres[:, 3].min() / 1e3, "9.34")
    assert module_sphere_fit.spheres[:, 3].max() / 1e3 == pytest.approx(12.481, abs=0.001)   # the notebook: 12.49
    assert printed(worst, "16.4") and printed(rms, "3.6") and printed(within, "100.0")


def test_one_axial_sphere_of_10_48_m_leaves_362_um(axial_sphere):
    worst, rms, within = statistics(axial_sphere.fibre_defocus())
    assert printed(1e3 * (axial_sphere.spheres[0, 2] - NOTEBOOK_RADIUS), "-0.4")
    assert printed(worst, "362") and printed(rms, "168") and printed(within, "14.4")


def test_fixed_radius_spheres_of_10_48_m_leave_19_5_um(module_sphere_fit):
    # not printed by the notebook: the package's own value, kept from changing
    plane = dataclasses.replace(module_sphere_fit, alignment="fixed_radius_sphere", sphere_radius=NOTEBOOK_RADIUS)
    worst, rms, _ = statistics(plane.fibre_defocus())
    assert printed(worst, "19.5") and printed(rms, "3.8")


def test_the_surface_least_squares_sphere_of_10_11_m_halves_the_axial_sphere_rms(module_sphere_fit):
    # not printed by the notebook: the package's own values with the configuration's sphere_radius "fit"
    plane = dataclasses.replace(module_sphere_fit, alignment="axial_sphere")
    summary = plane.summary()
    assert printed(plane.fixed_sphere_radius, "10112.7")
    assert printed(1e3 * summary["worst"], "280") and printed(1e3 * summary["rms"], "82")
    assert printed(100 * summary["in_focus"], "39.1")
