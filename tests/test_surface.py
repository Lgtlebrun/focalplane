import numpy as np
import pytest

from focalplane.surface import (Asphere, axial_lsq_sphere, fit_sphere, sphere_z, surface_from_dict,
                                vertex_edge_radius)

MUST_LIKE = Asphere(radius=11698.7, coefficients=(0.0, 3.76762e-11, -5.86796e-17))


def test_asphere_without_terms_is_the_sphere_through_the_vertex():
    r = np.linspace(0, 600, 50)
    assert np.allclose(Asphere(10000.0).sag(r), 10000.0 - np.sqrt(10000.0**2 - r**2))


def test_slope_and_second_derivative_match_finite_differences():
    r, h = np.linspace(10, 590, 30), 1e-3
    assert np.allclose(MUST_LIKE.slope(r), (MUST_LIKE.sag(r + h) - MUST_LIKE.sag(r - h)) / (2 * h), rtol=1e-6)
    assert np.allclose(MUST_LIKE.second_derivative(r), (MUST_LIKE.slope(r + h) - MUST_LIKE.slope(r - h)) / (2 * h),
                       rtol=1e-6)


def test_normal_of_a_sphere_points_to_its_centre():
    xy = np.array([[0.0, 0.0], [300.0, -200.0], [-450.0, 100.0]])
    point = np.column_stack([xy, Asphere(10000.0).z(xy)])
    expected = (np.array([0.0, 0.0, 10000.0]) - point) / 10000.0
    assert np.allclose(Asphere(10000.0).normal(xy), expected)


def test_curvature_radii_of_a_sphere_equal_its_radius():
    along, around = Asphere(10000.0).curvature_radii(np.array([0.0, 200.0, 500.0]))
    assert np.allclose(along, 10000.0) and np.allclose(around, 10000.0)


def test_mean_curvature_radius_matches_the_principal_radii():
    r = np.array([0.0, 150.0, 400.0, 590.0])
    along, around = MUST_LIKE.curvature_radii(r)
    numerical = MUST_LIKE.mean_curvature_radius(np.column_stack([r, np.zeros_like(r)]))
    assert np.allclose(numerical, 2 / (1 / along + 1 / around), rtol=1e-6)


def test_fit_sphere_recovers_a_known_sphere():
    truth = np.array([3.0, -2.0, 9000.0, 9000.5])
    xy = np.random.default_rng(1).uniform(-40, 40, (500, 2))
    fitted = fit_sphere(xy, sphere_z(xy, truth), truth * [1, 1, 1.05, 1.05])
    assert np.allclose(fitted, truth, rtol=1e-8)


def test_fit_sphere_keeps_a_fixed_radius():
    truth = np.array([0.0, 0.0, 9000.0, 9000.0])
    xy = np.random.default_rng(2).uniform(-40, 40, (500, 2))
    assert fit_sphere(xy, sphere_z(xy, truth), truth + [1, 1, 50, 0], radius=8000.0)[3] == 8000.0


def test_axial_lsq_sphere_of_a_sphere_is_itself():
    radius, height = axial_lsq_sphere(Asphere(10000.0), 500.0)
    assert np.isclose(radius, 10000.0, rtol=1e-6) and abs(height) < 1e-6
    assert np.isclose(axial_lsq_sphere(Asphere(10000.0), 500.0, through_vertex=True)[0], 10000.0, rtol=1e-6)


def test_vertex_edge_radius_of_a_sphere_is_its_radius():
    assert np.isclose(vertex_edge_radius(Asphere(10000.0), 500.0), 10000.0)


def test_unknown_surface_type_raises():
    with pytest.raises(ValueError, match="surface type"):
        surface_from_dict({"type": "paraboloid", "radius": 1.0})


def test_to_dict_rebuilds_the_asphere():
    assert surface_from_dict(MUST_LIKE.to_dict()) == MUST_LIKE
