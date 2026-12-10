import numpy as np
import pytest

from focalplane.module import Module, triangle_mesh

MUST_MODULE = Module(side=73.8, positioner_pitch=6.2, positioners_per_side=11, patrol_radius=3.6)


def test_a_positioner_grid_wider_than_the_module_raises():
    with pytest.raises(ValueError, match="wider than the module"):
        Module(side=73.8, positioner_pitch=8.0, positioners_per_side=11, patrol_radius=3.6)


def test_eleven_places_per_side_give_63_positioners():
    assert len(MUST_MODULE.positioners) == 63


def test_neighbouring_positioners_are_one_pitch_apart():
    xy = MUST_MODULE.local(MUST_MODULE.positioners)
    distance = np.linalg.norm(xy[:, None] - xy[None], axis=-1)
    assert np.isclose(distance[distance > 0].min(), 6.2)


def test_positioner_grid_is_centred_in_the_module():
    assert np.allclose(MUST_MODULE.local(MUST_MODULE.positioners).mean(axis=0), 0)


def test_mesh_triangles_cover_the_module():
    xy = MUST_MODULE.local(triangle_mesh(8))
    u, v = xy[:, 1] - xy[:, 0], xy[:, 2] - xy[:, 0]
    area = 0.5 * np.abs(u[:, 0] * v[:, 1] - u[:, 1] * v[:, 0]).sum()
    assert len(xy) == 64 and np.isclose(area, np.sqrt(3) / 4 * 73.8**2)


def test_patrol_pairs_lie_within_the_patrol_radius():
    points = triangle_mesh(32).mean(axis=1)
    positioner, point = MUST_MODULE.patrol_pairs(points)
    distance = np.linalg.norm(MUST_MODULE.local(points[point]) - MUST_MODULE.local(MUST_MODULE.positioners[positioner]),
                              axis=-1)
    assert len(positioner) > 0 and distance.max() <= 3.6


def test_uncut_removes_only_points_closer_to_a_corner_than_the_cut():
    points = triangle_mesh(32).mean(axis=1)
    assert MUST_MODULE.uncut(points, np.zeros((1, 3))).all()
    kept = MUST_MODULE.uncut(points, np.array([[8.0, 0.0, 0.0]]))[0]
    assert np.array_equal(kept, points[:, 0] <= 1 - 8.0 / MUST_MODULE.height)
