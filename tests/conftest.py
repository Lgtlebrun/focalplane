import matplotlib
import pytest

matplotlib.use("Agg")

from focalplane import FocalPlane  # noqa: E402

SMALL = {
    "surface": {"type": "asphere", "radius": 10000.0, "coefficients": [0.0, 4e-11]},
    "module": {"side": 30.0, "positioner_pitch": 5.0, "positioners_per_side": 5, "patrol_radius": 3.0},
    "paving": {"diameter": 260.0, "inner_gap": 0.5, "group_gap": 2.0, "fiducial_side": 4.0},
    "tolerance": 0.05,
    "mesh": 12,
}


@pytest.fixture
def small_config():
    """A small focal plane: 30 mm modules with 12 positioners on a 260 mm plate."""
    return {key: (dict(value) if isinstance(value, dict) else value) for key, value in SMALL.items()}


@pytest.fixture
def small_plane(small_config):
    return FocalPlane.from_dict({**small_config, "alignment": "module_sphere_fit"})
