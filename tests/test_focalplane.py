import dataclasses
from pathlib import Path

import numpy as np
import pytest
import yaml

from focalplane import FocalPlane
from focalplane.plotting import save

MUST_CONFIG = Path(__file__).parents[1] / "configs" / "must.yaml"


def test_must_config_builds_372_modules_of_63_positioners():
    config = yaml.safe_load(MUST_CONFIG.read_text())
    plane = FocalPlane.from_dict({**config, "alignment": "tangent", "mesh": 8})
    assert plane.n_modules == 372 and plane.lift.shape == (372, 63)


def test_unknown_alignment_lists_the_valid_ones(small_config):
    with pytest.raises(ValueError, match="own_sphere"):
        FocalPlane.from_dict({**small_config, "alignment": "spherical"})


def test_unknown_fit_over_raises(small_config):
    with pytest.raises(ValueError, match="fit_over"):
        FocalPlane.from_dict({**small_config, "fit_over": "everything"})


def test_missing_section_is_named(small_config):
    del small_config["paving"]
    with pytest.raises(ValueError, match="paving"):
        FocalPlane.from_dict(small_config)


def test_flat_modules_have_fibres_in_the_plate(small_config):
    plane = FocalPlane.from_dict({**small_config, "alignment": "best_height"})
    assert np.array_equal(plane.lift, np.zeros_like(plane.lift))


def test_defocus_map_is_nan_in_the_fiducial_cuts(small_plane):
    assert np.isnan(small_plane.defocus_map()[~small_plane.kept]).all()


def test_summary_worst_bounds_the_rms(small_plane):
    summary = small_plane.summary()
    assert 0 < summary["rms"] <= summary["worst"] and 0 <= summary["within"] <= 1


def test_replace_reruns_the_alignment(small_plane):
    flat = dataclasses.replace(small_plane, alignment="tangent")
    assert flat.spheres is None and small_plane.spheres is not None


def test_save_adds_pdf_to_a_path_without_suffix(tmp_path):
    import matplotlib.pyplot as plt

    fig, _ = plt.subplots()
    assert save(fig, tmp_path / "figure") == tmp_path / "figure.pdf"
    assert (tmp_path / "figure.pdf").exists()


def test_every_plot_method_writes_its_file(small_plane, tmp_path):
    import matplotlib.pyplot as plt

    surface, r_max = small_plane.surface, small_plane.paving.diameter / 2
    surface.plot_3d(r_max, tmp_path / "surface_3d")
    surface.plot_profile(r_max, {"sphere": (9000.0, 0.0)}, tmp_path / "profile")
    surface.tilt_animation(r_max, tmp_path / "tilt", elevations=[5, 25, 45])
    small_plane.module.plot(tmp_path / "module", corner_cut=[2.0, 2.0, 2.0], mesh=4)
    small_plane.plot_module(figpath=tmp_path / "module_cut")
    small_plane.plot_layout(tmp_path / "layout")
    small_plane.plot_defocus(tmp_path / "defocus", zoom=True)
    small_plane.plot_defocus(tmp_path / "plate", kind="plate")
    flat = dataclasses.replace(small_plane, alignment="best_height")
    small_plane.plot_worst_vs_radius(tmp_path / "worst", others={"flat": flat})
    small_plane.plot_sphere_radii(tmp_path / "radii")
    plt.close("all")
    expected = ["surface_3d.pdf", "profile.pdf", "tilt.gif", "module.pdf", "module_cut.pdf", "layout.pdf",
                "defocus.pdf", "plate.pdf", "worst.pdf", "radii.pdf"]
    assert sorted(p.name for p in tmp_path.iterdir()) == sorted(expected)
