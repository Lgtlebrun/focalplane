import dataclasses
from pathlib import Path

import numpy as np
import pytest
import yaml

from focalplane import ALIGNMENTS, FocalPlane
from focalplane.plotting import ALIGNMENT_COLOURS, SPARE_COLOURS, colours_for, save

MUST_CONFIG = Path(__file__).parents[1] / "configs" / "must.yaml"


def test_must_config_builds_372_modules_of_63_positioners():
    config = yaml.safe_load(MUST_CONFIG.read_text())
    plane = FocalPlane.from_dict({**config, "alignment": "tangent", "mesh": 12})
    assert plane.n_modules == 372 and plane.lift.shape == (372, 63)


def test_a_mesh_too_coarse_for_the_patrol_discs_raises_with_the_mesh_that_works():
    config = yaml.safe_load(MUST_CONFIG.read_text())
    with pytest.raises(ValueError, match=r"9 of the 63 patrol discs .* mesh >= 12"):
        FocalPlane.from_dict({**config, "alignment": "tangent", "mesh": 8})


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


def test_a_focal_plane_cannot_be_changed_in_place(small_plane):
    with pytest.raises(dataclasses.FrozenInstanceError):
        small_plane.alignment = "tangent"


def test_replace_reruns_the_alignment(small_plane):
    flat = dataclasses.replace(small_plane, alignment="tangent")
    assert flat.spheres is None and small_plane.spheres is not None


def test_to_dict_rebuilds_the_same_focal_plane_through_yaml(small_plane):
    again = FocalPlane.from_dict(yaml.safe_load(yaml.safe_dump(small_plane.to_dict())))
    assert again.to_dict() == small_plane.to_dict() and again.summary() == small_plane.summary()


@pytest.mark.parametrize("alignment", ALIGNMENTS)
def test_a_module_at_the_plate_centre_is_placed_by_every_alignment(small_config, alignment):
    small_config["paving"]["centre"] = "module"
    plane = FocalPlane.from_dict({**small_config, "alignment": alignment, "sphere_radius": 9000.0})
    assert np.isfinite(plane.corners).all() and np.isfinite(plane.lift).all()


@pytest.mark.parametrize("alignment", ALIGNMENTS)
def test_every_alignment_has_a_description_and_a_colour(small_plane, alignment):
    plane = dataclasses.replace(small_plane, alignment=alignment, sphere_radius=9000.0)
    assert plane.description and alignment in ALIGNMENT_COLOURS


def test_flat_modules_have_fibres_in_the_plate(small_config):
    plane = FocalPlane.from_dict({**small_config, "alignment": "best_height"})
    assert np.array_equal(plane.lift, np.zeros_like(plane.lift))


def test_a_tangent_module_at_the_centre_of_a_sphere_misses_it_by_the_sphere_sag(small_config):
    radius = 10000.0
    small_config["surface"] = {"type": "asphere", "radius": radius}
    small_config["paving"]["centre"] = "module"
    plane = FocalPlane.from_dict({**small_config, "alignment": "tangent"})
    m = np.argmin(plane.centre_distance)
    rho = np.linalg.norm(plane.module.local(plane.points), axis=-1)
    sag = radius - np.sqrt(radius**2 - rho**2)
    assert np.allclose(plane.plate_defocus()[m], np.where(plane.uncut[m], -sag, np.nan), atol=1e-12, equal_nan=True)


def test_defocus_map_is_nan_in_the_fiducial_cuts(small_plane):
    assert np.isnan(small_plane.defocus_map()[~small_plane.uncut]).all()


def test_defocus_map_is_the_fibre_defocus_of_the_nearest_positioner(small_plane):
    positioner, point = small_plane.pairs
    nearest = positioner == small_plane.module.nearest_positioner(small_plane.points)[point]
    assert np.allclose(small_plane.defocus_map()[:, point[nearest]], small_plane.fibre_defocus()[:, nearest],
                       atol=1e-12, equal_nan=True)


def test_save_adds_pdf_to_a_path_without_suffix(tmp_path):
    import matplotlib.pyplot as plt

    fig, _ = plt.subplots()
    assert save(fig, tmp_path / "figure") == tmp_path / "figure.pdf"
    assert (tmp_path / "figure.pdf").exists()


def test_a_repeated_alignment_gets_a_spare_colour():
    assert colours_for(["best_height", "best_height"]) == [ALIGNMENT_COLOURS["best_height"], SPARE_COLOURS[0]]


def test_more_repeats_than_spare_colours_raise():
    with pytest.raises(ValueError, match="no distinct colour left"):
        colours_for(["tangent"] * (len(SPARE_COLOURS) + 2))


def test_worst_vs_radius_refuses_two_planes_with_one_label(small_plane):
    with pytest.raises(ValueError, match="different label"):
        small_plane.plot_worst_vs_radius(others={small_plane.description: small_plane})


PLOTS = {
    "surface_3d.pdf": lambda plane, folder: plane.surface.plot_3d(130.0, folder / "surface_3d"),
    "profile.pdf": lambda plane, folder: plane.surface.plot_profile(130.0, {"sphere": (9000.0, 0.0)},
                                                                    folder / "profile"),
    "tilt.gif": lambda plane, folder: plane.surface.tilt_animation(130.0, folder / "tilt", elevations=[5, 25, 45]),
    "module.pdf": lambda plane, folder: plane.module.plot(folder / "module", corner_cut=[2.0, 2.0, 2.0], mesh=4),
    "module_cut.pdf": lambda plane, folder: plane.plot_module(figpath=folder / "module_cut"),
    "layout.pdf": lambda plane, folder: plane.plot_layout(folder / "layout"),
    "defocus.pdf": lambda plane, folder: plane.plot_defocus(folder / "defocus", zoom=True),
    "plate.pdf": lambda plane, folder: plane.plot_defocus(folder / "plate", kind="plate"),
    "worst.pdf": lambda plane, folder: plane.plot_worst_vs_radius(
        folder / "worst", others={"flat": dataclasses.replace(plane, alignment="best_height")}),
    "radii.pdf": lambda plane, folder: plane.plot_sphere_radii(folder / "radii"),
}


@pytest.mark.parametrize("name", PLOTS)
def test_plot_method_writes_its_file(small_plane, tmp_path, name):
    import matplotlib.pyplot as plt

    PLOTS[name](small_plane, tmp_path)
    plt.close("all")
    assert [p.name for p in tmp_path.iterdir()] == [name]
