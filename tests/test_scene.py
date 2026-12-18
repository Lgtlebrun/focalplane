import dataclasses
import json
import re
from pathlib import Path
from threading import Thread
from urllib.error import HTTPError
from urllib.request import urlopen

import numpy as np
import pytest
import yaml
from scipy.optimize import minimize
from scipy.spatial.transform import Rotation

from focalplane import ALIGNMENTS, FocalPlane, Module
from focalplane.cli import main, server, summary_line
from focalplane.focalplane import describe
from focalplane.scene import bodies, clearance, fiducial_hexagons, outlines, scene_data
from focalplane.surface import sphere_z

MUST_CONFIG = Path(__file__).parents[1] / "configs" / "must.yaml"
SQUARE = np.array([[0, 0, 0], [1, 0, 0], [1, 0.5, 0], [1, 1, 0], [0, 1, 0], [0, 0.5, 0]], dtype=float)


@pytest.fixture(scope="module")
def must_tangent():
    """MUST with its 610 mm bodies, flat tangent modules, coarse mesh."""
    config = yaml.safe_load(MUST_CONFIG.read_text())
    return FocalPlane.from_dict({**config, "alignment": "tangent", "mesh": 12})


def cube(shift):
    """A unit cube as a body: a square front (6 points, two on its sides) at z = 0, back at z = -1, moved by `shift`."""
    return bodies(SQUARE[None] + shift, np.array([[0.5, 0.5, 0.0]]) + shift, np.array([[0.0, 0.0, 1.0]]), 1.0)[0]


def distance(a, b) -> float:
    """Distance between the convex hulls of the points a and b (12, 3), by direct minimisation."""
    k = len(a)

    def gap(w):
        return np.sum((w[:k] @ a - w[k:] @ b) ** 2)

    constraints = [{"type": "eq", "fun": lambda w: w[:k].sum() - 1}, {"type": "eq", "fun": lambda w: w[k:].sum() - 1}]
    result = minimize(gap, np.full(2 * k, 1 / k), method="SLSQP", bounds=[(0, 1)] * 2 * k, constraints=constraints,
                      options={"ftol": 1e-14, "maxiter": 500})
    return float(np.sqrt(max(result.fun, 0.0)))


def test_outline_is_the_triangle_less_its_cut_corners(must_tangent):
    plane = must_tangent
    outline = outlines(plane.corners, plane.paving.corner_cut, plane.module.height)
    p = outline - plane.centres[:, None]
    area = 0.5 * np.linalg.norm(np.cross(p, np.roll(p, -1, axis=1)).sum(axis=1), axis=-1)
    cut = np.clip(plane.paving.corner_cut, 0, None)
    expected = np.sqrt(3) / 4 * plane.module.side**2 - (cut**2).sum(axis=1) / np.sqrt(3)
    assert outline.shape == (plane.n_modules, 6, 3) and np.allclose(area, expected)
    assert np.allclose(np.einsum("mvk,mk->mv", p, plane.normals), 0, atol=1e-9)


def test_clearance_of_cubes_one_apart_is_one():
    assert clearance(cube(np.zeros(3))[None], cube(np.array([2.0, 0, 0]))[None])[0] == pytest.approx(1.0)


def test_clearance_of_overlapping_cubes_is_minus_the_overlap():
    assert clearance(cube(np.zeros(3))[None], cube(np.array([0.75, 0, 0]))[None])[0] == pytest.approx(-0.25)


def test_clearance_tells_apart_touching_and_separated_tilted_bodies_and_bounds_their_distance():
    rng = np.random.default_rng(3)
    triangle = np.array([[0, 2, 0], [-np.sqrt(3), -1, 0], [np.sqrt(3), -1, 0]], dtype=float)
    outline = outlines(triangle[None], np.array([[0.4, 0.0, 0.7]]), 3.0)[0]
    shapes = []
    for _ in range(40):
        turn = Rotation.random(random_state=rng).as_matrix()
        shift = rng.uniform(-3, 3, 3)
        shapes.append(bodies((outline @ turn.T + shift)[None], shift[None], (turn @ [0, 0, 1.0])[None], 4.0,
                             rng.uniform(0.7, 1.3))[0])
    a, b = np.array(shapes[::2]), np.array(shapes[1::2])
    sat = clearance(a, b)
    exact = np.array([distance(x, y) for x, y in zip(a, b)])
    clear = np.abs(sat) > 1e-3
    assert np.array_equal(sat[clear] > 0, exact[clear] > 1e-6) and np.all(sat <= exact + 1e-6)


def test_straight_must_bodies_do_not_collide_and_come_closest_at_the_half_millimetre_gap(must_tangent):
    _, gaps = must_tangent.clearances()
    assert gaps.min() == pytest.approx(0.5, abs=0.01)


def test_must_bodies_wider_at_the_back_collide(must_tangent):
    wide = dataclasses.replace(must_tangent, module=dataclasses.replace(must_tangent.module, body_back_side=80.0))
    assert (wide.clearances()[1] < 0).any()


def test_clearances_need_a_body_length(small_plane):
    with pytest.raises(ValueError, match="body_length"):
        small_plane.clearances()


def test_a_negative_body_length_raises():
    with pytest.raises(ValueError, match="body_length"):
        Module(side=73.8, positioner_pitch=6.2, positioners_per_side=11, patrol_radius=3.6, body_length=-1.0)


def test_fiducial_hexagons_lie_tangent_to_the_surface(small_plane):
    paving, surface = small_plane.paving, small_plane.surface
    hexagons = fiducial_hexagons(paving.fiducials, paving.fiducial_side, surface)
    centre = hexagons.mean(axis=1)
    sides = np.linalg.norm(hexagons - np.roll(hexagons, 1, axis=1), axis=-1)
    flat = np.einsum("fvk,fk->fv", hexagons - centre[:, None], surface.normal(paving.fiducials))
    assert np.allclose(centre[:, 2], surface.z(paving.fiducials)) and np.allclose(sides, paving.fiducial_side)
    assert np.allclose(flat, 0, atol=1e-9)


def test_on_its_own_sphere_a_fibre_at_its_positioner_centre_sits_on_that_sphere(small_plane):
    p = small_plane.positioners
    expected = sphere_z(p[..., :2], small_plane.spheres[:, None]) - small_plane.surface.z(p[..., :2])
    assert np.allclose(small_plane.defocus_at(small_plane.module.positioners), expected, atol=1e-12)


@pytest.fixture
def small_with_radius(small_config):
    """The small focal plane with a sphere radius, flat tangent modules."""
    return {**small_config, "alignment": "tangent", "sphere_radius": 9000.0}


def test_every_alignment_has_a_description_and_a_strategy(small_with_radius):
    plane = FocalPlane.from_dict(small_with_radius)
    for name in ALIGNMENTS:
        placed = dataclasses.replace(plane, alignment=name)
        modules, positioners, *radius = placed.strategy
        assert placed.description == describe(name, 9000.0) and modules.startswith("Modules: ")
        assert positioners.startswith("Positioners: ")
        assert radius == (["Sphere radius 9000.0 mm: given in the configuration."]
                          if name in ("fixed_radius_sphere", "axial_sphere") else [])
    assert describe("axial_sphere", 9000.0) == "positioners on one 9.00 m sphere on the axis"
    assert describe("axial_sphere") == "positioners on one sphere on the axis"


def test_the_piston_follows_the_alignment(small_with_radius):
    tangent = FocalPlane.from_dict(small_with_radius)
    flat = dataclasses.replace(tangent, alignment="flat_lsq_height")
    assert np.allclose(tangent.piston, 0, atol=1e-12)
    assert np.allclose(flat.piston, (flat.corners - tangent.corners)[..., 2].mean(axis=1))
    assert np.ptp(flat.piston) > 1e-4                                         # the check is not between zeros


def test_scene_data_holds_the_summary_and_the_per_module_values_in_micrometres(small_plane):
    data = scene_data(small_plane, mesh=4)
    summary = small_plane.summary()
    assert data["alignment"] == "module_sphere_fit" and list(data["alignments"]) == list(ALIGNMENTS)
    assert data["summary"] == {"worst": round(1e3 * summary["worst"], 1), "worst_module": summary["worst_module"],
                               "in_focus": round(100 * summary["in_focus"], 1)}
    assert np.allclose(data["lift"], 1e3 * small_plane.lift, atol=0.005)
    assert np.allclose(data["piston"], 1e3 * small_plane.piston, atol=0.005)
    assert data["tolerance"] == 1e3 * small_plane.tolerance


def test_the_server_places_the_modules_again_for_another_alignment(small_plane, tmp_path):
    path = small_plane.view(tmp_path / "viewer", mesh=4)
    httpd = server(path, 0, small_plane, mesh=4)
    Thread(target=httpd.serve_forever, daemon=True).start()
    try:
        url = f"http://127.0.0.1:{httpd.server_port}"
        assert urlopen(url + "/").read() == path.read_bytes()
        data = json.loads(urlopen(url + "/scene?alignment=flat_lsq_height").read())
        assert data["alignment"] == "flat_lsq_height" and data["description"] == describe("flat_lsq_height")
        for bad, reason in (("nothing", "unknown alignment"), ("best_height", "unknown alignment")):
            with pytest.raises(HTTPError) as error:
                urlopen(url + f"/scene?alignment={bad}")
            assert error.value.code == 400 and reason in error.value.read().decode()
    finally:
        httpd.shutdown()
        httpd.server_close()


def test_view_command_writes_the_viewer_with_the_alignment_asked_and_serves_it(small_config, tmp_path, monkeypatch,
                                                                                capsys):
    config = tmp_path / "small.yaml"
    config.write_text(yaml.safe_dump(small_config))
    monkeypatch.chdir(tmp_path)
    main([str(config), "--alignment", "flat_lsq_height", "--no-serve"])
    path = tmp_path / "figures" / "small_flat_lsq_height.html"
    data = json.loads(re.search(r"const DATA = (.*?);</script>", path.read_text(), flags=re.S).group(1))
    plane = FocalPlane.from_dict({**small_config, "alignment": "flat_lsq_height"})
    assert data["description"] == plane.description
    assert capsys.readouterr().out.splitlines()[-1] == summary_line(plane)
    assert summary_line(plane).startswith(f"flat_lsq_height: worst defocus {1e3 * plane.summary()['worst']:.1f} µm")

    httpd = server(path, 0)
    Thread(target=httpd.serve_forever, daemon=True).start()
    try:
        url = f"http://127.0.0.1:{httpd.server_port}"
        assert urlopen(url + "/").read() == path.read_bytes()
        with pytest.raises(HTTPError):
            urlopen(url + "/favicon.ico")
    finally:
        httpd.shutdown()
        httpd.server_close()


def test_view_writes_one_html_file_with_the_data_and_three_js(small_config, tmp_path):
    small_config["module"]["body_length"] = 100.0
    path = FocalPlane.from_dict(small_config).view(tmp_path / "viewer")
    html = path.read_text()
    data = json.loads(re.search(r"const DATA = (.*?);</script>", html, flags=re.S).group(1))
    assert path.name == "viewer.html" and "three.js 0.187.0" in html and not re.search(r'(src|href)="https?:', html)
    assert len(data["plates"]) == len(data["backs"]) and len(data["pairs"]) == len(data["clearance"]) > 0
