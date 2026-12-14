"""Tests for the browser-side viewers."""

import base64
import gzip
import html
import json
import os
import re
from pathlib import Path
from types import SimpleNamespace

import mammos_units as u
import numpy as np
import pytest
import pyvista as pv

from tommos_adapter import visualization
from tommos_adapter.visualization import _data, _page, views


def _page_of(output) -> str:
    """Return the page embedded in the iframe of a viewer's HTML output."""
    return html.unescape(re.search(r'srcdoc="([^"]*)"', output.data).group(1))


def _assert_assembled(output, names):
    """Check that a viewer page has its code and data filled in."""
    page = _page_of(output)
    assert "/*MODULES*/" not in page and "/*DATA*/" not in page
    assert f'"names": {str(list(names)).replace(chr(39), chr(34))}' in page


def _data_of(output) -> dict:
    """Return the data embedded in a viewer's HTML output."""
    return json.loads(re.search(r'<script id="data" type="application/json">(.*?)</script>', _page_of(output)).group(1))


def _unpack(packed: str, dtype: str) -> np.ndarray:
    """Decode an array packed by ``_page.pack``."""
    return np.frombuffer(gzip.decompress(base64.b64decode(packed)), dtype=f"<{dtype}")


def _two_tets(regions):
    """Two tetrahedra sharing the face (1, 2, 3), with ``mat_id`` from ``regions``, named ``r<mat_id>``."""
    points = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1], [1, 1, 1]], float)
    grid = pv.UnstructuredGrid({pv.CellType.TETRA: np.array([[0, 1, 2, 3], [4, 1, 2, 3]])}, points)
    grid.cell_data["mat_id"] = regions
    grid.field_data["mat_ids"] = np.unique(regions)
    grid.field_data["mat_names"] = [f"r{i}" for i in np.unique(regions)]
    return grid


def test_tetrahedra_same_region_hides_the_shared_face():
    t = _data.tetrahedra(_two_tets([1, 1]))
    assert len(t.faces) == 6
    assert np.all(t.other == -1)


def test_tetrahedra_different_regions_keep_the_shared_face_once_per_side():
    t = _data.tetrahedra(_two_tets([1, 2]))
    assert len(t.faces) == 8
    shared = np.all(t.faces == [1, 2, 3], axis=1)
    assert sorted(zip(t.owner[shared], t.other[shared], strict=True)) == [(1, 2), (2, 1)]


def test_tetrahedra_keep_points_and_volume(mesh_cube_20):
    mesh_cube_20.cell_data["mat_id"] = np.ones(mesh_cube_20.n_cells, int)
    t = _data.tetrahedra(mesh_cube_20)
    assert np.array_equal(t.points, mesh_cube_20.points)
    assert t.volumes.sum() == pytest.approx(20**3)


def test_tetrahedra_reject_other_cells():
    grid = pv.ImageData(dimensions=(2, 2, 2)).cast_to_unstructured_grid()
    grid.cell_data["mat_id"] = [1]
    with pytest.raises(ValueError, match="tetrahedra"):
        _data.tetrahedra(grid)


def test_tetrahedra_tell_apart_faces_with_large_point_indices():
    # Two tetrahedra without a shared face, whose faces (n-10, n-9, n-8) and (n-10, n-9, n-7) differ only in a
    # large last point index.
    n = 300_000
    points = np.random.default_rng(0).random((n, 3))
    grid = pv.UnstructuredGrid(
        {pv.CellType.TETRA: np.array([[n - 10, n - 9, n - 8, n - 6], [n - 10, n - 9, n - 7, n - 5]])}, points
    )
    grid.cell_data["mat_id"] = [1, 1]
    assert len(_data.tetrahedra(grid).faces) == 8


def test_tetrahedra_keep_outer_faces_of_mat_id_0():
    t = _data.tetrahedra(_two_tets([0, 0]))
    assert len(t.faces) == 6


def test_region_names_follow_mat_ids():
    assert _data.region_names(_two_tets([20, 10])) == {10: "r10", 20: "r20"}


@pytest.mark.parametrize(
    ("change", "message"),
    [
        (lambda g: g.cell_data.remove("mat_id"), "mat_id"),
        (lambda g: g.field_data.remove("mat_ids"), "mat_ids"),
        (lambda g: g.field_data.remove("mat_names"), "mat_names"),
        (lambda g: g.field_data.__setitem__("mat_names", ["a", "b", "c"]), "3 `mat_names`"),
        (lambda g: g.field_data.__setitem__("mat_ids", [10, 30]), r"\[20\]"),
    ],
)
def test_region_names_need_matching_field_data(change, message):
    grid = _two_tets([10, 20])
    change(grid)
    with pytest.raises(ValueError, match=message):
        _data.region_names(grid)


@pytest.mark.parametrize(
    ("length", "unit", "factor"),
    [(1e-9, "nm", 1), (1e-8, "nm", 10), (1e-7, "nm", 100), (1e-6, "μm", 1), (2.5e-3, "mm", 2.5), (1, "m", 1)],
)
def test_length_unit(length, unit, factor):
    grid = _two_tets([1, 1])
    grid.field_data["mesh_unit_length"] = length
    assert _data.length_unit(grid) == (unit, factor)


def test_length_unit_needs_a_positive_mesh_unit_length():
    grid = _two_tets([1, 1])
    grid.field_data["mesh_unit_length"] = 0.0
    with pytest.raises(ValueError, match="positive"):
        _data.length_unit(grid)


def test_length_unit_without_mesh_unit_length():
    assert _data.length_unit(_two_tets([1, 1])) == ("mesh units", 1)


def test_mesh_view_numbers_regions_in_the_order_of_their_names():
    grid = _two_tets([20, 10])
    grid.field_data["mesh_unit_length"] = 1e-8
    data = _data_of(views.mesh_view(grid))
    assert data["names"] == ["r10", "r20"]
    assert _unpack(data["mat"], "u2").tolist() == [2, 1]
    assert sorted(set(_unpack(data["other"], "u2").tolist())) == [0, 1, 2]
    assert (data["unit"], data["scale"]) == ("nm", 10)


def test_magnet_means_are_volume_averages(mesh_cube_mg):
    # For a linear field the volume average over a region is the field at the region's center.
    m = np.zeros((2, mesh_cube_mg.n_points, 3))
    m[0, :, 0] = 1
    m[1, :, 2] = mesh_cube_mg.points[:, 2]
    ids = [1, 2, 3]
    scene = _data.magnetization_scene(mesh_cube_mg, ids, samples_per_axis=4)
    (uniform, sampled), (linear, _) = scene.reduce(m[0]), scene.reduce(m[1])
    np.testing.assert_allclose(uniform, np.tile([1, 0, 0], (3, 1)), atol=1e-12)
    np.testing.assert_allclose(linear[:, 2], scene.centers[:, 2], atol=1e-9)
    assert set(np.unique(scene.face_region)) == {0, 1, 2}
    assert sampled.shape == (len(scene.samples), 3)
    # Every sample point is a mesh node in one of the regions shown.
    regions = np.asarray(mesh_cube_mg.cell_data["mat_id"])
    node = [np.flatnonzero(np.all(mesh_cube_mg.points == p, axis=1))[0] for p in scene.samples]
    for n, r in zip(node, scene.sample_region, strict=True):
        cells = mesh_cube_mg.extract_points(n, adjacent_cells=True, include_cells=True)
        assert ids[r] in regions[cells["vtkOriginalCellIds"]]


def test_ascii_point_array(tmp_path):
    grid = _two_tets([1, 1])
    grid.point_data["m"] = np.arange(15, dtype=float).reshape(5, 3)
    grid.save(tmp_path / "ascii.vtu", binary=False)
    grid.save(tmp_path / "binary.vtu", binary=True)
    ascii_text, binary_text = (tmp_path / "ascii.vtu").read_bytes(), (tmp_path / "binary.vtu").read_bytes()
    np.testing.assert_array_equal(_data._ascii_point_array(ascii_text, "m"), grid.point_data["m"])
    assert _data._ascii_point_array(binary_text, "m") is None
    assert _data._ascii_points(ascii_text) is not None
    assert _data._ascii_points(binary_text) is None


def test_drive_steps_match_micromagneticdata(drive):
    steps = list(_data.DriveSteps(drive, drive.m0, lambda done, detail: None))
    assert len(steps) == drive.n
    for i, m in enumerate(steps):
        np.testing.assert_allclose(m, drive[i]["m"], atol=1e-6)


def _step_file(path, grid, order, m):
    """Save ``grid`` with its points in ``order`` and magnetization ``m`` as an ASCII VTU file."""
    out = pv.UnstructuredGrid(
        {pv.CellType.TETRA: np.argsort(order)[grid.cells_dict[pv.CellType.TETRA]]}, grid.points[order]
    )
    out.point_data["m"] = m[order]
    out.save(path, binary=False)
    return path


def _fake_drive(files):
    """A stand-in for a drive whose steps are in ``files``."""
    return SimpleNamespace(_step_files=files, _m0_path=files[0])


def test_drive_steps_match_points_again_when_they_change(tmp_path):
    reference = _two_tets([1, 1])
    m = np.arange(15, dtype=float).reshape(5, 3)
    files = [
        _step_file(tmp_path / "0.vtu", reference, np.arange(5), m),
        _step_file(tmp_path / "1.vtu", reference, np.arange(5), m + 1),
        _step_file(tmp_path / "2.vtu", reference, np.array([4, 2, 0, 1, 3]), m + 2),
    ]
    steps = list(_data.DriveSteps(_fake_drive(files), reference, lambda done, detail: None))
    for k, step in enumerate(steps):
        np.testing.assert_allclose(step, m + k)


def test_drive_steps_reject_invalid_magnetization(tmp_path):
    reference = _two_tets([1, 1])
    m = np.ones((5, 3))
    bad = m.copy()
    bad[2, 0] = np.nan
    files = [
        _step_file(tmp_path / "0.vtu", reference, np.arange(5), m),
        _step_file(tmp_path / "1.vtu", reference, np.arange(5), bad),
    ]
    with pytest.raises(RuntimeError, match="invalid magnetization"):
        list(_data.DriveSteps(_fake_drive(files), reference, lambda done, detail: None))


def test_render_escapes_data():
    names = ["</script><!--<script>/*MODULES*/ /*DATA*/"]
    output = _page.render(["common"], {"names": names}, 10)
    assert _data_of(output)["names"] == names
    modules = re.search(r'<script id="modules" type="application/json">(.*?)</script>', _page_of(output)).group(1)
    assert set(json.loads(modules)) == {*_page._THREE, "viewer"}


def test_colors_repeat_and_mark_neutral_regions():
    colors = _page.colors([f"grain_{i}" for i in range(10)] + ["grain_boundary"], ("grain_boundary",))
    assert colors[8] == colors[0]
    assert colors[-1] == _page.NEUTRAL_COLOR
    assert _page.colors(["a", "grain_boundary"], "grain_boundary")[1] == _page.NEUTRAL_COLOR


def test_a_region_has_the_same_color_in_every_view(mesh_cube_mg):
    mesh_cube_mg.cell_data["Ms"] = np.isin(mesh_cube_mg.cell_data["mat_id"], [2, 3]).astype(float)
    mesh_cube_mg.point_data["m"] = _uniform(mesh_cube_mg)
    in_mesh = _data_of(visualization.mesh(mesh_cube_mg))
    in_magnetization = _data_of(visualization.magnetization(mesh_cube_mg))
    assert in_magnetization["names"] == ["grain_2", "grain_3"]
    assert in_magnetization["colors"] == in_mesh["colors"][1:3]


def test_render_rejects_non_finite_data():
    with pytest.raises(ValueError, match="JSON"):
        _page.render(["common"], {"centers": [float("nan")]}, 10)


def test_magnetization_of_a_minimization_drive(min_drive):
    data = _data_of(visualization.magnetization(min_drive))
    assert data["labels"] == ["B = +0.000 T"]
    assert data["axis"] is None


def test_hysteresis_needs_a_hysteresis_drive(min_drive):
    with pytest.raises(ValueError, match="hysteresis drive"):
        visualization.hysteresis(min_drive)


def test_mesh(mesh_cube_mg):
    _assert_assembled(visualization.mesh(mesh_cube_mg), ["grain_1", "grain_2", "grain_3", "grain_boundary"])


def test_magnetization_of_a_state(drive):
    _assert_assembled(visualization.magnetization(drive[0]), ["grain_1"])


def test_magnetization_of_a_drive(drive):
    output = visualization.magnetization(drive)
    _assert_assembled(output, ["grain_1"])
    assert '"labels": ["B = ' in _page_of(output)


def test_hysteresis(drive):
    output = visualization.hysteresis(drive)
    _assert_assembled(output, ["grain_1"])
    data = _data_of(output)
    assert (data["B_unit"], data["J_unit"], data["axis"]) == ("T", "T", [0, 0, 1])


def test_hysteresis_view_shows_units_and_a_normalized_field_direction(drive):
    grid = drive.m0
    m = np.zeros((2, grid.n_points, 3))
    data = _data_of(views.hysteresis_view(grid, m, [1, 2] * u.mT, [0.5, 0.6], (3, 0, 4)))
    assert (data["B_unit"], data["J_unit"]) == ("mT", "T")
    assert data["axis"] == pytest.approx([0.6, 0, 0.8])


def test_options_are_passed_on(mesh_cube_mg, drive):
    assert "height:321px" in visualization.mesh(mesh_cube_mg, height=321).data
    labels = ["first", "second"]
    assert _data_of(visualization.magnetization(drive, labels=labels))["labels"] == labels


def test_magnetization_rejects_other_sources():
    with pytest.raises(TypeError, match="Drive"):
        visualization.magnetization(np.zeros((3, 3)))


def test_drive_data_are_read_once_while_the_files_stay_the_same(drive, monkeypatch):
    reads = []
    parse = _data._ascii_point_array
    monkeypatch.setattr(_data, "_ascii_point_array", lambda text, name: reads.append(1) or parse(text, name))
    _data._CACHE.clear()
    visualization.hysteresis(drive)
    assert len(reads) == drive.n
    visualization.magnetization(drive)
    assert len(reads) == drive.n
    step = Path(drive._step_files[0])
    os.utime(step, ns=(step.stat().st_atime_ns, step.stat().st_mtime_ns + 1))
    visualization.hysteresis(drive)
    assert len(reads) == 2 * drive.n


def test_hysteresis_view_checks_step_counts(drive):
    grid = drive.m0
    m = np.zeros((2, grid.n_points, 3))
    with pytest.raises(ValueError, match="same length"):
        views.hysteresis_view(grid, m, [0.0], [0.0, 1.0], (0, 0, 1))
    with pytest.raises(ValueError, match="steps"):
        views.hysteresis_view(grid, m, [0.0], [0.0], (0, 0, 1))
    with pytest.raises(ValueError, match="finite"):
        views.hysteresis_view(grid, m, [0.0, np.nan], [0.0, 1.0], (0, 0, 1))


def test_magnetization_view_reads_an_iterable_of_steps(drive):
    grid = drive.m0
    steps = (np.tile([0.0, 0.0, z], (grid.n_points, 1)) for z in (-1, 0, 1))
    data = _data_of(views.magnetization_view(grid, steps))
    assert data["labels"] is None
    np.testing.assert_allclose(_unpack(data["means"], "f4").reshape(3, 3)[:, 2], [-1, 0, 1])


def _uniform(grid):
    """Uniform magnetization along z on ``grid``."""
    return np.tile([0.0, 0.0, 1.0], (grid.n_points, 1))


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"m": np.zeros((4, 3))}, "shape"),
        ({"m": np.full((5, 3), np.nan)}, "non-finite"),
        ({"m": []}, "no magnetization steps"),
        ({"labels": ["a", "b"]}, "2 labels"),
        ({"axis": (0, 0, 0)}, "axis"),
        ({"axis": (0, 1)}, "axis"),
        ({"regions": [3]}, "regions"),
        ({"regions": []}, "regions"),
        ({"regions": [1, 1]}, "regions"),
        ({"samples_per_axis": 0}, "samples_per_axis"),
        ({"samples_per_axis": 2.5}, "samples_per_axis"),
        ({"samples_per_axis": True}, "samples_per_axis"),
    ],
)
def test_magnetization_view_rejects_invalid_arguments(kwargs, message):
    grid = _two_tets([1, 2])
    with pytest.raises(ValueError, match=message):
        views.magnetization_view(grid, **({"m": _uniform(grid)} | kwargs))


def test_magnetization_view_rejects_a_region_without_cells():
    grid = _two_tets([1, 2])
    grid.field_data["mat_ids"] = [1, 2, 3]
    grid.field_data["mat_names"] = ["r1", "r2", "r3"]
    with pytest.raises(ValueError, match="regions"):
        views.magnetization_view(grid, _uniform(grid), regions=[3])


def test_magnetization_view_needs_a_magnetic_region():
    grid = _two_tets([1, 2])
    grid.cell_data["Ms"] = [0.0, 0.0]
    with pytest.raises(ValueError, match="Ms"):
        views.magnetization_view(grid, _uniform(grid))
    assert _data_of(views.magnetization_view(grid, _uniform(grid), regions=[2]))["names"] == ["r2"]


def test_magnetization_samples_per_axis_sets_the_local_arrow_density(mesh_cube_mg):
    mesh_cube_mg.point_data["m"] = np.tile([0.0, 0.0, 1.0], (mesh_cube_mg.n_points, 1))

    def n_samples(samples_per_axis):
        data = _data_of(visualization.magnetization(mesh_cube_mg, samples_per_axis=samples_per_axis))
        return len(_unpack(data["samples"], "f4")) // 3

    assert 0 < n_samples(2) < n_samples(4)
