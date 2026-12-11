"""Tests for the browser-side viewers."""

import base64
import gzip
import html
import json
import re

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
    assert "/*CODE*/" not in page and "/*DATA*/" not in page
    assert f'"names": {str(list(names)).replace(chr(39), chr(34))}' in page


def _two_tets(regions):
    """Two tetrahedra sharing the face (1, 2, 3), with ``mat_id`` from ``regions``."""
    points = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1], [1, 1, 1]], float)
    grid = pv.UnstructuredGrid({pv.CellType.TETRA: np.array([[0, 1, 2, 3], [4, 1, 2, 3]])}, points)
    grid.cell_data["mat_id"] = regions
    return grid


def test_tetrahedra_same_region_hides_the_shared_face():
    t = _data.tetrahedra(_two_tets([1, 1]))
    assert len(t.faces) == 6
    assert np.all(t.other == 0)


def test_tetrahedra_different_regions_keep_the_shared_face_once_per_side():
    t = _data.tetrahedra(_two_tets([1, 2]))
    assert len(t.faces) == 8
    shared = np.all(t.faces == [1, 2, 3], axis=1)
    assert sorted(zip(t.owner[shared], t.other[shared], strict=True)) == [(1, 2), (2, 1)]


def test_tetrahedra_split_hexahedra_and_keep_volume():
    grid = pv.ImageData(dimensions=(3, 4, 5), spacing=(1, 2, 3)).cast_to_unstructured_grid()
    grid.cell_data["mat_id"] = np.ones(grid.n_cells, int)
    t = _data.tetrahedra(grid)
    assert np.array_equal(t.points, grid.points)
    assert t.volumes.sum() == pytest.approx(2 * 6 * 12)
    # 52 outer quads of two triangles each; a non-conforming split would also expose inner faces.
    assert len(t.faces) == 104


def test_tetrahedra_need_mat_id():
    grid = _two_tets([1, 1])
    del grid.cell_data["mat_id"]
    with pytest.raises(ValueError, match="mat_id"):
        _data.tetrahedra(grid)


def test_region_names_fall_back_to_numbers():
    assert _data.region_names(_two_tets([1, 3])) == ["region_1", "region_2", "region_3"]


def test_magnet_means_are_volume_averages(mesh_cube_mg):
    # For a linear field the volume average over a region is the field at the region's centre.
    m = np.zeros((2, mesh_cube_mg.n_points, 3))
    m[0, :, 0] = 1
    m[1, :, 2] = mesh_cube_mg.points[:, 2]
    ids = [1, 2, 3]
    magnet = _data.magnet(mesh_cube_mg, m, ids, samples_per_axis=4)
    np.testing.assert_allclose(magnet.means[0], np.tile([1, 0, 0], (3, 1)), atol=1e-12)
    np.testing.assert_allclose(magnet.means[1][:, 2], magnet.centers[:, 2], atol=1e-9)
    assert set(np.unique(magnet.face_region)) == {0, 1, 2}
    assert magnet.m_samples.shape == (2, len(magnet.samples), 3)
    # Every sample point is a mesh node in one of the regions shown.
    regions = np.asarray(mesh_cube_mg.cell_data["mat_id"])
    node = [np.flatnonzero(np.all(mesh_cube_mg.points == p, axis=1))[0] for p in magnet.samples]
    for n, r in zip(node, magnet.sample_region, strict=True):
        cells = mesh_cube_mg.extract_points(n, adjacent_cells=True, include_cells=True)
        assert ids[r] in regions[cells["vtkOriginalCellIds"]]


def test_ascii_point_array(tmp_path):
    grid = _two_tets([1, 1])
    grid.point_data["m"] = np.arange(15, dtype=float).reshape(5, 3)
    grid.save(tmp_path / "ascii.vtu", binary=False)
    grid.save(tmp_path / "binary.vtu", binary=True)
    np.testing.assert_array_equal(_data._ascii_point_array(tmp_path / "ascii.vtu", "m"), grid.point_data["m"])
    assert _data._ascii_point_array(tmp_path / "binary.vtu", "m") is None


def test_drive_magnetization_matches_micromagneticdata(drive):
    grid, m = _data.drive_magnetization(drive, lambda done, detail: None)
    assert grid.n_points == drive.m0.n_points
    for i in range(drive.n):
        np.testing.assert_allclose(m[i], drive[i]["m"], atol=1e-6)


def test_render_escapes_data():
    page = _page_of(_page.render(["common"], {"names": ["</script><!--<script>/*CODE*/"]}, 10))
    data = page[page.index('<script id="data"') :]
    assert "</script><!--" not in data.split("</script>", 1)[0]


def test_colors_repeat_and_mark_neutral_regions():
    colors = _page.colors([f"grain_{i}" for i in range(10)] + ["grain_boundary"], ("grain_boundary",))
    assert colors[8] == colors[0]
    assert colors[-1] == _page.NEUTRAL_COLOR


def test_mesh(mesh_cube_mg):
    _assert_assembled(visualization.mesh(mesh_cube_mg), ["grain_1", "grain_2", "grain_3", "grain_boundary"])


def test_magnetization_of_a_state(drive):
    _assert_assembled(visualization.magnetization(drive[0]), ["grain_1"])


def test_magnetization_of_a_drive(drive):
    output = visualization.magnetization(drive)
    _assert_assembled(output, ["grain_1"])
    assert '"labels": ["B = ' in _page_of(output)


def test_hysteresis(drive):
    _assert_assembled(visualization.hysteresis(drive), ["grain_1"])


def test_hysteresis_view_checks_step_counts(drive):
    grid = drive.m0
    with pytest.raises(ValueError, match="steps"):
        views.hysteresis_view(grid, np.zeros((2, grid.n_points, 3)), [0.0], [0.0, 1.0], (0, 0, 1))


def test_magnetization_samples_per_axis_sets_the_local_arrow_density(mesh_cube_mg):
    mesh_cube_mg.point_data["m"] = np.tile([0.0, 0.0, 1.0], (mesh_cube_mg.n_points, 1))

    def n_samples(samples_per_axis):
        page = _page_of(visualization.magnetization(mesh_cube_mg, samples_per_axis=samples_per_axis))
        packed = json.loads(re.search(r'<script id="data" type="application/json">(.*?)</script>', page).group(1))
        return len(gzip.decompress(base64.b64decode(packed["samples"]))) // 12

    assert 0 < n_samples(2) < n_samples(4)
