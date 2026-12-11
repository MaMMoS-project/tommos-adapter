"""Lower-level viewers behind :mod:`tommos_adapter.visualization`, with more options.

The public functions ``mesh``, ``magnetization`` and ``hysteresis`` choose these options from a mesh or drive. Call
the functions here directly to show other regions, other magnetization arrays, or more sample points.
"""

from collections.abc import Sequence

import numpy as np
import pyvista as pv
from IPython.display import HTML

from . import _data, _page

NEUTRAL = ("grain_boundary",)
"""Names of the regions drawn in grey by default."""


def mesh_view(grid: pv.UnstructuredGrid, *, neutral: Sequence[str] = NEUTRAL, height: int = 560) -> HTML:
    """Show the regions of ``grid`` cut by an axis-aligned plane that a slider moves.

    Args:
        grid: Mesh with ``mat_id`` cell data; ``mat_id`` ``i`` is named by ``mat_names[i - 1]`` in the field data.
            Cells other than tetrahedra are split into tetrahedra.
        neutral: Names of the regions drawn in grey rather than in a colour.
        height: Height of the output in pixels.

    Returns:
        An IPython ``HTML`` object holding the viewer in an ``<iframe>``.
    """
    t = _data.tetrahedra(grid)
    names = _data.region_names(grid)
    volume = t.volumes
    data = {
        "lo": list(grid.bounds[::2]),
        "hi": list(grid.bounds[1::2]),
        "points": _page.pack(t.points, "f4"),
        "tets": _page.pack(t.tets, "u4"),
        "mat": _page.pack(t.region, "u2"),
        "faces": _page.pack(t.faces, "u4"),
        "owner": _page.pack(t.owner, "u2"),
        "other": _page.pack(t.other, "u2"),
        "fractions": (np.bincount(t.region, volume, minlength=len(names) + 1)[1:] / volume.sum()).tolist(),
        "names": names,
        "colors": _page.colors(names, tuple(neutral)),
    }
    return _page.render(["common", "mesh"], data, height)


def magnetization_view(
    grid: pv.UnstructuredGrid,
    m: np.ndarray,
    *,
    labels: Sequence[str] | None = None,
    axis: Sequence[float] = (0, 0, 1),
    axis_label: str = "m<sub>z</sub>",
    regions: Sequence[int] | None = None,
    samples_per_axis: int = 6,
    neutral: Sequence[str] = NEUTRAL,
    height: int = 520,
) -> HTML:
    """Show the magnetization of the regions of ``grid``, with a slider over the steps if there are several.

    Args:
        grid: Mesh with ``mat_id`` cell data and optionally ``mat_names`` field data and ``Ms`` cell data.
        m: Point magnetization, shape ``(points, 3)`` for one state or ``(steps, points, 3)``.
        labels: Label of each step shown next to the slider; ``step <i>`` by default.
        axis: Direction whose magnetization component colours the local arrows.
        axis_label: Name of that component in the colour bar; may contain HTML.
        regions: ``mat_id`` of the regions to show; by default those with a nonzero ``Ms``.
        samples_per_axis: Number of sample points for local arrows along each axis of the mesh.
        neutral: Names of the regions drawn in grey rather than in a colour.
        height: Height of the output in pixels.

    Returns:
        An IPython ``HTML`` object holding the viewer in an ``<iframe>``.
    """
    m = np.asarray(m).reshape(-1, grid.n_points, 3)
    data = _magnet_data(grid, m, regions, samples_per_axis, neutral)
    data |= {
        "labels": list(labels) if labels is not None else [f"step {i}" for i in range(len(m))],
        "axis": np.asarray(axis, dtype=float).tolist(),
        "axis_label": axis_label,
    }
    return _page.render(["common", "magnet", "magnetization"], data, height)


def hysteresis_view(
    grid: pv.UnstructuredGrid,
    m: np.ndarray,
    B: np.ndarray,
    J: np.ndarray,
    h_direction: Sequence[float],
    *,
    regions: Sequence[int] | None = None,
    samples_per_axis: int = 6,
    neutral: Sequence[str] = NEUTRAL,
    height: int = 600,
) -> HTML:
    """Show the magnetization of each field step next to the hysteresis curve, selected with a slider.

    Args:
        grid: Mesh with ``mat_id`` cell data and optionally ``mat_names`` field data and ``Ms`` cell data.
        m: Point magnetization for each step, shape ``(steps, points, 3)``.
        B: Applied field for each step in tesla, shape ``(steps,)``.
        J: Magnetic polarization along the field for each step in tesla, shape ``(steps,)``.
        h_direction: Direction of the applied field.
        regions: ``mat_id`` of the regions to show; by default those with a nonzero ``Ms``.
        samples_per_axis: Number of sample points for local arrows along each axis of the mesh.
        neutral: Names of the regions drawn in grey rather than in a colour.
        height: Height of the output in pixels.

    Returns:
        An IPython ``HTML`` object holding the viewer in an ``<iframe>``.

    Raises:
        ValueError: If ``m``, ``B`` and ``J`` have different numbers of steps.
    """
    if not len(m) == len(B) == len(J):
        raise ValueError(f"Got {len(m)} magnetization steps, {len(B)} fields and {len(J)} polarizations.")
    data = _magnet_data(grid, np.asarray(m), regions, samples_per_axis, neutral)
    data |= {
        "B": np.round(np.asarray(B, dtype=float), 6).tolist(),
        "J": np.round(np.asarray(J, dtype=float), 6).tolist(),
        "axis": np.asarray(h_direction, dtype=float).tolist(),
        "axis_label": "m along field",
    }
    return _page.render(["common", "magnet", "hysteresis"], data, height)


def _magnet_data(
    grid: pv.UnstructuredGrid, m: np.ndarray, regions: Sequence[int] | None, samples_per_axis: int, neutral
) -> dict:
    """Return the data shared by the magnetization and hysteresis viewers."""
    ids = list(regions) if regions is not None else _data.magnetic_regions(grid)
    magnet = _data.magnet(grid, m, ids, samples_per_axis)
    all_names = _data.region_names(grid)
    names = [all_names[i - 1] for i in ids]
    return {
        "names": names,
        "colors": _page.colors(names, tuple(neutral)),
        "points": _page.pack(magnet.surface_points, "f4"),
        "faces": _page.pack(magnet.faces, "u4"),
        "face_region": _page.pack(magnet.face_region, "u2"),
        "centers": magnet.centers.tolist(),
        "means": _page.pack(magnet.means, "f4"),
        "samples": _page.pack(magnet.samples, "f4"),
        "sample_region": _page.pack(magnet.sample_region, "u2"),
        "m_samples": _page.pack(np.round(np.clip(magnet.m_samples, -1, 1) * 127), "i1"),
    }
