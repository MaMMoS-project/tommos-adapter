"""Lower-level viewers behind :mod:`tommos_adapter.visualization`, with more options.

The public functions ``mesh``, ``magnetization`` and ``hysteresis`` choose these options from a mesh or drive. Call
the functions here directly to show other regions, other magnetization arrays, or control other options.
"""

import numbers
from collections.abc import Iterable, Iterator, Sequence
from typing import Any

import numpy as np
import pyvista as pv
from IPython.display import HTML

from . import _data, _page

NEUTRAL = ("grain_boundary",)
"""Names of the regions drawn in gray by default."""


def mesh_view(grid: pv.UnstructuredGrid, *, neutral: str | Sequence[str] = NEUTRAL, height: int = 650) -> HTML:
    """Show the regions of ``grid`` cut by an axis-aligned plane that a slider moves.

    Args:
        grid: Tetrahedral mesh with ``mat_id`` cell data and ``mat_ids`` and ``mat_names`` field data. Coordinates
            are shown in the unit given by ``mesh_unit_length``.
        neutral: Name or names of the regions drawn in gray rather than in a color.
        height: Height of the output in pixels.

    Returns:
        An IPython ``HTML`` object holding the viewer in an ``<iframe>``.
    """
    by_id = _data.region_names(grid)
    names = list(by_id.values())
    unit, scale = _data.length_unit(grid)
    t = _data.tetrahedra(grid)
    # ``number[mat_id]`` is the region's number in the browser: 1, 2, ... in the order of ``names``. Outside the
    # mesh, ``t.other`` is -1, which picks the last entry of ``number``, a 0.
    number = np.zeros(max(by_id) + 2, np.int64)
    number[list(by_id)] = np.arange(1, len(names) + 1)
    region = number[t.region]
    volume = t.volumes
    data = {
        "lo": list(grid.bounds[::2]),
        "hi": list(grid.bounds[1::2]),
        "points": _page.pack(t.points, "f4"),
        "tets": _page.pack(t.tets, "u4"),
        "mat": _page.pack(region, "u2"),
        "faces": _page.pack(t.faces, "u4"),
        "owner": _page.pack(number[t.owner], "u2"),
        "other": _page.pack(number[t.other], "u2"),
        "fractions": (np.bincount(region, volume, minlength=len(names) + 1)[1:] / volume.sum()).tolist(),
        "unit": unit,
        "scale": scale,
        "names": names,
        "colors": _page.colors(names, neutral),
    }
    return _page.render(["common", "mesh"], data, height)


def magnetization_view(
    grid: pv.UnstructuredGrid,
    m: np.ndarray | Iterable[np.ndarray],
    *,
    labels: Sequence[str] | None = None,
    axis: Sequence[float] | None = None,
    regions: Sequence[int] | None = None,
    samples_per_axis: int = 6,
    neutral: str | Sequence[str] = NEUTRAL,
    height: int = 650,
) -> HTML:
    """Show the magnetization of the regions of ``grid``, with a slider over the steps if there are several.

    Args:
        grid: Tetrahedral mesh with ``mat_id`` cell data, ``mat_ids`` and ``mat_names`` field data, and optionally
            ``Ms`` cell data.
        m: Point magnetization: one state of shape ``(points, 3)``, or steps as an array of shape
            ``(steps, points, 3)`` or as an iterable of ``(points, 3)`` arrays, which is read one step at a time.
        labels: Label of each step, shown after the step number below the view.
        axis: A direction, such as that of the applied field, by whose magnetization component m∥ the arrows can
            be colored; without it, they can be colored by region, mx, my or mz.
        regions: ``mat_id`` of the regions to show; by default those with a positive ``Ms``, or all without ``Ms``.
        samples_per_axis: Number of sample points for local arrows along each axis of the mesh.
        neutral: Name or names of the regions drawn in gray rather than in a color.
        height: Height of the output in pixels.

    Returns:
        An IPython ``HTML`` object holding the viewer in an ``<iframe>``.

    Raises:
        ValueError: If ``labels`` does not match the number of steps; if there are no magnetization steps, or one
            does not have shape ``(points, 3)`` or is not finite; if ``axis`` is not a nonzero 3D vector; if a
            region is not in the mesh, has no cells or is given twice, or none is magnetic; or if
            ``samples_per_axis`` is not an integer of at least 1.
    """
    direction = None if axis is None else _direction(axis, "axis")
    data, steps = _magnetization_data(grid, m, regions, samples_per_axis, neutral)
    labels = None if labels is None else list(labels)
    if labels is not None and len(labels) != steps:
        raise ValueError(f"Got {len(labels)} labels for {steps} magnetization steps.")
    data |= {"labels": labels, "axis": direction}
    return _page.render(["common", "magnet", "magnetization"], data, height)


def hysteresis_view(
    grid: pv.UnstructuredGrid,
    m: np.ndarray | Iterable[np.ndarray],
    B: Any,
    J: Any,
    h_direction: Sequence[float],
    *,
    regions: Sequence[int] | None = None,
    samples_per_axis: int = 6,
    neutral: str | Sequence[str] = NEUTRAL,
    height: int = 650,
) -> HTML:
    """Show the magnetization of each field step next to the hysteresis curve, selected with a slider.

    Args:
        grid: Tetrahedral mesh with ``mat_id`` cell data, ``mat_ids`` and ``mat_names`` field data, and optionally
            ``Ms`` cell data.
        m: Point magnetization for each step, as an array of shape ``(steps, points, 3)`` or as an iterable of
            ``(points, 3)`` arrays, which is read one step at a time.
        B: Applied field for each step, shape ``(steps,)``: a mammos entity or astropy quantity, shown in its unit,
            or an array in tesla.
        J: Magnetic polarization along the field for each step, like ``B``.
        h_direction: Direction of the applied field.
        regions: ``mat_id`` of the regions to show; by default those with a positive ``Ms``, or all without ``Ms``.
        samples_per_axis: Number of sample points for local arrows along each axis of the mesh.
        neutral: Name or names of the regions drawn in gray rather than in a color.
        height: Height of the output in pixels.

    Returns:
        An IPython ``HTML`` object holding the viewer in an ``<iframe>``.

    Raises:
        ValueError: If ``m``, ``B`` and ``J`` have different numbers of steps; if there are no magnetization
            steps, or one does not have shape ``(points, 3)``; if ``m``, ``B`` or ``J`` is not finite; if
            ``h_direction`` is not a nonzero 3D vector; if a region is not in the mesh, has no cells or is given
            twice, or none is magnetic; or if ``samples_per_axis`` is not an integer of at least 1.
    """
    direction = _direction(h_direction, "h_direction")
    (B, B_unit), (J, J_unit) = _values(B), _values(J)
    if B.ndim != 1 or B.shape != J.shape or not np.all(np.isfinite(B)) or not np.all(np.isfinite(J)):
        raise ValueError(f"B and J must be finite and of the same length; got shapes {B.shape} and {J.shape}.")
    data, steps = _magnetization_data(grid, m, regions, samples_per_axis, neutral)
    if steps != len(B):
        raise ValueError(f"Got {steps} magnetization steps, but {len(B)} fields and polarizations.")
    data |= {
        "B": B.tolist(),
        "B_unit": B_unit,
        "J": J.tolist(),
        "J_unit": J_unit,
        "axis": direction,
    }
    return _page.render(["common", "magnet", "hysteresis"], data, height)


def _magnetization_data(
    grid: pv.UnstructuredGrid,
    m: np.ndarray | Iterable[np.ndarray],
    regions: Sequence[int] | None,
    samples_per_axis: int,
    neutral: str | Sequence[str],
) -> tuple[dict, int]:
    """Return the data shared by the magnetization and hysteresis viewers, and the number of steps.

    The data computed from the steps of a ``_data.DriveSteps`` is reused while its files stay the same.
    """
    by_id = _data.region_names(grid)
    if regions is None:
        ids = _data.magnetic_regions(grid)
        if not ids:
            raise ValueError("No region of the mesh has a positive `Ms`; choose the regions to show with `regions`.")
    else:
        ids = [int(i) for i in regions]
        present = set(np.unique(grid.cell_data["mat_id"]).tolist())
        if not ids or len(set(ids)) != len(ids) or not set(ids) <= present:
            raise ValueError(
                f"`regions` must name each of some `mat_ids` with cells, {sorted(present)}, once; got {regions}."
            )
    if isinstance(samples_per_axis, bool) or not isinstance(samples_per_axis, numbers.Integral) or samples_per_axis < 1:
        raise ValueError(f"`samples_per_axis` must be an integer of at least 1; got {samples_per_axis!r}.")

    def compute() -> tuple[dict, int]:
        """Return the data computed from the mesh and the steps, and the number of steps."""
        scene = _data.magnetization_scene(grid, ids, samples_per_axis)
        means, local = [], []
        for step in _steps(m, grid.n_points):
            mean, sampled = scene.reduce(step)
            means.append(mean)
            local.append(np.round(np.clip(sampled, -1, 1) * 127))
        if not means:
            raise ValueError("Got no magnetization steps.")
        data = {
            "points": _page.pack(scene.surface_points, "f4"),
            "faces": _page.pack(scene.faces, "u4"),
            "face_region": _page.pack(scene.face_region, "u2"),
            "centers": scene.centers.tolist(),
            "means": _page.pack(np.stack(means), "f4"),
            "samples": _page.pack(scene.samples, "f4"),
            "sample_region": _page.pack(scene.sample_region, "u2"),
            "m_samples": _page.pack(np.stack(local), "i1"),
            "spacing": scene.spacing,
        }
        return data, len(means)

    key = getattr(m, "key", None)
    data, steps = compute() if key is None else _data.cached((key, tuple(ids), samples_per_axis), compute)
    # Colors are assigned over all regions, so that each region keeps its color in every view.
    colors = dict(zip(by_id, _page.colors(list(by_id.values()), neutral), strict=True))
    return data | {"names": [by_id[i] for i in ids], "colors": [colors[i] for i in ids]}, steps


def _steps(m: np.ndarray | Iterable[np.ndarray], n_points: int) -> Iterator[np.ndarray]:
    """Yield the steps of ``m`` one at a time, checking that each has shape ``(n_points, 3)`` and is finite."""
    if isinstance(m, np.ndarray) and m.ndim == 2:
        m = [m]
    for step in m:
        step = np.asarray(step)
        if step.shape != (n_points, 3):
            raise ValueError(f"Each magnetization step must have shape ({n_points}, 3); got {step.shape}.")
        if not np.all(np.isfinite(step)):
            raise ValueError("The magnetization has non-finite values.")
        yield step


def _direction(vector: Sequence[float], name: str) -> list[float]:
    """Return ``vector`` normalized, after checking that it is a finite, nonzero 3D vector."""
    v = np.asarray(vector, dtype=float)
    if v.shape != (3,) or not np.all(np.isfinite(v)) or not np.any(v):
        raise ValueError(f"`{name}` must be a finite, nonzero 3D vector; got {vector}.")
    return (v / np.linalg.norm(v)).tolist()


def _values(x: Any) -> tuple[np.ndarray, str]:
    """Return the values of a mammos entity, astropy quantity or array, and their unit; an array is in tesla."""
    unit = getattr(x, "unit", None)
    return np.atleast_1d(np.asarray(getattr(x, "value", x), dtype=float)), "T" if unit is None else unit.to_string()
