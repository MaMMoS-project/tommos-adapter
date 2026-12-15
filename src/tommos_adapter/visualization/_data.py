"""Turn meshes and drives into the arrays that the viewers ship to the browser."""

import math
import re
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import TypeVar

import micromagneticdata as mdata
import numpy as np
import pyvista as pv

from tommos_adapter._mesh import _read_magnetization_grid, _reference_point_map

# Vertices of the four faces of a tetrahedron.
_FACES = [[1, 2, 3], [0, 2, 3], [0, 1, 3], [0, 1, 2]]

T = TypeVar("T")

_PREFIXES = {0: "m", -3: "mm", -6: "μm", -9: "nm", -12: "pm"}


@dataclass(frozen=True)
class Tetrahedra:
    """Tetrahedral cells of a mesh, their regions, and the faces that separate different regions.

    Attributes:
        points: Point coordinates, shape ``(points, 3)``; the points of the mesh, in the same order.
        tets: Point indices of each tetrahedron, shape ``(tets, 4)``.
        region: ``mat_id`` of each tetrahedron.
        faces: Point indices of each face between different regions or on the outside, shape ``(faces, 3)``.
            A face between two regions appears twice, once for each side.
        owner: ``mat_id`` on the side of the face that the row belongs to.
        other: ``mat_id`` on the other side of the face, -1 outside the mesh.
    """

    points: np.ndarray
    tets: np.ndarray
    region: np.ndarray
    faces: np.ndarray
    owner: np.ndarray
    other: np.ndarray

    @property
    def volumes(self) -> np.ndarray:
        """Volume of each tetrahedron."""
        a, b, c, d = (self.points[self.tets[:, k]] for k in range(4))
        return np.abs(np.einsum("ij,ij->i", b - a, np.cross(c - a, d - a))) / 6


def tetrahedra(grid: pv.UnstructuredGrid) -> Tetrahedra:
    """Find the faces of the tetrahedral mesh ``grid`` that lie between different regions or on its outside.

    Args:
        grid: Mesh of tetrahedra with ``mat_id`` cell data.

    Returns:
        The tetrahedra; their points are the points of ``grid``.

    Raises:
        ValueError: If ``grid`` has cells other than tetrahedra.
    """
    if np.any(grid.celltypes != pv.CellType.TETRA):
        raise ValueError("The mesh must consist of tetrahedra only.")
    tets = grid.cell_connectivity.reshape(-1, 4)
    region = np.asarray(grid.cell_data["mat_id"], dtype=np.int64)

    faces = np.sort(tets[:, _FACES].reshape(-1, 3), axis=1)
    owner = np.repeat(region, 4)
    # Sorting the faces brings the two sides of each inner face next to each other.
    order = np.lexsort(faces.T[::-1])
    faces, owner = faces[order], owner[order]
    twin = np.flatnonzero(np.all(faces[1:] == faces[:-1], axis=1))
    other = np.full_like(owner, -1)
    other[twin], other[twin + 1] = owner[twin + 1], owner[twin]
    exposed = owner != other
    return Tetrahedra(np.asarray(grid.points), tets, region, faces[exposed], owner[exposed], other[exposed])


def region_names(grid: pv.UnstructuredGrid) -> dict[int, str]:
    """Return the name of each region by ``mat_id``, from the ``mat_ids`` and ``mat_names`` field data.

    Raises:
        ValueError: If ``grid`` has no ``mat_id`` cell data or no ``mat_ids`` and ``mat_names`` field data of the
            same length, or if a cell has a ``mat_id`` that is not in ``mat_ids``.
    """
    if "mat_id" not in grid.cell_data:
        raise ValueError("The mesh needs `mat_id` cell data that assigns each cell to a region.")
    if "mat_ids" not in grid.field_data or "mat_names" not in grid.field_data:
        raise ValueError(
            "The mesh needs `mat_ids` and `mat_names` field data that name its regions, as set by "
            "`tommos_adapter.read_mesh`."
        )
    ids = np.asarray(grid.field_data["mat_ids"]).astype(int).tolist()
    names = [str(name) for name in grid.field_data["mat_names"]]
    if len(ids) != len(names):
        raise ValueError(f"The mesh has {len(ids)} `mat_ids` but {len(names)} `mat_names`.")
    unknown = set(np.unique(grid.cell_data["mat_id"]).tolist()) - set(ids)
    if unknown:
        raise ValueError(f"Cells have `mat_id` {sorted(unknown)}, which are missing from the `mat_ids` field data.")
    return dict(zip(ids, names, strict=True))


def magnetic_regions(grid: pv.UnstructuredGrid) -> list[int]:
    """Return the ``mat_id`` of every region with a positive ``Ms``, or of every region if ``Ms`` is unknown."""
    ids = np.asarray(grid.cell_data["mat_id"])
    if "Ms" in grid.cell_data:
        ids = ids[np.asarray(grid.cell_data["Ms"]) > 0]
    return np.unique(ids).tolist()


def length_unit(grid: pv.UnstructuredGrid) -> tuple[str, float]:
    """Return the unit in which to show coordinates of ``grid``, and the factor that converts them to it.

    The unit is the largest SI length unit with a prefix that is at most ``mesh_unit_length``: 1e-9 gives
    ``("nm", 1)``, 1e-8 ``("nm", 10)`` and 1e-6 ``("μm", 1)``. Without ``mesh_unit_length`` field data the
    coordinates are shown unconverted, in ``"mesh units"``.

    Raises:
        ValueError: If ``mesh_unit_length`` is not positive.
    """
    if "mesh_unit_length" not in grid.field_data:
        return "mesh units", 1.0
    length = float(np.ravel(grid.field_data["mesh_unit_length"])[0])
    if not length > 0:
        raise ValueError(f"`mesh_unit_length` must be positive; got {length}.")
    # The small offset keeps exact powers of ten such as 1e-6 from rounding down to the next prefix.
    exponent = min(max(3 * math.floor(math.log10(length) / 3 + 1e-9), min(_PREFIXES)), max(_PREFIXES))
    # Rounding removes float noise such as 1e-8 / 1e-9 = 10.000000000000002.
    return _PREFIXES[exponent], round(length / 10.0**exponent, 9)


@dataclass(frozen=True)
class MagnetizationScene:
    """Geometry of the regions shown in a magnetization view, and what to keep of each magnetization step.

    Attributes:
        ids: ``mat_id`` of each region shown.
        surface_points: Points of the region surfaces, shape ``(points, 3)``.
        faces: Triangles of the region surfaces, simplified for display; indices into ``surface_points``,
            shape ``(faces, 3)``.
        face_region: Index into ``ids`` of each triangle.
        centers: Volume-weighted center of each region, shape ``(regions, 3)``.
        samples: Points at which the local magnetization is shown, shape ``(samples, 3)``.
        sample_region: Index into ``ids`` of the region of each sample point.
        sample_nodes: Mesh node at each sample point.
        spacing: Smallest spacing of the regular grid from which the sample points are taken.
        weight_region: Region index of each nonzero weight of a mesh node in a region mean.
        weight_node: Mesh node of each such weight.
        weight: The weights, which sum to 1 over each region.
    """

    ids: list[int]
    surface_points: np.ndarray
    faces: np.ndarray
    face_region: np.ndarray
    centers: np.ndarray
    samples: np.ndarray
    sample_region: np.ndarray
    sample_nodes: np.ndarray
    spacing: float
    weight_region: np.ndarray
    weight_node: np.ndarray
    weight: np.ndarray

    def reduce(self, m: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Return the mean of the point magnetization ``m`` over each region and its values at the sample points.

        Args:
            m: Point magnetization of one step, shape ``(points, 3)``.

        Returns:
            The means, shape ``(regions, 3)``, and the sampled magnetization, shape ``(samples, 3)``.
        """
        values = self.weight[:, None] * m[self.weight_node]
        means = np.stack([np.bincount(self.weight_region, values[:, k], len(self.ids)) for k in range(3)], 1)
        return means, m[self.sample_nodes]


def magnetization_scene(grid: pv.UnstructuredGrid, ids: list[int], samples_per_axis: int) -> MagnetizationScene:
    """Compute the geometry that a magnetization view shows of the regions ``ids``.

    Args:
        grid: Mesh with ``mat_id`` cell data.
        ids: ``mat_id`` of the regions to show.
        samples_per_axis: Number of sample points along each axis of a regular grid over the mesh; each is moved to
            the nearest node of the cell containing it, and kept if that cell is in one of the regions.
    """
    t = tetrahedra(grid)
    index = np.full(max(int(t.region.max()), max(ids)) + 1, -1)
    index[ids] = np.arange(len(ids))
    n_regions = len(ids)

    surfaces = [_surface(t.points, t.faces[t.owner == i]) for i in ids]
    offsets = np.cumsum([0] + [s.n_points for s in surfaces])

    inside = index[t.region] >= 0
    tet_region = index[t.region[inside]]
    volume = t.volumes[inside]
    total = np.bincount(tet_region, volume, minlength=n_regions)
    centroid = t.points[t.tets[inside]].mean(axis=1)
    centers = np.stack([np.bincount(tet_region, volume * centroid[:, k], n_regions) for k in range(3)], 1)
    centers /= total[:, None]

    # A region's mean of the linearly interpolated magnetization weighs each node by a quarter of the volume of its
    # tetrahedra in that region; summing these weights once makes each step a cheap weighted sum over nodes.
    pair = np.repeat(tet_region.astype(np.int64), 4) * len(t.points) + t.tets[inside].ravel()
    pair, inverse = np.unique(pair, return_inverse=True)
    weight = np.bincount(inverse, np.repeat(volume / 4, 4)) / total[pair // len(t.points)]

    lo, hi = np.asarray(grid.bounds[::2]), np.asarray(grid.bounds[1::2])
    axis = (np.arange(samples_per_axis) + 0.5) / samples_per_axis
    lattice = lo + (hi - lo) * np.stack(np.meshgrid(axis, axis, axis, indexing="ij"), -1).reshape(-1, 3)
    tet_grid = pv.UnstructuredGrid({pv.CellType.TETRA: t.tets}, t.points)
    cell = tet_grid.find_containing_cell(lattice)
    keep = cell >= 0
    keep[keep] = index[t.region[cell[keep]]] >= 0
    lattice, cell = lattice[keep], cell[keep]
    vertices = t.tets[cell]
    nearest = np.argmin(np.linalg.norm(t.points[vertices] - lattice[:, None], axis=2), axis=1)
    nodes, first = np.unique(vertices[np.arange(len(cell)), nearest], return_index=True)

    return MagnetizationScene(
        ids=list(ids),
        surface_points=np.concatenate([s.points for s in surfaces]),
        faces=np.concatenate([s.regular_faces + o for s, o in zip(surfaces, offsets[:-1], strict=True)]),
        face_region=np.repeat(np.arange(n_regions), [s.n_cells for s in surfaces]),
        centers=centers,
        samples=t.points[nodes],
        sample_region=index[t.region[cell[first]]],
        sample_nodes=nodes,
        spacing=float(np.min(hi - lo)) / samples_per_axis,
        weight_region=pair // len(t.points),
        weight_node=pair % len(t.points),
        weight=weight,
    )


def _surface(points: np.ndarray, faces: np.ndarray) -> pv.PolyData:
    """Return the triangles ``faces`` as a surface simplified for display.

    Region interfaces are nearly flat but finely triangulated; most triangles can go without changing their shape.
    """
    used, local = np.unique(faces, return_inverse=True)
    surface = pv.PolyData.from_regular_faces(points[used], local.reshape(-1, 3))
    # The faces come with arbitrary winding; flipped neighbors would look like creases to the decimation and to
    # the edge lines in the browser.
    surface = surface.compute_normals(consistent_normals=True, auto_orient_normals=True, split_vertices=False)
    return surface.decimate_pro(0.85, preserve_topology=True)


class DriveSteps:
    """The point magnetization of each step of a tommos drive, read one step at a time when iterated.

    Attributes:
        key: Identifies the step files and their modification times, so that results computed from the steps can be
            reused while the files stay the same.
    """

    def __init__(self, drive: mdata.Drive, reference: pv.UnstructuredGrid, progress: Callable[[float, str], None]):
        """Prepare to read ``drive``.

        Args:
            drive: A tommos hysteresis drive.
            reference: The initial mesh of the drive, ``drive.m0``; the magnetization is returned at its points.
            progress: Called with the fraction of steps read and a short description after each step.
        """
        self._files = [Path(f) for f in drive._step_files]
        self._reference = reference
        self._progress = progress
        self.key = drive_key(drive)

    def __iter__(self) -> Iterator[np.ndarray]:
        """Yield the magnetization of each step, shape ``(points, 3)``.

        Raises:
            RuntimeError: If a step holds no valid magnetization, or its mesh lacks some point of the reference.
        """
        points = point_map = None
        n_output = 0
        for i, filename in enumerate(self._files):
            text = filename.read_bytes()
            output = _ascii_point_array(text, "m")
            block = _ascii_points(text)
            # Byte-identical point coordinates have the same order, so the match with the reference still holds.
            if output is None or block is None or block != points:
                grid = _read_magnetization_grid(filename)
                output = np.asarray(grid.point_data["m"])
                point_map = _reference_point_map(np.asarray(self._reference.points), np.asarray(grid.points))
                points, n_output = block, grid.n_points
            elif output.shape != (n_output, 3) or not np.all(np.isfinite(output)):
                raise RuntimeError(f"tommos magnetization grid '{filename}' has invalid magnetization.")
            self._progress((i + 1) / len(self._files), f"step {i + 1} of {len(self._files)}")
            yield output[point_map]


def drive_key(drive: mdata.Drive) -> tuple:
    """Return a key that identifies the files of ``drive`` and their modification times."""
    files = [Path(drive._m0_path), *map(Path, drive._step_files)]
    return tuple((str(f), f.stat().st_mtime_ns) for f in files)


_CACHE: dict = {}
_CACHE_SIZE = 8


def cached(key: tuple, compute: Callable[[], T]) -> T:
    """Return ``compute()``, reusing the result of an earlier call with the same ``key``; keeps the last eight."""
    if key not in _CACHE:
        if len(_CACHE) >= _CACHE_SIZE:
            del _CACHE[next(iter(_CACHE))]
        _CACHE[key] = compute()
    return _CACHE[key]


def _ascii_points(text: bytes) -> bytes | None:
    """Return the ``<Points>`` element of a VTU file, or ``None`` if its coordinates are not stored as ASCII."""
    start = text.find(b"<Points>")
    end = text.find(b"</Points>", start)
    if start < 0 or end < 0:
        return None
    block = text[start:end]
    header = block[: block.find(b">", block.find(b"<DataArray"))]
    return block if b'format="ascii"' in header else None


def _ascii_point_array(text: bytes, name: str) -> np.ndarray | None:
    """Return the array ``name`` from the text of a VTU file, or ``None`` if it is not stored as ASCII.

    Parsing only this array is about ten times faster than reading the whole file with VTK.
    """
    match = re.search(rb'<DataArray[^>]*Name="' + name.encode() + rb'"[^>]*>', text)
    if match is None or b'format="ascii"' not in match.group(0):
        return None
    components = int(re.search(rb'NumberOfComponents="(\d+)"', match.group(0)).group(1))
    end = text.index(b"</DataArray>", match.end())
    # VTK may put metadata elements, which contain numbers too, before the values.
    values = re.sub(rb"<InformationKey.*?</InformationKey>", b"", text[match.end() : end], flags=re.DOTALL)
    return np.array(values.split(), dtype=np.float32).reshape(-1, components)
