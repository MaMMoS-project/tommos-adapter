"""Turn meshes and drives into the arrays that the viewers ship to the browser."""

import re
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import micromagneticdata as mdata
import numpy as np
import pyvista as pv

from tommos_adapter._mesh import _reference_point_map

# Vertices of the four faces of a tetrahedron.
_FACES = [[1, 2, 3], [0, 2, 3], [0, 1, 3], [0, 1, 2]]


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
        other: ``mat_id`` on the other side of the face, 0 outside the mesh.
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
    """Split the cells of ``grid`` into tetrahedra and find the faces between different regions.

    Args:
        grid: Mesh with ``mat_id`` cell data.

    Returns:
        The tetrahedra; their points are the points of ``grid``.

    Raises:
        ValueError: If ``grid`` has no ``mat_id`` cell data.
    """
    if "mat_id" not in grid.cell_data:
        raise ValueError("The mesh needs `mat_id` cell data that assigns each cell to a region.")
    tri = grid.triangulate()
    is_tet = tri.celltypes == pv.CellType.TETRA
    tets = tri.cells_dict[pv.CellType.TETRA]
    region = np.asarray(tri.cell_data["mat_id"])[is_tet]

    faces = np.sort(tets[:, _FACES].reshape(-1, 3), axis=1)
    owner = np.repeat(region, 4)
    # One integer per face makes matching the two sides a 1D sort.
    n = np.uint64(tri.n_points)
    key = (faces[:, 0].astype(np.uint64) * n + faces[:, 1]) * n + faces[:, 2]
    order = np.argsort(key)
    key, faces, owner = key[order], faces[order], owner[order]
    twin = np.flatnonzero(key[1:] == key[:-1])
    other = np.zeros_like(owner)
    other[twin], other[twin + 1] = owner[twin + 1], owner[twin]
    exposed = owner != other
    return Tetrahedra(np.asarray(tri.points), tets, region, faces[exposed], owner[exposed], other[exposed])


def region_names(grid: pv.UnstructuredGrid) -> list[str]:
    """Return the name of each region; ``mat_id`` ``i`` is region ``i - 1``.

    The names come from the ``mat_names`` field data, or are ``region_<i>`` when it is missing.
    """
    if "mat_names" in grid.field_data:
        return [str(name) for name in grid.field_data["mat_names"]]
    return [f"region_{i}" for i in range(1, int(np.max(grid.cell_data["mat_id"])) + 1)]


def magnetic_regions(grid: pv.UnstructuredGrid) -> list[int]:
    """Return the ``mat_id`` of every region with a nonzero ``Ms``, or of every region if ``Ms`` is unknown."""
    ids = np.asarray(grid.cell_data["mat_id"])
    if "Ms" in grid.cell_data:
        ids = ids[np.asarray(grid.cell_data["Ms"]) > 0]
    return np.unique(ids).tolist()


@dataclass(frozen=True)
class Magnet:
    """Geometry and magnetization of the regions shown in a magnetization view.

    Attributes:
        ids: ``mat_id`` of each region shown.
        surface_points: Points of the region surfaces, shape ``(points, 3)``.
        faces: Triangles of the region surfaces, simplified for display; indices into ``surface_points``,
            shape ``(faces, 3)``.
        face_region: Index into ``ids`` of each triangle.
        centers: Volume-weighted centre of each region, shape ``(regions, 3)``.
        means: Volume-weighted mean magnetization of each region for each step, shape ``(steps, regions, 3)``.
        samples: Points at which the local magnetization is shown, shape ``(samples, 3)``.
        sample_region: Index into ``ids`` of the region of each sample point.
        m_samples: Magnetization at ``samples`` for each step, shape ``(steps, samples, 3)``.
    """

    ids: list[int]
    surface_points: np.ndarray
    faces: np.ndarray
    face_region: np.ndarray
    centers: np.ndarray
    means: np.ndarray
    samples: np.ndarray
    sample_region: np.ndarray
    m_samples: np.ndarray


def magnet(grid: pv.UnstructuredGrid, m: np.ndarray, ids: list[int], samples_per_axis: int) -> Magnet:
    """Compute what a magnetization view shows of the regions ``ids``.

    Args:
        grid: Mesh with ``mat_id`` cell data.
        m: Point magnetization for each step, shape ``(steps, points, 3)``.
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
    row, node = pair // len(t.points), pair % len(t.points)
    means = np.stack(
        [np.stack([np.bincount(row, weight * step[node, k], n_regions) for k in range(3)], 1) for step in m]
    )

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

    return Magnet(
        ids=list(ids),
        surface_points=np.concatenate([s.points for s in surfaces]),
        faces=np.concatenate([s.regular_faces + o for s, o in zip(surfaces, offsets[:-1], strict=True)]),
        face_region=np.repeat(np.arange(n_regions), [s.n_cells for s in surfaces]),
        centers=centers,
        means=means,
        samples=t.points[nodes],
        sample_region=index[t.region[cell[first]]],
        m_samples=np.asarray(m)[:, nodes],
    )


def _surface(points: np.ndarray, faces: np.ndarray) -> pv.PolyData:
    """Return the triangles ``faces`` as a surface simplified for display.

    Region interfaces are nearly flat but finely triangulated; most triangles can go without changing their shape.
    """
    used, local = np.unique(faces, return_inverse=True)
    surface = pv.PolyData.from_regular_faces(points[used], local.reshape(-1, 3))
    # The faces come with arbitrary winding; flipped neighbours would look like creases to the decimation and to
    # the edge lines in the browser.
    surface = surface.compute_normals(consistent_normals=True, auto_orient_normals=True, split_vertices=False)
    return surface.decimate_pro(0.85, preserve_topology=True)


def drive_magnetization(
    drive: mdata.Drive, progress: Callable[[float, str], None]
) -> tuple[pv.UnstructuredGrid, np.ndarray]:
    """Read the initial mesh and the point magnetization of every step of a tommos drive.

    Args:
        drive: A tommos hysteresis drive.
        progress: Called with the fraction of steps read and a short description after each step.

    Returns:
        The initial magnetization grid and the magnetization for each step, shape ``(steps, points, 3)``.
    """
    reference = drive.m0
    files = drive._step_files
    m = np.empty((len(files), reference.n_points, 3), np.float32)
    point_map = None
    for i, filename in enumerate(files):
        output = _ascii_point_array(Path(filename), "m")
        if output is None or point_map is None:
            grid = pv.read(filename)
            output = np.asarray(grid.point_data["m"])
            # The output mesh includes the airbox but is the same for every step, so it is matched only once.
            point_map = _reference_point_map(np.asarray(reference.points), np.asarray(grid.points))
        m[i] = output[point_map]
        progress((i + 1) / len(files), f"step {i + 1} of {len(files)}")
    return reference, m


def _ascii_point_array(path: Path, name: str) -> np.ndarray | None:
    """Return the array ``name`` from a VTU file written in ASCII, or ``None`` if it is not stored as ASCII.

    Parsing only this array is about ten times faster than reading the whole file with VTK.
    """
    text = path.read_bytes()
    match = re.search(rb'<DataArray[^>]*Name="' + name.encode() + rb'"[^>]*>', text)
    if match is None or b'format="ascii"' not in match.group(0):
        return None
    components = int(re.search(rb'NumberOfComponents="(\d+)"', match.group(0)).group(1))
    end = text.index(b"</DataArray>", match.end())
    # VTK may put metadata elements, which contain numbers too, before the values.
    values = re.sub(rb"<InformationKey.*?</InformationKey>", b"", text[match.end() : end], flags=re.DOTALL)
    return np.array(values.split(), dtype=np.float32).reshape(-1, components)
