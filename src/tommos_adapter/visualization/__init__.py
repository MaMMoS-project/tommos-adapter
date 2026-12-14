"""Browser-side three.js viewers for meshes, magnetization and hysteresis simulations.

Each viewer ships all of its data to the browser once, inside a self-contained ``<iframe>``. Rotating, zooming and
dragging the sliders therefore need no running kernel. three.js comes bundled with each viewer.

:mod:`tommos_adapter.visualization.views` holds the viewers behind these functions, with more options.
"""

import micromagneticdata as mdata
import numpy as np
import pyvista as pv
from IPython.display import HTML

from . import _data, _page, views

__all__ = ["hysteresis", "magnetization", "mesh"]


def mesh(grid: pv.UnstructuredGrid, **options) -> HTML:
    """Show the regions of a mesh, cut by an axis-aligned plane that a slider moves.

    Regions can be hidden from the table, and a wireframe shows the mesh elements.

    Args:
        grid: Tetrahedral mesh with ``mat_id`` cell data and ``mat_ids`` and ``mat_names`` field data, such as
            ``system.m`` or ``drive[i]``.
        **options: Passed on to :func:`views.mesh_view`, such as ``height``.

    Returns:
        An IPython ``HTML`` object holding the viewer.
    """
    with _page.Progress("Preparing mesh view"):
        return views.mesh_view(grid, **options)


def magnetization(source: pv.UnstructuredGrid | mdata.Drive, samples_per_axis: int = 6, **options) -> HTML:
    """Show the magnetization of a state, or of every step of a drive, as arrows in the magnetic regions.

    One arrow per region or arrows on a grid can be shown, colored by region or by a magnetization component;
    regions and their surfaces can be hidden. For a drive, a slider selects the step.

    Args:
        source: A magnetization grid with point data ``m``, such as ``system.m`` or ``drive[i]``, or a tommos
            drive; for a hysteresis drive, the arrows can also be colored by the component along the field.
        samples_per_axis: Density of the grid of arrows: the number of arrows along each axis of the mesh; only
            grid points inside a magnetic region get an arrow.
        **options: Passed on to :func:`views.magnetization_view`, such as ``height`` or ``regions``; they take
            precedence over the choices made here for a drive.

    Returns:
        An IPython ``HTML`` object holding the viewer.

    Raises:
        TypeError: If ``source`` is neither a grid nor a drive.
    """
    with _page.Progress("Reading magnetization") as progress:
        if isinstance(source, pv.UnstructuredGrid):
            m = source.point_data["m"]
            return views.magnetization_view(source, m, samples_per_axis=samples_per_axis, **options)
        if isinstance(source, mdata.Drive):
            grid, steps, B, _ = _drive(source, progress)
            labels = [f"B = {'+' if b >= 0 else '−'}{abs(b):.3f} {B.unit}" for b in np.atleast_1d(B.value)]
            axis = source.info.get("h_direction")
            defaults = {"labels": labels, "axis": axis, "samples_per_axis": samples_per_axis}
            return views.magnetization_view(grid, steps, **(defaults | options))
        raise TypeError(f"Expected a pyvista.UnstructuredGrid or a micromagneticdata.Drive; got {type(source)}.")


def hysteresis(drive: mdata.Drive, samples_per_axis: int = 6, **options) -> HTML:
    """Show the magnetization of each field step of a hysteresis drive next to its hysteresis curve.

    A slider, a play button or a click on the curve selects the step. One arrow per region or arrows on a grid can
    be shown, colored by region or by a magnetization component; regions and their surfaces can be hidden.

    Args:
        drive: A tommos hysteresis drive, such as ``micromagneticdata.Data("name")[-1]``.
        samples_per_axis: Density of the grid of arrows: the number of arrows along each axis of the mesh; only
            grid points inside a magnetic region get an arrow.
        **options: Passed on to :func:`views.hysteresis_view`, such as ``height`` or ``regions``.

    Returns:
        An IPython ``HTML`` object holding the viewer.

    Raises:
        ValueError: If ``drive`` is not a hysteresis drive, or for the reasons given for
            :func:`views.hysteresis_view`.
    """
    if "h_direction" not in drive.info:
        raise ValueError(f"`hysteresis` needs a hysteresis drive; got one of a {drive.info.get('driver')}.")
    with _page.Progress("Reading hysteresis") as progress:
        grid, steps, B, J = _drive(drive, progress)
        return views.hysteresis_view(
            grid, steps, B, J, drive.info["h_direction"], **({"samples_per_axis": samples_per_axis} | options)
        )


def _drive(drive: mdata.Drive, progress: _page.Progress) -> tuple:
    """Return the initial mesh of ``drive``, its steps, and the applied field and polarization as entities.

    The mesh is read only once while the drive's files stay the same; the views do the same for the steps.
    """
    grid = _data.cached(("m0", _data.drive_key(drive)), lambda: drive.m0)
    table = drive.table.to_entity_collection()
    return grid, _data.DriveSteps(drive, grid, progress.update), table.B_hysteresis, table.J_par
