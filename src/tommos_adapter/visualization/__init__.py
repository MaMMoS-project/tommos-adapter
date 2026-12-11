"""Browser-side three.js viewers for meshes, magnetization and hysteresis simulations.

Each viewer ships all of its data to the browser once, inside a self-contained ``<iframe>``. Rotating, zooming and
dragging the sliders therefore need no running kernel: they work the same in JupyterLab, on Binder and in static
HTML. The browser loads three.js from cdn.jsdelivr.net.

:mod:`tommos_adapter.visualization.views` holds the viewers behind these functions, with more options.
"""

import micromagneticdata as mdata
import numpy as np
import pyvista as pv
from IPython.display import HTML

from . import _data, _page, views

__all__ = ["hysteresis", "magnetization", "mesh"]


def mesh(grid: pv.UnstructuredGrid) -> HTML:
    """Show the regions of a mesh, cut by an axis-aligned plane that a slider moves.

    Regions can be hidden from the table, and a wireframe shows the mesh elements.

    Args:
        grid: Mesh with ``mat_id`` cell data and ``mat_names`` field data, such as ``system.m`` or ``drive[i]``.

    Returns:
        An IPython ``HTML`` object holding the viewer.
    """
    with _page.Progress("Preparing mesh view") as progress:
        progress.update(0.5)
        return views.mesh_view(grid)


def magnetization(source: pv.UnstructuredGrid | mdata.Drive, samples_per_axis: int = 6) -> HTML:
    """Show the magnetization of a state, or of every step of a drive, as arrows in the magnetic regions.

    Mean-magnetization arrows per region and local arrows can be switched, regions can be hidden, and the region
    surfaces can be turned off. For a drive, a slider selects the step.

    Args:
        source: A magnetization grid with point data ``m``, such as ``system.m`` or ``drive[i]``, or a tommos
            hysteresis drive.
        samples_per_axis: Density of the local arrows: the number of arrows along each axis of the mesh, on a
            regular grid; only grid points inside a magnetic region get an arrow.

    Returns:
        An IPython ``HTML`` object holding the viewer.
    """
    with _page.Progress("Reading magnetization") as progress:
        if isinstance(source, pv.UnstructuredGrid):
            return views.magnetization_view(source, source.point_data["m"], samples_per_axis=samples_per_axis)
        grid, m = _data.drive_magnetization(source, lambda done, detail: progress.update(0.9 * done, detail))
        progress.update(0.95, "preparing view")
        B = source.table.data["B_hysteresis"].to_numpy()
        return views.magnetization_view(
            grid,
            m,
            labels=[f"B = {b:+.3f} T" for b in B],
            axis=source.info["h_direction"],
            axis_label="m along field",
            samples_per_axis=samples_per_axis,
        )


def hysteresis(drive: mdata.Drive, samples_per_axis: int = 6) -> HTML:
    """Show the magnetization of each field step of a hysteresis drive next to its hysteresis curve.

    A slider, a play button or a click on the curve selects the step. Mean-magnetization arrows per region and local
    arrows can be switched, regions can be hidden, and the region surfaces can be turned off.

    Args:
        drive: A tommos hysteresis drive, such as ``micromagneticdata.Data("name")[-1]``.
        samples_per_axis: Density of the local arrows: the number of arrows along each axis of the mesh, on a
            regular grid; only grid points inside a magnetic region get an arrow.

    Returns:
        An IPython ``HTML`` object holding the viewer.
    """
    with _page.Progress("Reading hysteresis") as progress:
        grid, m = _data.drive_magnetization(drive, lambda done, detail: progress.update(0.9 * done, detail))
        progress.update(0.95, "preparing view")
        table = drive.table.data
        return views.hysteresis_view(
            grid,
            m,
            np.asarray(table["B_hysteresis"]),
            np.asarray(table["J_par"]),
            drive.info["h_direction"],
            samples_per_axis=samples_per_axis,
        )
