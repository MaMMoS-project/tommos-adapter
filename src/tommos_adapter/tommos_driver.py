"""Define drivers for tommos.

The only available driver is a `HysteresisDriver` as the only capability of `tommos` is to run hysteresis loops.
"""

from __future__ import annotations

import abc
import numbers
import re
from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any

import discretisedfield as df
import micromagneticmodel as mm
import numpy as np
import pyvista as pv

from tommos_adapter import scripts
from tommos_adapter._mesh import _magnetization_at_reference_points, _read_magnetization_grid
from tommos_adapter.plugins import table_from_file
from tommos_adapter.tommos_runner import TommosRunner

if TYPE_CHECKING:
    import micromagneticmodel
    import numpy.typing

    import tommos_adapter


class Driver(mm.adapter_base.ExternalDriver):
    """Driver base class.

    This class is not supposed to be instantiated directly.
    Please use ``MinDriver`` or ``HysteresisDriver`` instead.
    """

    _allowed_attributes = [
        "mstep",
        "method",
        "max_iter",
        "tol_fun",
        "eps_a",
        "num_devices",
        "cpu_spmv_backend",
        "no_cpp_mkl",
    ]

    def get_argstr(self, system: micromagneticmodel.System, **kwargs: Any) -> str:
        """Return string passed to the `tommos` call.

        The following arguments are recognized and added to the command execution:

        - ``num_devices``: specifies the number of accelerator devices to use (0 for all available devices).
        - ``cpu_spmv_backend``: defines backend for SpMV when running on CPU in assembled mode. Possible choices:
          ``persistent_mkl``, ``dot_product_mkl``, ``scipy``, ``jax_default``, ``custom_jax``.
        - ``no_cpp_mkl``: forces not using the pure C++ MKL minimizer backend.
        - ``full_loop``: runs full loop in one single tommos call.

        Args:
            system: Micromagnetic system.
            **kwargs: Optional keyword arguments passed to the runner call.

        Returns:
            Argument string passed to the `tommos loop` runner. It differs depending on the running platform.
        """
        argstr = f"{system.name} --add-shell"
        if nd := kwargs.get("num_devices"):
            if not isinstance(nd, int) or nd < 0:
                raise ValueError(f"Parameter `num_devices` should be a non-negative integer. Got: {nd}")
            argstr += f" --num-devices {nd}"
        if cpu_spmv_backend := kwargs.get("cpu_spmv_backend"):
            if cpu_spmv_backend not in ["persistent_mkl", "dot_product_mkl", "scipy", "jax_default", "custom_jax"]:
                raise ValueError(
                    "cpu_spmv_backend must be a string between 'persistent_mkl', 'dot_product_mkl', 'scipy', "
                    f"'jax_default', and 'custom_jax'. Got {cpu_spmv_backend!r}."
                )
            argstr += f" --cpu-spmv-backend {cpu_spmv_backend}"
        if no_cpp_mkl := kwargs.get("no_cpp_mkl"):
            if not isinstance(no_cpp_mkl, bool):
                raise ValueError(f"no_cpp_mkl must be a boolean, got {no_cpp_mkl!r}.")
            argstr += " --no-cpp-mkl"
        if kwargs.get("full_loop"):
            argstr += " --loop"
        return argstr

    @property
    @abc.abstractmethod
    def _needed_energy_terms(self) -> tuple[micromagneticmodel.Energy]:
        """Needed energy terms in the system."""

    @property
    @abc.abstractmethod
    def _supported_energy_terms(self) -> tuple[micromagneticmodel.Energy]:
        """Supported energy terms in the system."""

    @abc.abstractmethod
    def _checkargs(self, kwargs: dict[str, Any]) -> None:
        """Check driver arguments in-place."""

    @abc.abstractmethod
    def _get_required_p2_arguments(self, system: micromagneticmodel.System, kwargs: dict[str, Any]) -> dict[str, Any]:
        """Get arguments that are required for the ``p2`` input file."""

    def _write_input_files(self, system: micromagneticmodel.System, **kwargs: Any) -> None:
        """Write input files."""
        mesh = scripts.mesh_data(system)
        np.savez(f"{system.name}.npz", **mesh)
        system.m.save("m0.vtu")
        Path(f"{system.name}.krn").write_text(scripts.krn_script(system), encoding="utf-8")

        p2_arguments = self._get_required_p2_arguments(system, kwargs)
        p2_arguments.update(dict(self))
        Path(f"{system.name}.p2").write_text(
            scripts.p2_script(
                system,
                **p2_arguments,
            ),
            encoding="utf-8",
        )

    def _call(
        self,
        system: micromagneticmodel.System,
        runner: tommos_adapter.tommos_runner.TommosRunner,
        verbose: int = 1,
        **kwargs: Any,
    ) -> None:
        """Call runner to launch the simulation."""
        if runner is None:
            runner = TommosRunner()
        runner.call(
            argstr=self.get_argstr(system, **kwargs),
            verbose=verbose,
            total=kwargs.get("n"),
            glob_name=f"hyst_{system.name}/*.vtu",
        )

    def _schedule_commands(
        self,
        system: micromagneticmodel.System,
        runner: tommos_adapter.tommos_runner.TommosRunner,
        **kwargs: Any,
    ) -> list[str]:
        """Get the tommos command to add to a schedule script.

        Args:
            system: Micromagnetic system.
            runner: Runner object defining the calculator.
            **kwargs: Optional keyword arguments passed to the scheduler call.

        Returns:
            Command that runs the tommos hysteresis simulation.
        """
        if runner is None:
            runner = TommosRunner()
        return [runner._call(argstr=self.get_argstr(system, **kwargs), dry_run=True)]

    def _read_data(self, system: micromagneticmodel.System) -> None:
        """Read generated data.

        After this function is called, the state `system.m` is updated.

        Args:
            system: Micromagnetic system.
        """
        output_directory = Path(f"hyst_{system.name}")
        indexed_output_files = []
        for output_file in output_directory.glob("state_cfg*.vtu"):
            match = re.fullmatch(r"state_cfg(\d+)_.*\.vtu", output_file.name)
            if match is not None:
                indexed_output_files.append((int(match.group(1)), output_file))

        if not indexed_output_files:
            raise RuntimeError(f"No tommos VTU output found in '{output_directory}'.")

        last_output_file = max(indexed_output_files, key=lambda item: item[0])[1]
        output_state = _read_magnetization_grid(last_output_file)

        reference_points = scripts.mesh_data(system)["knt"]
        magnetization = _magnetization_at_reference_points(reference_points, output_state)

        table_file = output_directory / "mammos_hysteresis.csv"
        try:
            table = table_from_file(table_file, x=self._x)
        except (OSError, RuntimeError, ValueError) as error:
            raise RuntimeError(f"Cannot read tommos table '{table_file}'.") from error

        system.m.point_data["m"] = magnetization.copy()
        system.table = table

    def schedule_kwargs_setup(self, schedule_kwargs: dict[str, Any]) -> None:
        """Validate and convert hysteresis arguments for a scheduled run.

        Args:
            schedule_kwargs: Arguments containing the starting field direction ``h_direction``, initial magnitude
                ``h_start`` in A/m, final magnitude ``h_final`` in A/m, and number of field steps ``n``.

        Raises:
            ValueError: If arguments are missing or do not define a valid
                collinear field sweep.
        """
        self._checkargs(schedule_kwargs)

    def drive_kwargs_setup(self, drive_kwargs: dict[str, Any]) -> None:
        """Validate and convert hysteresis arguments for a direct run.

        Args:
            drive_kwargs: Arguments containing the starting field direction ``h_direction``, initial magnitude
                ``h_start`` in A/m, final magnitude ``h_final`` in A/m, and number of field steps ``n``.

        Raises:
            ValueError: If arguments are missing or do not define a valid
                collinear field sweep.
        """
        self._checkargs(drive_kwargs)

    def _check_system(self, system: micromagneticmodel.System) -> None:
        """Check that the system is well defined.

        Args:
            system: Micromagnetic system.

        Raises:
            TypeError: If ``system.m`` is not a PyVista unstructured grid.
            RuntimeError: If energy, magnetization, or required grid data are
                missing or invalid.
        """
        # check energies
        if len(system.energy) == 0:
            raise RuntimeError("System's energy is not defined")
        # check needed energy
        for needed_energy in self._needed_energy_terms:
            if not system.energy.get(type=needed_energy):
                raise ValueError(
                    f"Needed energy {needed_energy} not defined in system {system} with energies {system.energy=}"
                )
        # check supported energies and attributes
        for term in system.energy:
            if type(term) not in self._supported_energy_terms:
                raise ValueError(f"Energy term {term!r} is not supported by this driver.")
            if len(system.energy.get(type=type(term))) > 1:
                raise ValueError(f"Multiple energy terms of type {type(term)} are not supported.")

        if system.m is None:
            raise RuntimeError(f"Undefined magnetization state in given system {system}.")
        if not isinstance(system.m, pv.UnstructuredGrid):
            raise TypeError("tommos requires system.m to be a pyvista.UnstructuredGrid.")
        if "m" not in system.m.point_data:
            raise RuntimeError("The magnetization array 'm' is missing from system.m.point_data.")
        for name in ("mat_id", "Ms"):
            if name not in system.m.cell_data:
                raise RuntimeError(f"The material array '{name}' is missing from system.m.cell_data.")
        if "mesh_unit_length" not in system.m.field_data:
            raise RuntimeError("The scaling factor 'mesh_unit_length' is missing from system.m.field_data.")

        if len(np.unique(system.m.cell_data["mat_id"])) > 1 and not {"mat_ids", "mat_names"}.issubset(
            system.m.field_data
        ):
            raise RuntimeError(
                "Field data 'mat_ids' and 'mat_names' are necessary for multigrain materials. "
                f"Got field data: {system.m.field_data}."
            )

        magnetization = np.asarray(system.m.point_data["m"])
        expected_shape = (system.m.n_points, 3)
        if magnetization.shape != expected_shape:
            raise RuntimeError(f"The magnetization array 'm' must have shape {expected_shape}.")
        if not np.all(np.isfinite(magnetization)):
            raise RuntimeError("The magnetization array 'm' must contain only finite values.")

        magnetization_norm = np.linalg.norm(magnetization, axis=1)
        if not np.allclose(magnetization_norm, 1, rtol=1e-6, atol=1e-6):
            raise RuntimeError("The magnetization array 'm' must contain unit vectors at every mesh point.")
        if not np.allclose(magnetization, magnetization[0], rtol=1e-12, atol=1e-14):
            raise RuntimeError(
                "tommos adapter currently supports only a uniform initial magnetization; "
                "writing a restart VTU file is not implemented yet."
            )

        if system.T != 0:
            raise RuntimeError(f"`tommos` supports only T=0 K. Given temperature: {system.T} K.")

        try:
            scripts.mesh_data(system)
            scripts.krn_data(system)
        except (TypeError, ValueError) as error:
            raise RuntimeError(f"System cannot be translated to tommos input: {error}") from error

    @property
    def _x(self) -> str:
        return "B_hysteresis"


class MinDriver(Driver):
    """Driver to relax a micromagnetic system.

    The minimization is executed when calling :meth:`drive` or :meth:`schedule` and no arguments are needed in these
    methods. It is possible to define a Zeeman energy term and define the external field in the ``H`` argument.

    Examples:
        1. Defining a driver.

        >>> import tommos_adapter as ta
        ...
        >>> md = ta.MinDriver()

        2. Passing an argument which is not allowed.

        >>> import tommos_adapter as ta
        ...
        >>> md = ta.MinDriver(myarg=1)
        Traceback (most recent call last):
           ...
        AttributeError: ...

        3. Getting the list of allowed attributes.

        >>> import tommos_adapter as ta
        ...
        >>> md = ta.MinDriver()
        >>> md._allowed_attributes
        [...]

    """

    @property
    def _needed_energy_terms(self) -> tuple[micromagneticmodel.Energy]:
        """Needed energy terms in the system."""
        return (mm.Demag,)

    @property
    def _supported_energy_terms(self) -> tuple[micromagneticmodel.Energy]:
        """Supported energy terms in the system."""
        return (mm.Exchange, mm.UniaxialAnisotropy, mm.Demag, mm.Zeeman)

    def _checkargs(self, kwargs: dict[str, Any]) -> None:
        """Validate driver arguments."""
        if {"h_direction", "h_start", "h_final", "n"}.intersection(kwargs):
            raise TypeError(
                "Arguments `h_direction`, `h_start`, `h_final`, `n` are not supported in `MinDriver`. "
                f"Given arguments: {kwargs}"
            )

    def _get_required_p2_arguments(self, system: micromagneticmodel.System, kwargs: dict[str, Any]) -> dict[str, Any]:
        """Get arguments that are required for the ``p2`` input file.

        If the system has a Zeeman energy, the ``MinDriver`` needs to convert the external field into a
        field protocol understandable by ``tommos``.

        - ``hx``: ``x`` component in Cartesian coordinates of applied field axis.
        - ``hy``: ``y`` component in Cartesian coordinates of applied field axis.
        - ``hz``: ``z`` component in Cartesian coordinates of applied field axis.
        - ``hstart``: Start field magnitude in Tesla.
        - ``hfinal``: Final field magnitude in Tesla.

        The parameter ``hstep`` is set to 1 internally because ``tommos`` always requires a non-zero field step.

        If the system does not have a Zeeman energy, the start and final field magnitude are set to zero and the
        Cartesian coordinates are not set.

        Args:
            system: Micromagnetic system.
            kwargs: Given keyword arguments.

        Returns:
            Dictionary of parsed required argument for the `p2` input file.
        """
        if energy := system.energy.get(type=mm.Zeeman):
            zeeman = energy[0]  # this catches the Zeeman energy without knowing the name
            if callable(zeeman.func) or isinstance(zeeman.func, str):
                raise ValueError(f"Changing external field is not supported. Given {zeeman=}.")

            H = zeeman.H
            if isinstance(H, dict):
                raise ValueError(f"Multi-domain external field is not supported. Given {H=}.")
            elif isinstance(H, df.Field):
                raise ValueError(f"External field given as a `discretisedfield.Field` is not supported. Given {H=}.`")
            else:
                H_norm = np.linalg.norm(H)
                h = np.array(H) / H_norm if H_norm > 0 else (0, 0, 1)
                hx, hy, hz = h
                H_norm *= mm.consts.mu0
                return {"hx": hx, "hy": hy, "hz": hz, "hstart": H_norm, "hfinal": H_norm}
        else:
            return {"hstart": 0.0, "hfinal": 0.0}


class HysteresisDriver(Driver):
    """Driver to run a hysteresis loop.

    The field sweep is defined when calling :meth:`drive` or :meth:`schedule` using the arguments ``h_direction``,
    an iterable representing the unit vector of the direction of the external field, ``h_start``, the initial magnitude,
    ``h_final``, the final magnitude``, and ``n``, the number of field steps.

    Examples:
        1. Defining a driver.

        >>> import tommos_adapter as ta
        ...
        >>> hd = ta.HysteresisDriver()

        2. Passing an argument which is not allowed.

        >>> import tommos_adapter as ta
        ...
        >>> md = ta.HysteresisDriver(myarg=1)
        Traceback (most recent call last):
           ...
        AttributeError: ...

        3. Getting the list of allowed attributes.

        >>> import tommos_adapter as ta
        ...
        >>> hd = ta.HysteresisDriver()
        >>> hd._allowed_attributes
        [...]

    """

    @property
    def _needed_energy_terms(self) -> tuple[micromagneticmodel.Energy]:
        """Needed energy terms in the system."""
        return (mm.Demag,)

    @property
    def _supported_energy_terms(self) -> tuple[micromagneticmodel.Energy]:
        """Supported energy terms in the system."""
        return (mm.Exchange, mm.UniaxialAnisotropy, mm.Demag)

    def _checkargs(self, kwargs: dict[str, Any]) -> None:
        """Validate and convert hysteresis arguments to tommos parameters."""
        required_arguments = {"h_direction", "h_start", "h_final", "n"}
        if not required_arguments.issubset(kwargs):
            raise ValueError("`h_direction`, `h_start`, `h_final`, and `n` must all be provided.")

        h_direction = _check_direction(kwargs.pop("h_direction"))
        h_start = _check_field_magnitude(kwargs.pop("h_start"), "h_start")
        h_final = _check_field_magnitude(kwargs.pop("h_final"), "h_final")
        n = _check_number_field_steps(kwargs.get("n"))
        h_start_Tesla = h_start * mm.consts.mu0
        h_final_Tesla = h_final * mm.consts.mu0
        h_step_Tesla = (h_final_Tesla - h_start_Tesla) / (n - 1)

        kwargs.update(
            hx=h_direction[0],
            hy=h_direction[1],
            hz=h_direction[2],
            hstart=h_start_Tesla,
            hfinal=h_final_Tesla,
            hstep=h_step_Tesla,
        )

    def _get_required_p2_arguments(self, system: micromagneticmodel.System, kwargs: dict[str, Any]) -> dict[str, Any]:
        """Get arguments that are required for the ``p2`` input file.

        For a ``HysteresisDriver``, the necessary arguments are the one regarding the field protocol:

        - ``hx``: ``x`` component in Cartesian coordinates of applied field axis.
        - ``hx``: ``y`` component in Cartesian coordinates of applied field axis.
        - ``hz``: ``z`` component in Cartesian coordinates of applied field axis.
        - ``hstart``: Start field magnitude in Tesla.
        - ``hfinal``: Final field magnitude in Tesla.
        - ``hstep``: Uniform field step in the field protocol.

        Args:
            system: Micromagnetic system.
            kwargs: Given keyword arguments.
        """
        return {name: kwargs[name] for name in ("hx", "hy", "hz", "hstart", "hfinal", "hstep")}


def _check_direction(h_direction: Sequence[numbers.Real]) -> numpy.ndarray:
    """Check field value and convert it to normalized NumPy array.

    Args:
        h_direction: Direction array to check and convert to NumPy array.

    Returns:
        Normalized NumPy array.

    Raises:
        RuntimeError: Given direction is not convertible to a numeric NumPy array.
        RuntimeError: Given direction is not a one-dimensional array of three numerical values.
        ValueError: Given direction contains infinite values.
        ValueError: Given direction has zero magnitude.
    """
    try:
        h = np.asarray(h_direction, dtype=float)
    except Exception as exc:
        raise RuntimeError(f"Conversion of direction `h_direction` to NumPy array failed. {h_direction=}") from exc
    if h.shape != (3,):
        raise RuntimeError(
            f"Direction `h_direction` must be a one-dimensional array containing three "
            f"numerical values. {h_direction=}."
        )
    if not np.all(np.isfinite(h)):
        raise ValueError(f"Direction `h_direction` must contain only finite values. Got {h_direction=}")
    if (h_norm := np.linalg.norm(h)) > 0:
        return h / h_norm
    else:
        raise ValueError(f"Direction `h_direction` cannot have zero norm. Got {h_direction=}")


def _check_field_magnitude(h: numbers.Real, name: str) -> float:
    """Check field magnitude and convert it to a float.

    Args:
        h: Field magnitude.
        name: String for error messages.

    Returns:
        Checked field magnitude as a Python float.

    Raises:
        ValueError: Given direction contains infinite values or NaNs.
    """
    if not (isinstance(h, numbers.Real) and np.isfinite(h)):
        raise ValueError(f"Field magnitude `{name}` must be a single finite real number. Got {h}")
    return float(h)


def _check_number_field_steps(n: numbers.Integral) -> int:
    """Check number of field steps and convert it to an int.

    Args:
        n: Number of field steps.

    Returns:
        Checked number of steps as a Python integer.

    Raises:
        ValueError: Given value is not an integer bigger than 2.
    """
    if not isinstance(n, numbers.Integral) or n < 2 or not np.isfinite(n):
        raise ValueError(f"Parameter `n` (number of field steps) must be an integer bigger than 2. Got: {n}")
    return int(n)
