"""Test min driver."""

import configparser
import re
import sys

import discretisedfield as df
import micromagneticmodel as mm
import numpy as np
import pytest

import tommos_adapter as ta


def test_allowed_attributes():
    assert ta.MinDriver()._allowed_attributes == ["mstep", "method", "max_iter", "tol_fun", "eps_a", "num_devices"]
    driver = ta.MinDriver(max_iter=1000, tol_fun=1e-8, eps_a="auto")
    assert dict(driver) == {"max_iter": 1000, "tol_fun": 1e-8, "eps_a": "auto"}
    with pytest.raises(AttributeError, match="Invalid attribute key"):
        ta.MinDriver(unexpected_argument=1)


@pytest.mark.parametrize(
    "H, hx, hy, hz, h_val",
    [
        ((1e6, 0, 0), 1, 0, 0, 1e6),
        (np.array([0, -2e6, 0]), 0, -1, 0, 2e6),
        ([1e6, 1e6, 1e6], 1 / np.sqrt(3), 1 / np.sqrt(3), 1 / np.sqrt(3), 1e6 * np.sqrt(3)),
    ],
)
def test_correct_zeeman(H, hx, hy, hz, h_val):
    """Test `MinDriver` argument processing with correct Zeeman energy term."""
    system = mm.System(name="test_correct_zeeman")
    system.energy = mm.Demag() + mm.Zeeman(H=H)
    md = ta.MinDriver()
    args = md._get_required_p2_arguments(system, {})
    np.testing.assert_allclose(args["hx"], hx)
    np.testing.assert_allclose(args["hy"], hy)
    np.testing.assert_allclose(args["hz"], hz)
    np.testing.assert_allclose(args["hstart"], h_val * mm.consts.mu0)
    np.testing.assert_allclose(args["hfinal"], h_val * mm.consts.mu0)


def test_without_zeeman():
    """Test `MinDriver` argument processing without Zeeman energy term."""
    system = mm.System(name="test_no_zeeman")
    system.energy = mm.Demag()
    md = ta.MinDriver()
    assert md._get_required_p2_arguments(system, {}) == {"hstart": 0.0, "hfinal": 0.0}


def test_zeeman_zero_H():
    """Test `MinDriver` argument processing without Zeeman energy term."""
    system = mm.System(name="test_zeeman_zero")
    system.energy = mm.Demag() + mm.Zeeman(H=(0, 0, 0))
    md = ta.MinDriver()
    args = md._get_required_p2_arguments(system, {})
    assert args == {"hx": 0, "hy": 0, "hz": 1, "hstart": 0, "hfinal": 0}


def test_wrong_zeeman_dict():
    """Test `MinDriver` argument processing with wrong Zeeman energy term (defined by dictionary)."""
    system = mm.System(name="test_dict_zeeman")
    system.energy = mm.Demag() + mm.Zeeman(H={"region1": (0, 0, 1e6), "region2": (0, 0, -1e6)})
    md = ta.MinDriver()
    with pytest.raises(ValueError, match="Multi-domain external field is not supported."):
        md._get_required_p2_arguments(system, {})


def test_wrong_zeeman_changing():
    """Test `MinDriver` argument processing with wrong Zeeman energy term (changing via `func`)."""
    system = mm.System(name="test_changing_zeeman")

    system.energy = mm.Demag() + mm.Zeeman(H=(0, 0, 1e6), func="sin", f=1e9, t0=0)
    md = ta.MinDriver()
    with pytest.raises(ValueError, match="Changing external field is not supported."):
        md._get_required_p2_arguments(system, {})

    system.energy = mm.Demag() + mm.Zeeman(H=(0, 0, 1e6), func=lambda t: np.exp(-t / 1e-10), dt=1e-13)
    md = ta.MinDriver()
    with pytest.raises(ValueError, match="Changing external field is not supported."):
        md._get_required_p2_arguments(system, {})


def test_wrong_zeeman_discretisedfield():
    """Test `MinDriver` argument processing with wrong Zeeman energy term (defined via discretisedfield)."""
    system = mm.System(name="test_discretisedfield_zeeman")

    region = df.Region(p1=(0, 0, 0), p2=(5e-9, 5e-9, 10e-9))
    mesh = df.Mesh(region=region, n=(5, 5, 10))
    H = df.Field(mesh, nvdim=3, value=(1e6, -1e6, 0))

    system.energy = mm.Demag() + mm.Zeeman(H=H)
    md = ta.MinDriver()
    with pytest.raises(ValueError, match="External field given as a `discretisedfield.Field` is not supported."):
        md._get_required_p2_arguments(system, {})


def test_check_system_unsupported_energies(m_cube_20_001):
    """Test that `MinDriver` does not support RKKY energy terms."""
    system = mm.System(name="test_unsupported_energies")
    state = m_cube_20_001.copy()
    system.m = state
    system.energy = mm.Demag() + mm.RKKY()
    md = ta.MinDriver()
    with pytest.raises(ValueError, match=r"Energy term RKKY\(\) is not supported by this driver"):
        md._check_system(system)


def test_check_system_requires_unstructured_grid():
    """`MinDriver` does not accept a discretisedfield magnetization."""
    system = mm.System(name="test_discretisedfield")
    system.energy = mm.Demag()
    region = df.Region(p1=(0, 0, 0), p2=(1e-9, 1e-9, 1e-9))
    mesh = df.Mesh(region=region, n=(1, 1, 1))
    system.m = df.Field(mesh, nvdim=3, value=(0, 1, 1), norm=1e6)

    with pytest.raises(TypeError, match="requires system.m to be a pyvista.UnstructuredGrid"):
        ta.MinDriver()._check_system(system)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"h_direction": (1, 0, 0)},
        {"h_start": -1.0},
        {"h_final": 1.0},
        {"n": 3},
    ],
)
def test_wrong_args(kwargs):
    """Test `MinDriver` with not allowed arguments."""
    with pytest.raises(TypeError, match="Arguments `h_direction`, `h_start`, `h_final`, `n` are not supported"):
        ta.MinDriver()._checkargs(kwargs)


def test_all_p2(m_tiny, tmp_path):
    """Test all parameters contained in p2 are read and parsed.

    It is enough to test parameters different than the default value.
    """
    mesh_unit_length = 1.2e-9
    m_array = np.array([1.0, 2.0, 3.0]) / np.sqrt(14)
    h_direction = np.array([-2.0, 3.0, 1.0]) / np.sqrt(14)
    B_val = 3
    mstep = 1.0
    method = "tr"
    max_iter = 100
    tol_fun = 1e-3
    eps_a = 1e-9

    m_tiny.field_data["mesh_unit_length"] = mesh_unit_length
    m_tiny.point_data["m"] = np.tile(m_array, (m_tiny.n_points, 1))
    system = mm.System(name="test_p2", m=m_tiny)
    system.energy = mm.Demag() + mm.Zeeman(H=B_val / mm.consts.mu0 * h_direction)
    hd = ta.MinDriver(mstep=mstep, method=method, max_iter=max_iter, tol_fun=tol_fun, eps_a=eps_a)
    hd.drive(system, dirname=tmp_path, verbose=0)

    config = configparser.ConfigParser()
    config.read(tmp_path / "test_p2" / "drive-0" / "test_p2.p2")
    assert config.getfloat("mesh", "size") == pytest.approx(mesh_unit_length)
    assert config.getfloat("initial state", "mx") == pytest.approx(m_array[0])
    assert config.getfloat("initial state", "my") == pytest.approx(m_array[1])
    assert config.getfloat("initial state", "mz") == pytest.approx(m_array[2])
    assert config.getfloat("field", "hstart") == pytest.approx(B_val)
    assert config.getfloat("field", "hfinal") == pytest.approx(B_val)
    assert config.getfloat("field", "hstep") == pytest.approx(1)
    assert config.getfloat("field", "hx") == pytest.approx(h_direction[0])
    assert config.getfloat("field", "hy") == pytest.approx(h_direction[1])
    assert config.getfloat("field", "hz") == pytest.approx(h_direction[2])
    assert config.getfloat("field", "mstep") == pytest.approx(mstep)
    assert config.get("minimizer", "method") == method
    assert config.getint("minimizer", "max_iter") == max_iter
    assert config.getfloat("minimizer", "tol_fun") == pytest.approx(tol_fun)
    assert config.getfloat("minimizer", "eps_a") == pytest.approx(eps_a)

    log = (tmp_path / "test_p2" / "drive-0" / "hyst_test_p2" / "params.log").read_text()
    # np.testing.assert_allclose(search_p2_parameter(log, "m0_dir", "array"), m_array)
    # bug in `tommos`: see https://github.com/MaMMoS-project/tommos/issues/92
    assert search_p2_parameter(log, "B_start", "float") == pytest.approx(B_val)
    assert search_p2_parameter(log, "B_end", "float") == pytest.approx(B_val)
    assert search_p2_parameter(log, "dB", "float") == pytest.approx(1.0)
    np.testing.assert_allclose(search_p2_parameter(log, "h_dir", "array"), h_direction)
    assert search_p2_parameter(log, "mstep", "float") == pytest.approx(mstep)
    assert search_p2_parameter(log, "method", "str") == method
    assert search_p2_parameter(log, "max_iter", "int") == max_iter
    assert search_p2_parameter(log, "tau_f", "float") == pytest.approx(tol_fun)
    assert search_p2_parameter(log, "eps_a", "exp") == pytest.approx(eps_a)


def search_p2_parameter(log: str, name: str, type_: str) -> re.Match:
    """Search p2 parameter into log file given name and type."""
    match type_:
        case "int":
            regexp_type = r"\d+"
        case "float":
            regexp_type = r"[+-]?(\d+[.])?\d+"
        case "exp":
            regexp_type = r"[+-]?\d+e[+-]?\d+"
        case "str":
            regexp_type = r"\w+"
        case "array":
            regexp_type = r"(\[)?([+-]?(\d+[.])?\d+(,\s*)?)+(\])?"
    res = re.search(rf"\| {name} \| {regexp_type} \| .p2 \|", log)
    value = res.group().split("|")[2].strip()
    match type_:
        case "str":
            return value
        case "int":
            return int(value)
        case "array":
            return np.array(value.removeprefix("[").removesuffix("]").split(", "), dtype=float)
        case _:  # both "float" and "exp"
            return float(value)


def test_write_input_files_after_checking(m_cube_20_001, tmp_path, monkeypatch):
    """Check inputs after processing the field arguments."""
    system = mm.System(name="test_write_input_files_after_checking")
    state = m_cube_20_001.copy()
    system.m = state
    system.energy = mm.Demag() + mm.Zeeman(H=(0, 0, 2e6))
    md = ta.MinDriver(max_iter=1000, tol_fun=1e-8, eps_a="auto")
    kwargs = {}
    monkeypatch.chdir(tmp_path)
    md._checkargs(kwargs)
    md._write_input_files(system, **kwargs)
    assert (tmp_path / "test_write_input_files_after_checking.npz").is_file()
    assert (tmp_path / "test_write_input_files_after_checking.krn").is_file()
    assert (tmp_path / "test_write_input_files_after_checking.p2").is_file()
    krn_text = (tmp_path / "test_write_input_files_after_checking.krn").read_text()
    assert krn_text == "# theta (rad) phi (rad) K1 (J/m3) not used Js (Tesla) A (J/m)\n0 0 0 0 1 0\n"
    assert (tmp_path / "test_write_input_files_after_checking.p2").is_file()


def test_schedule_command():
    """Test driver schedule command."""
    system = mm.System(name="test_schedule_command")
    md = ta.MinDriver()
    tr = ta.TommosRunner()
    schedule_command = "tommos loop test_schedule_command --add-shell"
    if sys.platform == "darwin":
        schedule_command += " --cpu-spmv-backend scipy --no-cpp-mkl"
    assert md._schedule_commands(system, tr) == [schedule_command]
    assert md._schedule_commands(system, None) == [schedule_command]


def test_x():
    """Test `x` label."""
    assert ta.MinDriver()._x == "B_hysteresis"
