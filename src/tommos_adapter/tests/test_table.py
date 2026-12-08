"""Test tommos table output and reusable Ubermag table behaviour."""

import mammos_entity as me
import micromagneticdata as mdata
import numpy as np
import pytest
from ubermagtable.testing import table as table_testing
from ubermagtable.testing.table import *  # noqa: F403

from tommos_adapter.plugins import table_from_file

test_table_units = pytest.mark.skip(
    reason=(
        "The shared test assumes an energy column in J, but tommos "
        "hysteresis output contains energy-density columns in J/m3."
    )
)(table_testing.test_table_units)

test_table_mpl = pytest.mark.skip(
    reason=(
        "The shared plotting test assumes LLG-specific mx and my columns, "
        "which tommos hysteresis output does not provide."
    )
)(table_testing.test_table_mpl)


@pytest.fixture(scope="session")
def tommos_table_file(tommos_simulation):
    """Return the table from the shared tommos simulation."""
    system, output_directory = tommos_simulation
    return output_directory / system.name / "drive-0" / f"hyst_{system.name}" / "mammos_hysteresis.csv"


@pytest.fixture
def table_factory(tommos_table_file):
    """Return a factory backed by actual tommos output."""

    def _factory(**kwargs):
        return table_from_file(tommos_table_file, **kwargs)

    return _factory


@pytest.fixture
def synthetic_table_factory(tmp_path, write_mammos_table):
    """Return a factory backed by synthetic MaMMoS output."""
    table_file = write_mammos_table(tmp_path / "mammos_hysteresis.csv")

    def _factory(**kwargs):
        return table_from_file(table_file, **kwargs)

    return _factory


@pytest.fixture
def table_llg_factory():
    """Skip shared table tests for unsupported LLG output."""
    pytest.skip("tommos does not provide LLG table output.")


@pytest.fixture
def table_llg_25ps():
    """Skip shared table tests for unsupported LLG output."""
    pytest.skip("tommos does not provide LLG table output.")


@pytest.fixture
def table_minimisation_factory():
    """Skip shared table tests for unsupported minimisation output."""
    pytest.skip("tommos does not provide minimisation table output.")


@pytest.fixture
def table_hysteresis_factory(table_factory):
    """Return the supported tommos hysteresis table factory."""
    return table_factory


def test_table_from_file(synthetic_table_factory):
    """Preserve tommos columns, units, and MaMMoS metadata."""
    table = synthetic_table_factory(x="B_hysteresis")

    assert table.x == "B_hysteresis"
    assert list(table.data.columns) == [
        "config",
        "B_hysteresis",
        "J_par",
        "E",
        "gnorm",
        "additional_column",
        "mx",
        "my",
        "mz",
    ]
    assert table.units == {
        "config": "",
        "B_hysteresis": "T",
        "J_par": "T",
        "E": "J / m3",
        "gnorm": "J / m3",
        "additional_column": "",
        "mx": "",
        "my": "",
        "mz": "",
    }
    np.testing.assert_allclose(table.data["additional_column"], (7, 8, 9))
    assert table.attributes["mammos"]["metadata"]["config"]["ontology_label"] == "Index"
    assert table.attributes["mammos"]["metadata"]["E"]["ontology_label"] == "EnergyDensity"


def test_magnetization_components(tommos_simulation):
    """Test magnetization components `mx`, `my`, `mz` from real simulation.

    We compare the average magnetization stored in the `EntityCollection` generated from the output table via
    `table.to_entity_collection()` with the average magnetization evaluated directly from the system at each
    stored magnetization field. The relative tolerance of 5% is chosen arbitrarily.
    """
    system, output_directory = tommos_simulation
    drive = mdata.Data(name=system.name, dirname=output_directory)[0]
    table = table_from_file(
        output_directory / system.name / "drive-0" / f"hyst_{system.name}" / "mammos_hysteresis.csv"
    )
    collection = table.to_entity_collection()

    average_magnetizations = []
    for system_i in drive:
        average_magnetizations.append(np.average(system_i.point_data["m"], axis=0))
    average_magnetizations = np.asarray(average_magnetizations)

    # The magnetization saved on file is volume-averaged, so we set 5% relative tolerance
    np.testing.assert_allclose(average_magnetizations[:, 0], collection.mx.q, rtol=5e-2)
    np.testing.assert_allclose(average_magnetizations[:, 1], collection.my.q, rtol=5e-2)
    np.testing.assert_allclose(average_magnetizations[:, 2], collection.mz.q, rtol=5e-2)


def test_table_from_file_without_renaming(synthetic_table_factory):
    """Retain native tommos column names when renaming is disabled."""
    table = synthetic_table_factory(x="B_ext_T", rename=False)

    assert table.x == "B_ext_T"
    assert "B_ext_T" in table.data
    assert "B_hysteresis" not in table.data


def test_table_to_entity_collection(synthetic_table_factory):
    """Test `table.to_entity_collection()` function."""
    table = synthetic_table_factory(x="B_hysteresis")

    collection = table.to_entity_collection()
    assert [name for name, _entity in collection] == [
        "config",
        "B_hysteresis",
        "J_par",
        "E",
        "gnorm",
        "additional_column",
        "mx",
        "my",
        "mz",
    ]
    assert collection.description == "Synthetic tommos hysteresis output."
    assert collection.config == me.Entity("Index", [0, 1, 2])
    assert collection.B_hysteresis == me.Entity("MagneticFluxDensity", [-1, 0, 1], "T")
    assert collection.J_par == me.Entity("MagneticPolarisation", [-0.9, 0.1, 0.95], "T")
    assert me.Entity("EnergyDensity", [120_000, 100_000, 90_000], "J / m3") == collection.E
    assert collection.gnorm == me.Entity("EnergyDensity", [400, 40, 4], "J / m3")
    assert collection.mx == me.Entity("RatioQuantity", [1, 0, 0])
    assert collection.my == me.Entity("RatioQuantity", [0, 1, 0])
    assert collection.mz == me.Entity("RatioQuantity", [0, 0, 1])
    np.testing.assert_allclose(collection.additional_column, [7, 8, 9])
