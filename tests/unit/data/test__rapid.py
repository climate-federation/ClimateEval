from __future__ import annotations

import re
from typing import TYPE_CHECKING

import iris
import numpy as np
import pytest
from iris.cube import Cube

from climateeval import Variable
from climateeval.data import RAPID, DataSourceInformation
from climateeval.exceptions import DownloadError, MissingDataError
from tests.sample_data.create_sample_data_sources import get_time_coord

if TYPE_CHECKING:
    from pathlib import Path

AMOC = Variable("amoc", "amoc", "mon")

#: AMOC strength of the sample file (kg s-1; about 17 Sv).
AMOC_DATA = np.array([1.6e10, 1.7e10, 1.8e10], dtype=np.float32)


def _save_rapid_file(path: Path) -> None:
    """Save a CMORized RAPID file (the AMOC and a variable that is not used)."""
    amoc = Cube(
        AMOC_DATA,
        var_name="amoc",
        long_name="AMOC at the Rapid array (26.5 N)",
        units="kg s-1",
        dim_coords_and_dims=[(get_time_coord(), 0)],
    )
    other = amoc.copy(AMOC_DATA * 2.0)
    other.var_name = "amoc_error"
    other.long_name = "Error of the AMOC"
    iris.save([other, amoc], path)


@pytest.fixture
def data_source() -> RAPID:
    return RAPID()


@pytest.fixture
def rapid_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    path = tmp_path / "staged" / "OBS6_RAPID_exp_2024.1a_Omon_amoc_2004_2024.nc"
    path.parent.mkdir()
    _save_rapid_file(path)
    monkeypatch.setenv("CLIMATEEVAL_RAPID_FILE", str(path))
    return path


def test_data_source(data_source: RAPID) -> None:
    assert data_source.name == "RAPID"
    assert data_source.id == "observation_RAPID_exp_2024.1a"
    assert data_source.information == DataSourceInformation(
        name="RAPID",
        category="observation",
        institute="RAPID-MOCHA-WBTS",
        exp="exp",
        variant="2024.1a",
        references=("https://doi.org/10.5285/223b34a3-2dc5-3fdc-e063-6c86abc0f730",),
    )
    assert data_source._supported_var_names == ("amoc", "msftmz", "hfbasin")
    assert data_source._FILE_ENVS == {
        "amoc": "CLIMATEEVAL_RAPID_FILE",
        "msftmz": "CLIMATEEVAL_RAPID_MSFTMZ_FILE",
        "hfbasin": "CLIMATEEVAL_RAPID_HFBASIN_FILE",
    }
    # The default file is the one of the data source's experiment and version
    assert data_source._DEFAULT_FILES["amoc"].endswith(
        "/Tier3/RAPID/OBS6_RAPID_exp_2024.1a_Omon_amoc_2004_2024.nc",
    )


@pytest.mark.usefixtures("rapid_file")
def test_get_cube(data_source: RAPID, tmp_path: Path) -> None:
    """The AMOC is read from the file, not derived (``amoc`` is ``derived``)."""
    cube = data_source.get_cube(tmp_path / "data", AMOC, download_missing_data=False)

    assert cube.var_name == "amoc"
    assert cube.units == "kg s-1"
    assert cube.shape == (3,)
    np.testing.assert_allclose(cube.data, AMOC_DATA)
    # The file is used where it is: nothing is copied into the data directory
    assert not (tmp_path / "data").exists()


@pytest.mark.usefixtures("rapid_file")
def test_get_cube_applies_variable_settings(data_source: RAPID, tmp_path: Path) -> None:
    variable = Variable("amoc", "amoc", "mon", timerange="1971/1972", units="Tg s-1")

    cube = data_source.get_cube(tmp_path, variable)

    assert cube.units == "Tg s-1"
    np.testing.assert_allclose(cube.data, AMOC_DATA[1:] / 1e9)


def test_get_cube_uses_default_file(
    data_source: RAPID,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Without the environment variable, the default location is read."""
    default_file = tmp_path / "default.nc"
    _save_rapid_file(default_file)
    monkeypatch.delenv("CLIMATEEVAL_RAPID_FILE", raising=False)
    monkeypatch.setitem(RAPID._DEFAULT_FILES, "amoc", str(default_file))

    cube = data_source.get_cube(tmp_path, AMOC)

    np.testing.assert_allclose(cube.data, AMOC_DATA)


def test_get_cube_missing_file(
    data_source: RAPID,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    missing_file = tmp_path / "not_staged.nc"
    monkeypatch.setenv("CLIMATEEVAL_RAPID_FILE", str(missing_file))

    msg = (
        f"RAPID file {missing_file} not found for Variable(id='amoc') of "
        f"observation_RAPID_exp_2024.1a"
    )
    with pytest.raises(MissingDataError, match=re.escape(msg)):
        data_source.get_cube(tmp_path, AMOC)


@pytest.mark.usefixtures("rapid_file")
def test_get_cube_unsupported_variable(data_source: RAPID, tmp_path: Path) -> None:
    msg = (
        "observation_RAPID_exp_2024.1a does not provide variable 'tos' "
        "(supported: ['amoc', 'hfbasin', 'msftmz'])"
    )
    with pytest.raises(NotImplementedError, match=re.escape(msg)):
        data_source.get_cube(tmp_path, Variable("tos", "tos", "mon"))


def test_download_is_not_possible(data_source: RAPID, tmp_path: Path) -> None:
    msg = (
        "observation_RAPID_exp_2024.1a cannot be downloaded automatically; "
        "stage the CMORized RAPID amoc file and set CLIMATEEVAL_RAPID_FILE"
    )
    with pytest.raises(DownloadError, match=re.escape(msg)):
        data_source.download(AMOC, tmp_path)

    assert not list(tmp_path.iterdir())
