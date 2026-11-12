from __future__ import annotations

import re
from typing import TYPE_CHECKING

import numpy as np
import pytest

from climateeval import Variable
from climateeval.data import WOA, DataSource, DataSourceInformation
from climateeval.exceptions import DownloadError, MissingDataError
from tests.unit.data._cmorizer import (
    ESMVALTOOL_DATASETS,
    get_sample_cube,
    install_fake_cmorizer,
    stage,
)

if TYPE_CHECKING:
    from pathlib import Path

    from iris.cube import Cube

#: Variables provided, with the CMOR table the ESMValTool CMORizer writes them
#: for (see ``esmvaltool/cmorizers/data/cmor_config/WOA.yml``).
SUPPORTED_VARIABLES = {
    "so": "Omon",
    "thetao": "Omon",
    "no3": "Oyr",
    "o2": "Oyr",
    "po4": "Oyr",
    "si": "Oyr",
}

#: Variables of WOA that ClimateEval knows (the others cannot be requested).
KNOWN_VARIABLES = ("so", "thetao")


def _formatted_name(var_name: str) -> str:
    """Get the name the CMORizer gives the formatted file of a variable."""
    mip = SUPPORTED_VARIABLES[var_name]
    return f"OBS6_WOA_clim_2018_{mip}_{var_name}_200001-200001.nc"


def _climatology_cube(var_name: str) -> Cube:
    """Get the single time field of a climatology (dated 1970)."""
    return get_sample_cube(var_name)[:1]


@pytest.fixture
def data_source() -> WOA:
    return WOA()


def test_data_source(data_source: WOA) -> None:
    assert data_source.name == "WOA"
    assert data_source.id == "observation_WOA"
    assert data_source.information == DataSourceInformation(
        name="WOA",
        category="observation",
        institute="NOAA NCEI",
        references=("https://doi.org/10.7289/V5/ATLAS-NESDIS-87",),
    )
    assert sorted(data_source._supported_var_names) == sorted(SUPPORTED_VARIABLES)
    # The tier selects the directory the formatted files are taken from
    assert data_source._tier == ESMVALTOOL_DATASETS["WOA"]["tier"]


@pytest.mark.parametrize("var_name", KNOWN_VARIABLES)
def test_supported_variable(data_source: WOA, var_name: str) -> None:
    data_source._check_supported_variables(Variable(var_name, var_name, "mon"))


def test_unsupported_variable(
    data_source: WOA,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls = install_fake_cmorizer(monkeypatch, tmp_path, {})
    msg = "observation_WOA does not provide variable 'tos'"
    with pytest.raises(NotImplementedError, match=msg):
        data_source.download(Variable("tos", "tos", "mon"), tmp_path / "data")

    assert calls == []


@pytest.mark.parametrize("var_name", KNOWN_VARIABLES)
def test_get_cube_ignores_timerange(
    data_source: WOA,
    tmp_path: Path,
    var_name: str,
) -> None:
    """The climatology is compared with any period of the model."""
    variable = Variable(var_name, var_name, "mon", timerange="2000/2010")
    staged_cube = _climatology_cube(var_name)
    stage(data_source, tmp_path, variable, staged_cube)

    # The time range does not match the date of the climatology ...
    with pytest.raises(MissingDataError, match="Selected timerange is 2000/2010"):
        DataSource.get_cube(data_source, tmp_path, variable)

    # ... which must not matter
    cube = data_source.get_cube(tmp_path, variable, download_missing_data=False)

    assert cube.var_name == var_name
    assert cube.units == variable.units
    assert cube.shape == staged_cube.shape
    np.testing.assert_allclose(cube.data, staged_cube.data)


def test_get_cube_keeps_other_variable_settings(
    data_source: WOA,
    tmp_path: Path,
) -> None:
    """Only the time range is dropped, e.g. not the region."""
    variable = Variable(
        "thetao",
        "thetao",
        "mon",
        timerange="2000/2010",
        min_lat=10.0,
        units="K",
    )
    staged_cube = _climatology_cube("thetao")
    stage(data_source, tmp_path, variable, staged_cube)

    cube = data_source.get_cube(tmp_path, variable, download_missing_data=False)

    assert cube.units == "K"
    np.testing.assert_allclose(cube.coord("latitude").points, [30.0])
    np.testing.assert_allclose(cube.data, staged_cube.data[:, :, 2:, :] + 273.15)


def test_get_cube_downloads_and_formats(
    data_source: WOA,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    variable = Variable("thetao", "thetao", "mon", timerange="2000/2010")
    formatted_cube = _climatology_cube("thetao")
    calls = install_fake_cmorizer(
        monkeypatch,
        tmp_path,
        {_formatted_name("thetao"): formatted_cube},
    )

    cube = data_source.get_cube(tmp_path / "data", variable)

    assert calls == [("download", "WOA"), ("format", "WOA")]
    assert cube.var_name == "thetao"
    np.testing.assert_allclose(cube.data, formatted_cube.data)
    data_dir = tmp_path / "data" / "observation_WOA" / "mon" / "thetao"
    assert [p.name for p in data_dir.iterdir()] == [_formatted_name("thetao")]


def test_get_cube_downloads_disabled(data_source: WOA, tmp_path: Path) -> None:
    msg = (
        "Variable(id='so') of observation_WOA would need to be downloaded, but "
        "downloads are disabled"
    )
    with pytest.raises(DownloadError, match=re.escape(msg)):
        data_source.get_cube(
            tmp_path,
            Variable("so", "so", "mon", timerange="2000/2010"),
            download_missing_data=False,
        )
