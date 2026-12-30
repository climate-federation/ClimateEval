from __future__ import annotations

import re
from typing import TYPE_CHECKING

import numpy as np
import pytest

from climateeval import Variable
from climateeval.data import ESACCIOC, DataSourceInformation
from climateeval.exceptions import DownloadError
from tests.unit.data._cmorizer import (
    ESMVALTOOL_DATASETS,
    get_sample_cube,
    install_fake_cmorizer,
    stage,
)

if TYPE_CHECKING:
    from pathlib import Path

#: Variables provided, with the CMOR table the ESMValTool CMORizer writes them
#: for (see ``esmvaltool/cmorizers/data/cmor_config/ESACCI-OC.yml``).
SUPPORTED_VARIABLES = {"chl": "Omon"}


def _formatted_name(var_name: str) -> str:
    """Get the name the CMORizer gives the formatted file of a variable."""
    mip = SUPPORTED_VARIABLES[var_name]
    return f"OBS6_ESACCI-OC_sat_fv6.0_{mip}_{var_name}_197001-197202.nc"


@pytest.fixture
def data_source() -> ESACCIOC:
    return ESACCIOC()


def test_data_source(data_source: ESACCIOC) -> None:
    assert data_source.name == "ESACCI-OC"
    assert data_source.id == "observation_ESACCI-OC"
    assert data_source.information == DataSourceInformation(
        name="ESACCI-OC",
        category="observation",
        institute="ESA",
        references=("http://doi.org/10.5285/1dbe7a109c0244aaad713e078fd3059a",),
    )
    assert data_source._supported_var_names == tuple(SUPPORTED_VARIABLES)
    # The tier selects the directory the formatted files are taken from
    assert data_source._tier == ESMVALTOOL_DATASETS["ESACCI-OC"]["tier"]


@pytest.mark.parametrize("var_name", SUPPORTED_VARIABLES)
def test_supported_variable(data_source: ESACCIOC, var_name: str) -> None:
    data_source._check_supported_variables(Variable(var_name, var_name, "mon"))


def test_unsupported_variable(
    data_source: ESACCIOC,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls = install_fake_cmorizer(monkeypatch, tmp_path, {})
    msg = "observation_ESACCI-OC does not provide variable 'tos'"
    with pytest.raises(NotImplementedError, match=msg):
        data_source.download(Variable("tos", "tos", "mon"), tmp_path / "data")

    assert calls == []


@pytest.mark.parametrize("var_name", SUPPORTED_VARIABLES)
def test_get_cube_from_staged_file(
    data_source: ESACCIOC,
    tmp_path: Path,
    var_name: str,
) -> None:
    variable = Variable(var_name, var_name, "mon")
    staged_cube = get_sample_cube(var_name)
    path = stage(data_source, tmp_path, variable, staged_cube)
    assert path.parent == tmp_path / "observation_ESACCI-OC" / "mon" / var_name

    cube = data_source.get_cube(tmp_path, variable, download_missing_data=False)

    assert cube.var_name == var_name
    assert cube.units == variable.units
    assert cube.shape == staged_cube.shape
    np.testing.assert_allclose(cube.data, staged_cube.data)


@pytest.mark.parametrize("var_name", SUPPORTED_VARIABLES)
def test_get_cube_downloads_and_formats(
    data_source: ESACCIOC,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    var_name: str,
) -> None:
    variable = Variable(var_name, var_name, "mon")
    formatted_cube = get_sample_cube(var_name)
    calls = install_fake_cmorizer(
        monkeypatch,
        tmp_path,
        {_formatted_name(var_name): formatted_cube},
    )

    cube = data_source.get_cube(tmp_path / "data", variable)

    assert calls == [("download", "ESACCI-OC"), ("format", "ESACCI-OC")]
    assert cube.var_name == var_name
    np.testing.assert_allclose(cube.data, formatted_cube.data)
    # The formatted file is kept, so the next request needs no download
    data_dir = tmp_path / "data" / "observation_ESACCI-OC" / "mon" / var_name
    assert [p.name for p in data_dir.iterdir()] == [_formatted_name(var_name)]
    data_source.get_cube(tmp_path / "data", variable, download_missing_data=False)


def test_get_cube_downloads_disabled(data_source: ESACCIOC, tmp_path: Path) -> None:
    msg = (
        "Variable(id='chl') of observation_ESACCI-OC would need to be "
        "downloaded, but downloads are disabled"
    )
    with pytest.raises(DownloadError, match=re.escape(msg)):
        data_source.get_cube(
            tmp_path,
            Variable("chl", "chl", "mon"),
            download_missing_data=False,
        )
