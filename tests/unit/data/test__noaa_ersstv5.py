from __future__ import annotations

import re
from typing import TYPE_CHECKING

import numpy as np
import pytest

from climateeval import Variable
from climateeval.data import DataSourceInformation, NOAAERSSTv5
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
#: for (see ``esmvaltool/cmorizers/data/cmor_config/NOAA-ERSSTv5.yml``).
SUPPORTED_VARIABLES = {"tos": "Omon"}


def _formatted_name(var_name: str) -> str:
    """Get the name the CMORizer gives the formatted file of a variable."""
    mip = SUPPORTED_VARIABLES[var_name]
    return f"OBS6_NOAA-ERSSTv5_reanaly_v5_{mip}_{var_name}_197001-197202.nc"


@pytest.fixture
def data_source() -> NOAAERSSTv5:
    return NOAAERSSTv5()


def test_data_source(data_source: NOAAERSSTv5) -> None:
    assert data_source.name == "NOAA-ERSSTv5"
    assert data_source.id == "reanalysis_NOAA-ERSSTv5"
    assert data_source.information == DataSourceInformation(
        name="NOAA-ERSSTv5",
        category="reanalysis",
        institute="NOAA",
        references=("https://doi.org/10.1175/JCLI-D-16-0836.1",),
    )
    assert data_source._supported_var_names == tuple(SUPPORTED_VARIABLES)
    # The tier selects the directory the formatted files are taken from
    assert data_source._tier == ESMVALTOOL_DATASETS["NOAA-ERSSTv5"]["tier"]


@pytest.mark.parametrize("var_name", SUPPORTED_VARIABLES)
def test_supported_variable(data_source: NOAAERSSTv5, var_name: str) -> None:
    data_source._check_supported_variables(Variable(var_name, var_name, "mon"))


def test_unsupported_variable(
    data_source: NOAAERSSTv5,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls = install_fake_cmorizer(monkeypatch, tmp_path, {})
    msg = "reanalysis_NOAA-ERSSTv5 does not provide variable 'siconc'"
    with pytest.raises(NotImplementedError, match=msg):
        data_source.download(Variable("siconc", "siconc", "mon"), tmp_path / "data")

    assert calls == []


@pytest.mark.parametrize("var_name", SUPPORTED_VARIABLES)
def test_get_cube_from_staged_file(
    data_source: NOAAERSSTv5,
    tmp_path: Path,
    var_name: str,
) -> None:
    variable = Variable(var_name, var_name, "mon")
    staged_cube = get_sample_cube(var_name)
    path = stage(data_source, tmp_path, variable, staged_cube)
    assert path.parent == tmp_path / "reanalysis_NOAA-ERSSTv5" / "mon" / var_name

    cube = data_source.get_cube(tmp_path, variable, download_missing_data=False)

    assert cube.var_name == var_name
    assert cube.units == variable.units
    assert cube.shape == staged_cube.shape
    np.testing.assert_allclose(cube.data, staged_cube.data)


@pytest.mark.parametrize("var_name", SUPPORTED_VARIABLES)
def test_get_cube_downloads_and_formats(
    data_source: NOAAERSSTv5,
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

    assert calls == [("download", "NOAA-ERSSTv5"), ("format", "NOAA-ERSSTv5")]
    assert cube.var_name == var_name
    np.testing.assert_allclose(cube.data, formatted_cube.data)
    # The formatted file is kept, so the next request needs no download
    data_dir = tmp_path / "data" / "reanalysis_NOAA-ERSSTv5" / "mon" / var_name
    assert [p.name for p in data_dir.iterdir()] == [_formatted_name(var_name)]
    data_source.get_cube(tmp_path / "data", variable, download_missing_data=False)


def test_get_cube_downloads_disabled(data_source: NOAAERSSTv5, tmp_path: Path) -> None:
    msg = (
        "Variable(id='tos') of reanalysis_NOAA-ERSSTv5 would need to be "
        "downloaded, but downloads are disabled"
    )
    with pytest.raises(DownloadError, match=re.escape(msg)):
        data_source.get_cube(
            tmp_path,
            Variable("tos", "tos", "mon"),
            download_missing_data=False,
        )
