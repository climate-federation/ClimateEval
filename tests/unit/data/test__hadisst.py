from __future__ import annotations

import re
from typing import TYPE_CHECKING

import numpy as np
import pytest

from climateeval import Variable
from climateeval.data import DataSourceInformation, HadISST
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
#: for (see ``esmvaltool/cmorizers/data/formatters/datasets/hadisst.ncl``).
SUPPORTED_VARIABLES = {"tos": "Omon", "siconc": "OImon"}

#: Variable names of the CMORizer: the sea-ice concentration is written with
#: its CMIP5 name ``sic`` (to the file and into its name).
CMORIZER_VAR_NAMES = {"tos": "tos", "siconc": "sic"}


def _formatted_name(var_name: str) -> str:
    """Get the name the CMORizer gives the formatted file of a variable."""
    mip = SUPPORTED_VARIABLES[var_name]
    cmorizer_var_name = CMORIZER_VAR_NAMES[var_name]
    return f"OBS_HadISST_reanaly_1_{mip}_{cmorizer_var_name}_197001-197202.nc"


@pytest.fixture
def data_source() -> HadISST:
    return HadISST()


def test_data_source(data_source: HadISST) -> None:
    assert data_source.name == "HadISST"
    assert data_source.id == "reanalysis_HadISST"
    assert data_source.information == DataSourceInformation(
        name="HadISST",
        category="reanalysis",
        institute="Met Office Hadley Centre",
        references=("https://doi.org/10.1029/2002JD002670",),
    )
    assert data_source._supported_var_names == tuple(SUPPORTED_VARIABLES)
    # The tier selects the directory the formatted files are taken from
    assert data_source._tier == ESMVALTOOL_DATASETS["HadISST"]["tier"]


@pytest.mark.parametrize("var_name", SUPPORTED_VARIABLES)
def test_supported_variable(data_source: HadISST, var_name: str) -> None:
    data_source._check_supported_variables(Variable(var_name, var_name, "mon"))


def test_unsupported_variable(
    data_source: HadISST,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls = install_fake_cmorizer(monkeypatch, tmp_path, {})
    msg = "reanalysis_HadISST does not provide variable 'tas'"
    with pytest.raises(NotImplementedError, match=msg):
        data_source.download(Variable("tas", "tas", "mon"), tmp_path / "data")

    assert calls == []


@pytest.mark.parametrize("var_name", SUPPORTED_VARIABLES)
def test_get_cube_from_staged_file(
    data_source: HadISST,
    tmp_path: Path,
    var_name: str,
) -> None:
    variable = Variable(var_name, var_name, "mon")
    staged_cube = get_sample_cube(var_name)
    path = stage(data_source, tmp_path, variable, staged_cube)
    assert path.parent == tmp_path / "reanalysis_HadISST" / "mon" / var_name

    cube = data_source.get_cube(tmp_path, variable, download_missing_data=False)

    assert cube.var_name == var_name
    assert cube.units == variable.units
    assert cube.shape == staged_cube.shape
    np.testing.assert_allclose(cube.data, staged_cube.data)


@pytest.mark.parametrize(
    "var_name",
    [
        "tos",
        pytest.param(
            "siconc",
            marks=pytest.mark.xfail(
                strict=True,
                reason=(
                    "The HadISST CMORizer writes the sea-ice concentration as "
                    "'sic', which is neither stored as nor renamed to 'siconc', "
                    "so 'siconc' of HadISST cannot be downloaded"
                ),
            ),
        ),
    ],
)
def test_get_cube_downloads_and_formats(
    data_source: HadISST,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    var_name: str,
) -> None:
    variable = Variable(var_name, var_name, "mon")
    formatted_cube = get_sample_cube(
        var_name,
        file_var_name=CMORIZER_VAR_NAMES[var_name],
    )
    calls = install_fake_cmorizer(
        monkeypatch,
        tmp_path,
        {_formatted_name(var_name): formatted_cube},
    )

    cube = data_source.get_cube(tmp_path / "data", variable)

    assert calls == [("download", "HadISST"), ("format", "HadISST")]
    assert cube.var_name == var_name
    np.testing.assert_allclose(cube.data, formatted_cube.data)
    # The formatted file is kept, so the next request needs no download
    data_dir = tmp_path / "data" / "reanalysis_HadISST" / "mon" / var_name
    assert [p.name for p in data_dir.iterdir()] == [_formatted_name(var_name)]
    data_source.get_cube(tmp_path / "data", variable, download_missing_data=False)


def test_get_cube_downloads_disabled(data_source: HadISST, tmp_path: Path) -> None:
    msg = (
        "Variable(id='tos') of reanalysis_HadISST would need to be "
        "downloaded, but downloads are disabled"
    )
    with pytest.raises(DownloadError, match=re.escape(msg)):
        data_source.get_cube(
            tmp_path,
            Variable("tos", "tos", "mon"),
            download_missing_data=False,
        )
