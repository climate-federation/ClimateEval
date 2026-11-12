from __future__ import annotations

import re
from typing import TYPE_CHECKING

import numpy as np
import pytest

from climateeval import Variable
from climateeval.data import ESACCISST, DataSourceInformation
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
#: for (see ``esmvaltool/cmorizers/data/cmor_config/ESACCI-SST.yml``; the
#: daily ``Oday`` data it writes as well is not used).
SUPPORTED_VARIABLES = {"tos": "Omon"}


def _formatted_name(var_name: str) -> str:
    """Get the name the CMORizer gives the formatted file of a variable."""
    mip = SUPPORTED_VARIABLES[var_name]
    return f"OBS_ESACCI-SST_sat_3.0-L4-analysis_{mip}_{var_name}_197001-197202.nc"


@pytest.fixture
def data_source() -> ESACCISST:
    return ESACCISST()


def test_data_source(data_source: ESACCISST) -> None:
    assert data_source.name == "ESACCI-SST"
    assert data_source.id == "observation_ESACCI-SST"
    assert data_source.information == DataSourceInformation(
        name="ESACCI-SST",
        category="observation",
        institute="ESA",
        references=("https://doi.org/10.5285/62c0f97b1eac4e0197a674870afe1ee6",),
    )
    assert data_source._supported_var_names == tuple(SUPPORTED_VARIABLES)
    # The tier selects the directory the formatted files are taken from
    assert data_source._tier == ESMVALTOOL_DATASETS["ESACCI-SST"]["tier"]


@pytest.mark.parametrize("var_name", SUPPORTED_VARIABLES)
def test_supported_variable(data_source: ESACCISST, var_name: str) -> None:
    data_source._check_supported_variables(Variable(var_name, var_name, "mon"))


def test_unsupported_variable(
    data_source: ESACCISST,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls = install_fake_cmorizer(monkeypatch, tmp_path, {})
    msg = "observation_ESACCI-SST does not provide variable 'siconc'"
    with pytest.raises(NotImplementedError, match=msg):
        data_source.download(Variable("siconc", "siconc", "mon"), tmp_path / "data")

    assert calls == []


@pytest.mark.parametrize("var_name", SUPPORTED_VARIABLES)
def test_get_cube_from_staged_file(
    data_source: ESACCISST,
    tmp_path: Path,
    var_name: str,
) -> None:
    variable = Variable(var_name, var_name, "mon")
    staged_cube = get_sample_cube(var_name)
    path = stage(data_source, tmp_path, variable, staged_cube)
    assert path.parent == tmp_path / "observation_ESACCI-SST" / "mon" / var_name

    cube = data_source.get_cube(tmp_path, variable, download_missing_data=False)

    assert cube.var_name == var_name
    assert cube.units == variable.units
    assert cube.shape == staged_cube.shape
    np.testing.assert_allclose(cube.data, staged_cube.data)


@pytest.mark.parametrize("var_name", SUPPORTED_VARIABLES)
def test_get_cube_downloads_and_formats(
    data_source: ESACCISST,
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

    assert calls == [("download", "ESACCI-SST"), ("format", "ESACCI-SST")]
    assert cube.var_name == var_name
    np.testing.assert_allclose(cube.data, formatted_cube.data)
    # The formatted file is kept, so the next request needs no download
    data_dir = tmp_path / "data" / "observation_ESACCI-SST" / "mon" / var_name
    assert [p.name for p in data_dir.iterdir()] == [_formatted_name(var_name)]
    data_source.get_cube(tmp_path / "data", variable, download_missing_data=False)


@pytest.mark.xfail(
    strict=True,
    reason=(
        "The ESACCI-SST CMORizer writes 'tos' for Oday and Omon; both are "
        "stored in the directory of the requested frequency (no "
        "'_file_prefix_pattern'/'_supported_frequencies' as for ESACCI-SEAICE), "
        "so monthly 'tos' cannot be loaded after a download"
    ),
)
def test_get_cube_does_not_mix_daily_and_monthly_data(
    data_source: ESACCISST,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The CMORizer writes daily and monthly SST; only the latter is monthly."""
    monthly_cube = get_sample_cube("tos")
    daily_cube = get_sample_cube("tos")
    daily_cube.data = daily_cube.core_data() + 100.0
    daily_time = daily_cube.coord("time")
    daily_time.bounds = None
    daily_time.points = [3652.5, 3653.5, 3654.5]  # 1980-01-01 to 1980-01-03
    install_fake_cmorizer(
        monkeypatch,
        tmp_path,
        {
            _formatted_name("tos"): monthly_cube,
            "OBS_ESACCI-SST_sat_3.0-L4-analysis_Oday_tos_19800101-19800103.nc": (
                daily_cube
            ),
        },
    )

    cube = data_source.get_cube(tmp_path / "data", Variable("tos", "tos", "mon"))

    assert cube.shape == monthly_cube.shape
    np.testing.assert_allclose(cube.data, monthly_cube.data)


def test_get_cube_downloads_disabled(data_source: ESACCISST, tmp_path: Path) -> None:
    msg = (
        "Variable(id='tos') of observation_ESACCI-SST would need to be "
        "downloaded, but downloads are disabled"
    )
    with pytest.raises(DownloadError, match=re.escape(msg)):
        data_source.get_cube(
            tmp_path,
            Variable("tos", "tos", "mon"),
            download_missing_data=False,
        )
