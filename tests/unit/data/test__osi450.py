from __future__ import annotations

import re
from typing import TYPE_CHECKING

import numpy as np
import pytest

from climateeval import Variable
from climateeval.data import OSI450NH, OSI450SH, DataSourceInformation
from climateeval.exceptions import DownloadError
from tests.unit.data._cmorizer import (
    ESMVALTOOL_DATASETS,
    get_sample_cube,
    install_fake_cmorizer,
    stage,
)

if TYPE_CHECKING:
    from pathlib import Path

    from climateeval.data._osi450 import _OSI450

SICONC = Variable("siconc", "siconc", "mon")


@pytest.fixture(params=[OSI450NH, OSI450SH])
def data_source(request: pytest.FixtureRequest) -> _OSI450:
    return request.param()


@pytest.mark.parametrize(
    ("data_source_cls", "name"),
    [(OSI450NH, "OSI-450-nh"), (OSI450SH, "OSI-450-sh")],
)
def test_data_source(data_source_cls: type[_OSI450], name: str) -> None:
    data_source = data_source_cls()

    assert data_source.name == name
    assert data_source.id == f"reanalysis_{name}"
    assert data_source.information == DataSourceInformation(
        name=name,
        category="reanalysis",
        institute="EUMETSAT OSI SAF",
        references=("http://osisaf.met.no/p/ice/",),
    )
    assert data_source._supported_var_names == ("siconc",)
    assert data_source._raw_var_name == "sic"
    # The tier selects the directory the formatted files are taken from
    assert data_source._tier == ESMVALTOOL_DATASETS[name]["tier"]


def test_hemispheres_use_separate_data_dirs(tmp_path: Path) -> None:
    nh_dir = OSI450NH()._get_data_dir(tmp_path, SICONC)
    sh_dir = OSI450SH()._get_data_dir(tmp_path, SICONC)

    assert nh_dir == tmp_path / "reanalysis_OSI-450-nh" / "mon" / "siconc"
    assert sh_dir == tmp_path / "reanalysis_OSI-450-sh" / "mon" / "siconc"


def test_supported_variable(data_source: _OSI450) -> None:
    data_source._check_supported_variables(SICONC)


def test_unsupported_variable(
    data_source: _OSI450,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls = install_fake_cmorizer(monkeypatch, tmp_path, {})
    msg = f"{data_source.id} does not provide variable 'tos'"
    with pytest.raises(NotImplementedError, match=msg):
        data_source.download(Variable("tos", "tos", "mon"), tmp_path / "data")

    assert calls == []


def test_get_cube_renames_legacy_variable(data_source: _OSI450, tmp_path: Path) -> None:
    """The CMORized files hold ``sic`` (CMIP5), which is ``siconc`` in CMIP6."""
    staged_cube = get_sample_cube("siconc", file_var_name="sic")
    staged_cube.standard_name = None
    stage(data_source, tmp_path, SICONC, staged_cube)

    cube = data_source.get_cube(tmp_path, SICONC, download_missing_data=False)

    assert cube.var_name == "siconc"
    assert cube.standard_name == "sea_ice_area_fraction"
    assert cube.units == "%"
    np.testing.assert_allclose(cube.data, staged_cube.data)


def test_get_cube_keeps_cmip6_variable(data_source: _OSI450, tmp_path: Path) -> None:
    """Files that already hold ``siconc`` are loaded as they are."""
    staged_cube = get_sample_cube("siconc")
    stage(data_source, tmp_path, SICONC, staged_cube)

    cube = data_source.get_cube(tmp_path, SICONC, download_missing_data=False)

    assert cube.var_name == "siconc"
    assert cube.standard_name == "sea_ice_area_fraction"
    np.testing.assert_allclose(cube.data, staged_cube.data)


def test_get_cube_only_renames_the_concentration(
    data_source: _OSI450,
    tmp_path: Path,
) -> None:
    """Other variables staged next to the concentration are left alone."""
    staged_cube = get_sample_cube("siconc", file_var_name="sic")
    other_cube = get_sample_cube("tos")
    other_cube.data = other_cube.core_data() + 100.0
    stage(data_source, tmp_path, SICONC, staged_cube, "sic.nc")
    stage(data_source, tmp_path, SICONC, other_cube, "tos.nc")

    cube = data_source.get_cube(tmp_path, SICONC, download_missing_data=False)

    assert cube.var_name == "siconc"
    np.testing.assert_allclose(cube.data, staged_cube.data)


def test_get_cube_applies_region(data_source: _OSI450, tmp_path: Path) -> None:
    staged_cube = get_sample_cube("siconc", file_var_name="sic")
    stage(data_source, tmp_path, SICONC, staged_cube)
    variable = Variable("siconc", "siconc", "mon", min_lat=10.0)

    cube = data_source.get_cube(tmp_path, variable, download_missing_data=False)

    np.testing.assert_allclose(cube.coord("latitude").points, [30.0])
    np.testing.assert_allclose(cube.data, staged_cube.data[:, 2:, :])


def test_get_cube_downloads_disabled(data_source: _OSI450, tmp_path: Path) -> None:
    msg = (
        f"Variable(id='siconc') of {data_source.id} would need to be "
        f"downloaded, but downloads are disabled"
    )
    with pytest.raises(DownloadError, match=re.escape(msg)):
        data_source.get_cube(tmp_path, SICONC, download_missing_data=False)


@pytest.mark.xfail(
    strict=True,
    reason=(
        "The OSI-450 CMORizer names its files '..._OImon_sic_...'; "
        "'_esmvaltool_cmorizer_format' takes the variable from the file name, "
        "so nothing is stored for 'siconc' and the download yields no data"
    ),
)
def test_get_cube_downloads_and_formats(
    data_source: _OSI450,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    formatted_cube = get_sample_cube("siconc", file_var_name="sic")
    filename = f"OBS_{data_source.name}_reanaly_v3_OImon_sic_197001-197202.nc"
    calls = install_fake_cmorizer(monkeypatch, tmp_path, {filename: formatted_cube})

    cube = data_source.get_cube(tmp_path / "data", SICONC)

    assert calls == [("download", data_source.name), ("format", data_source.name)]
    assert cube.var_name == "siconc"
    np.testing.assert_allclose(cube.data, formatted_cube.data)
