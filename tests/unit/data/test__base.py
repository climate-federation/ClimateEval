from __future__ import annotations

import re
from pathlib import Path
from typing import TYPE_CHECKING, Any

import iris
import numpy as np
import pytest
from iris.cube import CubeList

from climateeval import Variable
from climateeval.data import DataSource, _base
from climateeval.data._base import ComplexDataSource, _paths_within_timerange
from climateeval.data._utils import DataSourceInformation
from climateeval.exceptions import DownloadError
from tests.sample_data.create_sample_data_sources import get_simple_2d_cube

if TYPE_CHECKING:
    from iris.cube import Cube


class MockDataSource(DataSource):
    def download(self, _variable: Variable, _data_root_dir: Path | str) -> list[Path]:
        return []


@pytest.mark.parametrize(
    ("attribute", "exception_cls", "error_msg"),
    [
        (
            "information",
            TypeError,
            r"Child classes of 'DataSource' should define the class variable "
            r"'_information'",
        ),
        (
            "invalid_attribute",
            AttributeError,
            r"'MockDataSource' object has no attribute 'invalid_attribute'",
        ),
    ],
)
def test_data_source_attribute_access_fail(
    attribute: str,
    exception_cls: type[Exception],
    error_msg: str,
) -> None:
    data_source = MockDataSource()
    with pytest.raises(exception_cls, match=re.escape(error_msg)):
        getattr(data_source, attribute)


class StagedDataSource(DataSource):
    """A data source backed by a staged, time-split variable directory."""

    _information = DataSourceInformation(
        name="EC-Earth3",
        category="CMIP6",
        exp="historical-ssp245",
        variant="r1i1p1f1",
    )

    def download(self, _variable: Variable, _data_root_dir: Path | str) -> list[Path]:
        return []


#: One CMOR file per year, the layout the EC-Earth3 family stages `tos` in.
def _yearly_files(directory: Path, years: range) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    for year in years:
        name = f"tos_Omon_EC-Earth3_historical_r1i1p1f1_gn_{year}01-{year}12.nc"
        (directory / name).touch()


@pytest.mark.parametrize(
    ("timerange", "expected"),
    [
        ("20150101/20251231", [f"{y}01-{y}12" for y in range(2015, 2026)]),
        # A window no file covers is not narrowed at all: the caller must
        # still see the files it would have seen, so the "data does not cover
        # the requested range" error downstream is unchanged.
        ("21000101/21101231", [f"{y}01-{y}12" for y in range(2010, 2031)]),
        # No window at all
        ("*", [f"{y}01-{y}12" for y in range(2010, 2031)]),
    ],
)
def test_paths_within_timerange(
    tmp_path: Path,
    timerange: str,
    expected: list[str],
) -> None:
    _yearly_files(tmp_path, range(2010, 2031))
    paths = sorted(tmp_path.glob("*.nc"))
    kept = _paths_within_timerange(paths, timerange)
    assert sorted(p.stem.rsplit("_", 1)[-1] for p in kept) == sorted(expected)


def test_paths_within_timerange_keeps_a_file_without_a_date_token(
    tmp_path: Path,
) -> None:
    """An observational product need not follow the CMOR date convention."""
    _yearly_files(tmp_path, range(2010, 2031))
    (tmp_path / "HadISST_sst.nc").touch()
    kept = _paths_within_timerange(sorted(tmp_path.glob("*.nc")), "20150101/20151231")
    assert [p.name for p in kept] == [
        "HadISST_sst.nc",
        "tos_Omon_EC-Earth3_historical_r1i1p1f1_gn_201501-201512.nc",
    ]


def test_get_cube_only_loads_files_inside_the_timerange(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`get_cube` must not load 251 yearly files for an 11-year window."""
    data_source = StagedDataSource()
    _yearly_files(tmp_path / data_source.id / "mon" / "tos", range(1850, 2101))

    loaded: list[list[Path]] = []

    def record(paths: list[Path]) -> list[Path]:
        loaded.append(paths)
        return paths

    monkeypatch.setattr(_base, "load_cubes", record)
    monkeypatch.setattr(_base, "get_prepared_cube", lambda cubes, _variable: cubes)

    variable = Variable("tos", "tos", "mon", timerange="20150101/20251231")
    data_source.get_cube(tmp_path, variable, download_missing_data=False)

    (paths,) = loaded
    assert len(paths) == 11
    assert sorted(p.stem.rsplit("_", 1)[-1] for p in paths) == [
        f"{y}01-{y}12" for y in range(2015, 2026)
    ]


# ----------------------------------------------------------------------------
# `DataSource.get_cube`: cached files, derivation, downloads and their errors
# ----------------------------------------------------------------------------

#: Standard names the ESMValCore derivation of `lwcre` selects its input by.
STANDARD_NAMES = {
    "tas": "air_temperature",
    "rlut": "toa_outgoing_longwave_flux",
    "rlutcs": "toa_outgoing_longwave_flux_assuming_clear_sky",
}

#: Factor the sample data of a variable is scaled with (so that the cubes of
#: different variables can be told apart).
SCALES = {"tas": 1.0, "rlut": 1.0, "rlutcs": 3.0, "lwcre": 5.0}


def _sample_cube(var_name: str) -> Cube:
    cube = get_simple_2d_cube(
        var_name=var_name,
        standard_name=STANDARD_NAMES.get(var_name),
        units="K" if var_name == "tas" else "W m-2",
    )
    cube.data = cube.core_data() * SCALES[var_name]
    return cube


class DownloadingDataSource(DataSource):
    """A data source that "downloads" sample data into its data directory."""

    _information = DataSourceInformation(name="MOCK", category="observation")

    def __init__(
        self,
        *,
        available: tuple[str, ...] = (),
        failing: tuple[str, ...] = (),
    ) -> None:
        self.available = available
        self.failing = failing
        self.requested: list[str] = []

    def download(self, variable: Variable, data_root_dir: Path | str) -> list[Path]:
        self.requested.append(variable.var_name)
        if variable.var_name in self.failing:
            msg = f"server down for {variable.var_name}"
            raise OSError(msg)
        if variable.var_name not in self.available:
            return []
        return [_stage(self, Path(data_root_dir), variable.var_name)]


def _stage(data_source: DataSource, data_root_dir: Path, var_name: str) -> Path:
    """Save sample data of a variable where `get_cube` looks for it."""
    data_dir = data_source._get_data_dir(
        data_root_dir,
        Variable(var_name, var_name, "mon"),
    )
    data_dir.mkdir(parents=True, exist_ok=True)
    path = data_dir / f"{var_name}.nc"
    iris.save(_sample_cube(var_name), path)
    return path


def test_get_data_dir(tmp_path: Path) -> None:
    data_dir = DownloadingDataSource()._get_data_dir(
        tmp_path,
        Variable("my_tas", "tas", "mon"),
    )

    assert data_dir == tmp_path / "observation_MOCK" / "mon" / "tas"


def test_get_cube_loads_cached_files_without_downloading(tmp_path: Path) -> None:
    data_source = DownloadingDataSource(available=("tas",))
    _stage(data_source, tmp_path, "tas")

    cube = data_source.get_cube(tmp_path, Variable("tas", "tas", "mon"))

    assert cube.var_name == "tas"
    assert cube.units == "K"
    np.testing.assert_allclose(cube.data, _sample_cube("tas").data)
    assert data_source.requested == []


def test_get_cube_derives_from_cached_required_variables(tmp_path: Path) -> None:
    """`lwcre = rlutcs - rlut` is derived without downloading anything."""
    data_source = DownloadingDataSource(available=("lwcre", "rlut", "rlutcs"))
    _stage(data_source, tmp_path, "rlut")
    _stage(data_source, tmp_path, "rlutcs")

    cube = data_source.get_cube(tmp_path, Variable("lwcre", "lwcre", "mon"))

    assert cube.var_name == "lwcre"
    assert cube.units == "W m-2"
    np.testing.assert_allclose(cube.data, 2.0 * _sample_cube("rlut").data)
    assert data_source.requested == []


@pytest.mark.parametrize(
    ("var_name", "staged"),
    [
        ("tas", ()),
        ("lwcre", ()),
        # Only one of the two variables `lwcre` is derived from is available
        ("lwcre", ("rlut",)),
    ],
)
def test_get_cube_downloads_disabled(
    tmp_path: Path,
    var_name: str,
    staged: tuple[str, ...],
) -> None:
    data_source = DownloadingDataSource(available=("tas", "lwcre", "rlutcs"))
    for staged_var_name in staged:
        _stage(data_source, tmp_path, staged_var_name)

    msg = (
        f"Variable(id='{var_name}') of observation_MOCK would need to be "
        f"downloaded, but downloads are disabled"
    )
    with pytest.raises(DownloadError, match=re.escape(msg)):
        data_source.get_cube(
            tmp_path,
            Variable(var_name, var_name, "mon"),
            download_missing_data=False,
        )

    assert data_source.requested == []


def test_get_cube_downloads_missing_variable(tmp_path: Path) -> None:
    data_source = DownloadingDataSource(available=("tas",))

    cube = data_source.get_cube(tmp_path, Variable("tas", "tas", "mon"))

    assert cube.var_name == "tas"
    np.testing.assert_allclose(cube.data, _sample_cube("tas").data)
    assert data_source.requested == ["tas"]


def test_get_cube_download_of_regular_variable_fails(tmp_path: Path) -> None:
    data_source = DownloadingDataSource(failing=("tas",))

    msg = (
        "Downloading Variable(id='tas') of observation_MOCK failed: server down for tas"
    )
    with pytest.raises(DownloadError, match=re.escape(msg)) as exc_info:
        data_source.get_cube(tmp_path, Variable("tas", "tas", "mon"))

    assert isinstance(exc_info.value.__cause__, OSError)
    assert data_source.requested == ["tas"]


def test_get_cube_downloads_derived_variable_directly(tmp_path: Path) -> None:
    """A source that provides the derived variable itself is not derived."""
    data_source = DownloadingDataSource(available=("lwcre", "rlut", "rlutcs"))

    cube = data_source.get_cube(tmp_path, Variable("lwcre", "lwcre", "mon"))

    assert cube.var_name == "lwcre"
    np.testing.assert_allclose(cube.data, _sample_cube("lwcre").data)
    assert data_source.requested == ["lwcre"]


@pytest.mark.parametrize(
    ("available", "failing"),
    [
        # The source does not know the derived variable ...
        (("rlut", "rlutcs"), ("lwcre",)),
        # ... or finds no files for it
        (("rlut", "rlutcs"), ()),
    ],
)
def test_get_cube_falls_back_to_downloading_required_variables(
    tmp_path: Path,
    available: tuple[str, ...],
    failing: tuple[str, ...],
) -> None:
    data_source = DownloadingDataSource(available=available, failing=failing)
    # Already there, so only the other required variable is downloaded
    _stage(data_source, tmp_path, "rlut")

    cube = data_source.get_cube(tmp_path, Variable("lwcre", "lwcre", "mon"))

    assert cube.var_name == "lwcre"
    np.testing.assert_allclose(cube.data, 2.0 * _sample_cube("rlut").data)
    assert data_source.requested == ["lwcre", "rlutcs"]


def test_get_cube_download_of_required_variable_fails(tmp_path: Path) -> None:
    """The error of a required variable is not hidden (unlike the derived one's)."""
    data_source = DownloadingDataSource(
        available=("rlut",),
        failing=("lwcre", "rlutcs"),
    )

    with pytest.raises(OSError, match="server down for rlutcs"):
        data_source.get_cube(tmp_path, Variable("lwcre", "lwcre", "mon"))

    assert data_source.requested == ["lwcre", "rlut", "rlutcs"]


@pytest.mark.parametrize(
    ("facets", "expected"),
    [
        (
            {"short_name": "tas", "dataset": "ERA5", "mip": "Amon"},
            "tas_ERA5_Amon_19700116000000-19720219000000.nc",
        ),
        # The timerange is given by the data, not by the facet
        (
            {"dataset": "ERA5", "timerange": "1970/1972"},
            "ERA5_19700116000000-19720219000000.nc",
        ),
        # Concatenated experiments and facets with spaces
        (
            {"dataset": "MPI ESM", "exp": ["historical", "ssp245"], "version": 2},
            "MPI-ESM_historical-ssp245_2_19700116000000-19720219000000.nc",
        ),
    ],
)
def test_get_output_filename(facets: dict[str, Any], expected: str) -> None:
    filename = DownloadingDataSource()._get_output_filename(
        get_simple_2d_cube(var_name="tas"),
        **facets,
    )

    assert filename == expected


def test_get_output_filename_without_time() -> None:
    cube = get_simple_2d_cube(var_name="sftlf")[0]
    cube.remove_coord("time")

    filename = DownloadingDataSource()._get_output_filename(
        cube,
        short_name="sftlf",
        mip="fx",
    )

    assert filename == "sftlf_fx.nc"


def test_complex_data_source() -> None:
    information = DataSourceInformation(
        name="MPI ESM",
        category="CMIP6",
        exp="historical",
        variant="r1i1p1f1",
    )
    data = {
        "tas": CubeList([get_simple_2d_cube(var_name="tas")]),
        "pr": CubeList([get_simple_2d_cube(var_name="pr")]),
    }

    data_source = ComplexDataSource(data=data, information=information)

    assert data_source.id == "CMIP6_MPI-ESM_historical_r1i1p1f1"
    assert data_source.name == "MPI ESM"
    assert data_source.data_keys == ("tas", "pr")
    assert data_source.data is data
    # The data itself is not part of the (potentially huge) representation
    assert repr(data_source) == (
        "ComplexDataSource(id='CMIP6_MPI-ESM_historical_r1i1p1f1', "
        "data_keys=('tas', 'pr'))"
    )
