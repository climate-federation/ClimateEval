from __future__ import annotations

import ftplib
import re
import tempfile
from pathlib import Path

import iris
import numpy as np
import pytest
from esmvaltool.cmorizers.data.downloaders.ftp import FTPDownloader
from iris.coords import DimCoord
from iris.cube import Cube

import climateeval.data._fluxcom
from climateeval import Variable
from climateeval.data import FLUXCOM, DataSourceInformation
from climateeval.data._fluxcom import FTP_TIMEOUT, _FLUXCOMDownloader
from climateeval.exceptions import DownloadError
from tests.sample_data.create_sample_data_sources import get_simple_2d_cube

#: Raw FLUXCOM grid of the tests: latitudes descending, longitudes in
#: [-180, 180] (as in the original file).
RAW_LATS = [67.5, 22.5, -22.5, -67.5]
RAW_LONS = [-150.0, -90.0, -30.0, 30.0, 90.0, 150.0]

#: Raw land fraction (%), one distinct value per cell.
RAW_LAND_FRACTION = np.arange(24, dtype=np.float32).reshape(4, 6) * 4.0


def _raw_land_fraction_cube() -> Cube:
    return Cube(
        RAW_LAND_FRACTION,
        long_name="landfraction",
        var_name="landfraction",
        units="%",
        dim_coords_and_dims=[
            (DimCoord(RAW_LATS, var_name="latitude", units="degree"), 0),
            (DimCoord(RAW_LONS, var_name="longitude", units="degree"), 1),
        ],
    )


class _FakeFTPDownloader(FTPDownloader):
    """Write a raw land fraction instead of downloading."""

    closed = False

    def connect(self) -> None:
        pass

    def close(self) -> None:
        type(self).closed = True

    def download_folder(
        self,
        server_path: str,
        sub_folder: str = "",
        filter_files: str | None = None,
    ) -> None:
        pass

    def download_file(self, server_path: str, sub_folder: str = "") -> None:  # noqa: ARG002
        Path(self.local_folder).mkdir(parents=True, exist_ok=True)
        iris.save(
            _raw_land_fraction_cube(),
            Path(self.local_folder) / Path(server_path).name,
        )


@pytest.fixture(autouse=True)
def _offline(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Fake the FTP server and skip the ESMValTool GPP formatter."""
    monkeypatch.setattr(
        climateeval.data._fluxcom,
        "_FLUXCOMDownloader",
        _FakeFTPDownloader,
    )
    monkeypatch.setattr(_FakeFTPDownloader, "closed", False)
    monkeypatch.setattr(
        FLUXCOM,
        "_esmvaltool_cmorizer_format",
        lambda *_args, **_kwargs: [],
    )
    private_tempdir = tmp_path / "tmp"
    private_tempdir.mkdir()
    monkeypatch.setattr(tempfile, "tempdir", str(private_tempdir))


def test_land_fraction_formatted_like_gpp(tmp_path: Path) -> None:
    (path,) = FLUXCOM().download(Variable("sftlf", "sftlf", "fx"), tmp_path / "data")

    cube = iris.load_cube(path)
    assert path.name == "OBS_FLUXCOM_reanaly_ANN-v1_fx_sftlf.nc"
    assert cube.var_name == "sftlf"
    assert cube.standard_name == "land_area_fraction"
    assert cube.units == "%"
    # Ascending latitudes and longitudes in [0, 360] (as the formatted GPP)
    np.testing.assert_allclose(cube.coord("latitude").points, sorted(RAW_LATS))
    np.testing.assert_allclose(
        cube.coord("longitude").points,
        [30.0, 90.0, 150.0, 210.0, 270.0, 330.0],
    )
    assert cube.coord("latitude").has_bounds()
    assert cube.coord("longitude").has_bounds()
    # The cell at 67.5N, 150W (raw row 0, column 0) moved with its coordinates
    assert cube.data[3, 3] == RAW_LAND_FRACTION[0, 0]
    assert cube.data[0, 0] == RAW_LAND_FRACTION[3, 3]


def test_connection_closed_after_download(tmp_path: Path) -> None:
    FLUXCOM().download(Variable("sftlf", "sftlf", "fx"), tmp_path / "data")

    assert _FakeFTPDownloader.closed


def test_connection_closed_after_failed_download(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def fail(*_args: object, **_kwargs: object) -> None:
        msg = "transfer failed"
        raise TimeoutError(msg)

    monkeypatch.setattr(_FakeFTPDownloader, "download_folder", fail)

    with pytest.raises(TimeoutError, match="transfer failed"):
        FLUXCOM().download(Variable("gpp", "gpp", "mon"), tmp_path / "data")

    assert _FakeFTPDownloader.closed
    # Nothing was formatted from the incomplete download
    assert not list((tmp_path / "data").rglob("*.nc"))


class _FakeFTP:
    """Record how the FTP connection is opened and closed."""

    instances: list[_FakeFTP] = []  # noqa: RUF012

    def __init__(self, server: str, timeout: float | None = None) -> None:
        self.server = server
        self.timeout = timeout
        self.logged_in = False
        self.closed = False
        self.instances.append(self)

    def login(self) -> None:
        self.logged_in = True

    def close(self) -> None:
        self.closed = True


def test_downloader_connects_with_timeout(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(_FakeFTP, "instances", [])
    monkeypatch.setattr(ftplib, "FTP", _FakeFTP)
    downloader = _FLUXCOMDownloader(
        original_data_dir=tmp_path,
        server="ftp.example.org",
        dataset="FLUXCOM",
        dataset_info={"tier": 3},
        overwrite=False,
    )

    downloader.close()  # no connection yet: nothing to close
    downloader.connect()
    (client,) = _FakeFTP.instances
    assert client.server == "ftp.example.org"
    assert client.timeout == FTP_TIMEOUT
    assert client.logged_in
    assert not client.closed

    downloader.close()
    assert client.closed


def test_data_source() -> None:
    data_source = FLUXCOM()

    assert data_source.name == "FLUXCOM"
    assert data_source.id == "observation_FLUXCOM"
    assert data_source.information == DataSourceInformation(
        name="FLUXCOM",
        category="observation",
        institute="MPI for Biogeochemistry",
        references=(
            "https://doi.org/10.5194/bg-17-1343-2020",
            "https://doi.org/10.1038/nature20780",
            "https://doi.org/10.5194/bg-13-4291-2016",
        ),
    )
    assert data_source._supported_var_names == ("gpp", "sftlf")
    assert data_source._tier == 3


def test_download_unsupported_variable(tmp_path: Path) -> None:
    msg = "observation_FLUXCOM does not provide variable 'tas'"
    with pytest.raises(NotImplementedError, match=msg):
        FLUXCOM().download(Variable("tas", "tas", "mon"), tmp_path / "data")

    assert not _FakeFTPDownloader.closed  # no connection was opened


@pytest.mark.parametrize(
    ("variable", "returns_gpp"),
    [
        (Variable("my_gpp", "gpp", "mon", timerange="1990/2000"), True),
        (Variable("sftlf", "sftlf", "fx"), False),
    ],
)
def test_download_formats_gpp_and_land_fraction(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    variable: Variable,
    returns_gpp: bool,
) -> None:
    """Both variables are formatted, whichever of the two is requested."""
    data_root_dir = tmp_path / "data"
    gpp_path = data_root_dir / "observation_FLUXCOM" / "mon" / "gpp" / "gpp.nc"
    formatted: list[tuple[Path, Variable, bool]] = []

    def fake_format(
        _self: FLUXCOM,
        root_dir: Path,
        gpp_variable: Variable,
        *,
        download_dir: Path,
    ) -> list[Path]:
        formatted.append((root_dir, gpp_variable, download_dir.is_dir()))
        return [gpp_path]

    monkeypatch.setattr(FLUXCOM, "_esmvaltool_cmorizer_format", fake_format)

    paths = FLUXCOM().download(variable, str(data_root_dir))

    land_fraction_path = (
        data_root_dir
        / "observation_FLUXCOM"
        / "fx"
        / "sftlf"
        / "OBS_FLUXCOM_reanaly_ANN-v1_fx_sftlf.nc"
    )
    assert land_fraction_path.is_file()
    # The GPP is formatted from the raw data while it still exists; as the
    # requested variable itself, or else as monthly `gpp`
    ((root_dir, gpp_variable, download_dir_existed),) = formatted
    assert root_dir == data_root_dir
    assert download_dir_existed
    assert gpp_variable.var_name == "gpp"
    assert gpp_variable.frequency == "mon"
    if returns_gpp:
        assert gpp_variable is variable
        assert paths == [gpp_path]
    else:
        assert paths == [land_fraction_path]


# ----------------------------------------------------------------------------
# `get_cube`: the land fraction is attached to the GPP
# ----------------------------------------------------------------------------

#: Land fraction (%) on the grid of the sample cubes (latitude x longitude).
LAND_FRACTION = np.array([[0.0, 20.0], [40.0, 60.0], [80.0, 100.0]], dtype=np.float32)


def _stage(data_root_dir: Path, variable: Variable, cube: Cube) -> None:
    data_dir = FLUXCOM()._get_data_dir(data_root_dir, variable)
    data_dir.mkdir(parents=True, exist_ok=True)
    iris.save(cube, data_dir / f"{variable.var_name}.nc")


def _stage_gpp(data_root_dir: Path) -> Cube:
    cube = get_simple_2d_cube(
        var_name="gpp",
        standard_name="gross_primary_productivity_of_biomass_expressed_as_carbon",
        units="kg m-2 s-1",
    )
    _stage(data_root_dir, Variable("gpp", "gpp", "mon"), cube)
    return cube


def _stage_land_fraction(data_root_dir: Path, data: np.ndarray) -> None:
    cube = get_simple_2d_cube(
        var_name="sftlf",
        standard_name="land_area_fraction",
        long_name="Percentage of the Grid Cell Occupied by Land",
        units="%",
    )[0, : data.shape[0], : data.shape[1]]
    cube.remove_coord("time")
    cube.data = data
    _stage(data_root_dir, Variable("sftlf", "sftlf", "fx"), cube)


def test_get_cube_gpp_has_land_fraction(tmp_path: Path) -> None:
    gpp = _stage_gpp(tmp_path)
    _stage_land_fraction(tmp_path, LAND_FRACTION)

    cube = FLUXCOM().get_cube(
        tmp_path,
        Variable("gpp", "gpp", "mon"),
        download_missing_data=False,
    )

    assert cube.var_name == "gpp"
    assert cube.units == "kg m-2 s-1"
    np.testing.assert_allclose(cube.data, gpp.data)
    (land_fraction,) = cube.ancillary_variables()
    assert land_fraction.standard_name == "land_area_fraction"
    assert land_fraction.long_name == "Percentage of the Grid Cell Occupied by Land"
    assert land_fraction.var_name == "sftlf"
    assert land_fraction.units == "%"
    # It varies with latitude and longitude, but not with time
    assert cube.ancillary_variable_dims(land_fraction) == (1, 2)
    np.testing.assert_allclose(land_fraction.data, LAND_FRACTION)


def test_get_cube_gpp_region_also_applied_to_land_fraction(tmp_path: Path) -> None:
    gpp = _stage_gpp(tmp_path)
    _stage_land_fraction(tmp_path, LAND_FRACTION)
    variable = Variable("gpp", "gpp", "mon", min_lat=-10.0, max_lat=40.0)

    cube = FLUXCOM().get_cube(tmp_path, variable, download_missing_data=False)

    np.testing.assert_allclose(cube.coord("latitude").points, [0.0, 30.0])
    np.testing.assert_allclose(cube.data, gpp.data[:, 1:, :])
    (land_fraction,) = cube.ancillary_variables()
    np.testing.assert_allclose(land_fraction.data, LAND_FRACTION[1:, :])


def test_get_cube_land_fraction_returned_unchanged(tmp_path: Path) -> None:
    _stage_land_fraction(tmp_path, LAND_FRACTION)

    cube = FLUXCOM().get_cube(
        tmp_path,
        Variable("sftlf", "sftlf", "fx"),
        download_missing_data=False,
    )

    assert cube.var_name == "sftlf"
    assert cube.units == "%"
    assert cube.shape == (3, 2)
    assert cube.ancillary_variables() == []
    np.testing.assert_allclose(cube.data, LAND_FRACTION)


def test_get_cube_land_fraction_on_other_grid(tmp_path: Path) -> None:
    _stage_gpp(tmp_path)
    _stage_land_fraction(tmp_path, LAND_FRACTION[:2])

    msg = (
        r"Land fraction of observation_FLUXCOM \(shape \(2, 2\)\) does not match "
        r"the grid of .*\(time: 3; latitude: 3; longitude: 2\)"
    )
    with pytest.raises(ValueError, match=msg):
        FLUXCOM().get_cube(
            tmp_path,
            Variable("gpp", "gpp", "mon"),
            download_missing_data=False,
        )


def test_get_cube_gpp_without_land_fraction(tmp_path: Path) -> None:
    """Without downloads, a missing land fraction is an error, not a silent gap."""
    _stage_gpp(tmp_path)

    msg = (
        "Variable(id='sftlf') of observation_FLUXCOM would need to be "
        "downloaded, but downloads are disabled"
    )
    with pytest.raises(DownloadError, match=re.escape(msg)):
        FLUXCOM().get_cube(
            tmp_path,
            Variable("gpp", "gpp", "mon"),
            download_missing_data=False,
        )
