from __future__ import annotations

import tempfile
from pathlib import Path
from typing import Any, ClassVar

import pytest
from esmvalcore.config import CFG

import climateeval.data._merra2
from climateeval import Variable
from climateeval.data import MERRA2, DataSourceInformation
from climateeval.data._merra2 import VAR_TO_FILE


@pytest.fixture
def data_source() -> MERRA2:
    return MERRA2()


def test_data_source(data_source: MERRA2) -> None:
    assert data_source.name == "MERRA2"
    assert data_source.information == DataSourceInformation(
        name="MERRA2",
        category="reanalysis",
        institute="NASA GMAO",
        references=(
            "https://doi.org/10.5067/0JRLVL8YV2Y4",
            "https://doi.org/10.5067/AP1B0BA5PD2K",
        ),
    )


def test_supported_variables(data_source: MERRA2) -> None:
    assert data_source._supported_var_names == tuple(VAR_TO_FILE)
    assert data_source._tier == 3
    # Monthly surface flux and single-level collections of MERRA2
    assert set(VAR_TO_FILE.values()) == {"M2TMNXFLX.5.12.4", "M2TMNXSLV.5.12.4"}
    data_source._check_supported_variables(Variable("pr", "pr", "mon"))


class _FakeNASADownloader:
    """Record what would be downloaded from the NASA server."""

    instances: ClassVar[list[_FakeNASADownloader]] = []

    def __init__(self, **kwargs: Any) -> None:
        self.kwargs = kwargs
        self.output_dir = Path(CFG["output_dir"])
        self.folders: list[str] = []
        self.instances.append(self)

    def download_folder(self, server_path: str) -> None:
        self.folders.append(server_path)


@pytest.fixture
def fake_downloader(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> type[_FakeNASADownloader]:
    monkeypatch.setattr(_FakeNASADownloader, "instances", [])
    monkeypatch.setattr(
        climateeval.data._merra2,
        "NASADownloader",
        _FakeNASADownloader,
    )
    private_tempdir = tmp_path / "tmp"
    private_tempdir.mkdir()
    monkeypatch.setattr(tempfile, "tempdir", str(private_tempdir))
    return _FakeNASADownloader


@pytest.mark.parametrize(
    ("var_name", "collection"),
    [("pr", "M2TMNXFLX.5.12.4"), ("tas", "M2TMNXSLV.5.12.4")],
)
def test_download_only_requests_collection_of_variable(  # noqa: PLR0913
    data_source: MERRA2,
    fake_downloader: type[_FakeNASADownloader],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    var_name: str,
    collection: str,
) -> None:
    variable = Variable(var_name, var_name, "mon")
    formatted = tmp_path / "data" / f"{var_name}.nc"
    format_calls: list[tuple[Path, Variable, Path]] = []

    def fake_format(
        _self: MERRA2,
        data_root_dir: Path,
        variable: Variable,
        *,
        download_dir: Path,
    ) -> list[Path]:
        format_calls.append((data_root_dir, variable, download_dir))
        return [formatted]

    monkeypatch.setattr(MERRA2, "_esmvaltool_cmorizer_format", fake_format)

    paths = data_source.download(variable, str(tmp_path / "data"))

    assert paths == [formatted]

    (downloader,) = fake_downloader.instances
    download_dir = downloader.kwargs["original_data_dir"]
    assert download_dir.is_dir()
    assert download_dir.parent == tmp_path / "tmp"
    assert downloader.output_dir == download_dir
    assert downloader.kwargs["dataset"] == "MERRA2"
    assert downloader.kwargs["overwrite"] is False
    assert downloader.kwargs["dataset_info"]["tier"] == 3
    source = downloader.kwargs["dataset_info"]["source"]
    assert source == "https://goldsmr4.gesdisc.eosdis.nasa.gov/data/MERRA2_MONTHLY/"

    # One folder per year of 1980-2021, all of the variable's collection
    years = list(range(1980, 2022))
    assert len(downloader.folders) == len(years)
    for folder, year in zip(downloader.folders, years, strict=True):
        assert folder.startswith(source)
        assert folder.endswith(f"/{collection}/{year}/")

    # The downloaded raw data is what gets formatted
    assert format_calls == [(tmp_path / "data", variable, download_dir)]


def test_download_unsupported_variable(
    data_source: MERRA2,
    fake_downloader: type[_FakeNASADownloader],
    tmp_path: Path,
) -> None:
    msg = "reanalysis_MERRA2 does not provide variable 'ta'"
    with pytest.raises(NotImplementedError, match=msg):
        data_source.download(Variable("ta", "ta", "mon"), tmp_path)

    assert fake_downloader.instances == []
