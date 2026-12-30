from __future__ import annotations

import contextlib
import re
from copy import deepcopy
from pathlib import Path
from typing import TYPE_CHECKING, Any, ClassVar

import intake_esgf
import numpy as np
import pytest
from esmvalcore.config import CFG
from iris.coords import AncillaryVariable
from loguru import logger

import climateeval.data._esmvaltool_intake
from climateeval import Variable
from climateeval.data import (
    CMIP6DataSourceGenerator,
    DataSourceInformation,
    ESMValToolIntakeDataSource,
)
from climateeval.data._esmvaltool_intake import (
    ESMValToolIntakeDataSourceGenerator,
    _get_esmvaltool_intake_data_sources,
    _setup_esmvaltool_intake_data_source,
    filter_intake_data_sources,
)
from climateeval.exceptions import DownloadError
from tests.sample_data.create_sample_data_sources import get_simple_2d_cube

if TYPE_CHECKING:
    from collections.abc import Generator, Iterator

    from iris.cube import Cube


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
            "esmvaltool_dataset_facets",
            TypeError,
            r"Child classes of 'ESMValToolIntakeDataSource' should define the class "
            r"variable 'esmvaltool_dataset_facets'",
        ),
        (
            "invalid_attribute",
            AttributeError,
            r"'ESMValToolIntakeDataSource' object has no attribute 'invalid_attribute'",
        ),
    ],
)
def test_data_source_attribute_access_fail(
    attribute: str,
    exception_cls: type[Exception],
    error_msg: str,
) -> None:
    data_source = ESMValToolIntakeDataSource()
    with pytest.raises(exception_cls, match=re.escape(error_msg)):
        getattr(data_source, attribute)


@pytest.mark.parametrize(
    ("attribute", "exception_cls", "error_msg"),
    [
        (
            "esmvaltool_dataset_facets",
            TypeError,
            r"Child classes of 'ESMValToolIntakeDataSourceGenerator' should define "
            r"the class variable 'esmvaltool_dataset_facets'",
        ),
        (
            "invalid_attribute",
            AttributeError,
            r"'CMIP6DataSourceGenerator' object has no attribute "
            r"'invalid_attribute'",
        ),
    ],
)
def test_data_source_generator_attribute_access_fail(
    attribute: str,
    exception_cls: type[Exception],
    error_msg: str,
) -> None:
    data_source = CMIP6DataSourceGenerator()
    with pytest.raises(exception_cls, match=re.escape(error_msg)):
        getattr(data_source, attribute)


@pytest.fixture
def generators() -> tuple[Generator[ESMValToolIntakeDataSource], ...]:
    data_source_facets_1 = [
        {"dataset": "A", "exp": "pi", "short_name": "tas"},
        {"dataset": "A", "exp": "hist", "short_name": "pr"},
        {"dataset": "B", "exp": "hist", "short_name": "pr", "mip": "Amon"},
        {"dataset": "C", "exp": "hist", "short_name": "pr", "mip": "Amon"},
    ]
    data_source_facets_2 = [
        {"dataset": "B", "exp": "pi", "short_name": "tas"},
        {"dataset": "D", "exp": "hist", "mip": "Amon"},
        {"dataset": "D", "exp": "pi", "short_name": "pr", "mip": "Amon"},
        {"dataset": "D", "exp": "hist", "short_name": "tas", "mip": "Amon"},
        {"dataset": "E", "mip": "Lmon"},
        {"dataset": "F"},
    ]
    generator_1 = (
        type("CLS", (ESMValToolIntakeDataSource,), {"esmvaltool_dataset_facets": f})()
        for f in data_source_facets_1
    )
    generator_2 = (
        type("CLS", (ESMValToolIntakeDataSource,), {"esmvaltool_dataset_facets": f})()
        for f in data_source_facets_2
    )
    return (generator_1, generator_2)


@pytest.mark.parametrize(
    ("group_by", "required_facets", "filtered_facets"),
    [
        (
            "mip",
            (),
            {
                "Amon": [
                    {"dataset": "B", "exp": "hist", "short_name": "pr", "mip": "Amon"},
                    {"dataset": "C", "exp": "hist", "short_name": "pr", "mip": "Amon"},
                    {"dataset": "D", "exp": "hist", "mip": "Amon"},
                    {"dataset": "D", "exp": "pi", "short_name": "pr", "mip": "Amon"},
                    {"dataset": "D", "exp": "hist", "short_name": "tas", "mip": "Amon"},
                ],
                "Lmon": [
                    {"dataset": "E", "mip": "Lmon"},
                ],
            },
        ),
        (
            "dataset",
            (
                {"exp": "pi", "short_name": "tas"},
                {"exp": "hist", "short_name": "pr"},
            ),
            {
                "A": [
                    {"dataset": "A", "exp": "pi", "short_name": "tas"},
                    {"dataset": "A", "exp": "hist", "short_name": "pr"},
                ],
                "B": [
                    {"dataset": "B", "exp": "pi", "short_name": "tas"},
                    {"dataset": "B", "exp": "hist", "short_name": "pr", "mip": "Amon"},
                ],
            },
        ),
        (
            "dataset",
            (
                {"short_name": "pr"},
                {"exp": "hist"},
            ),
            {
                "A": [
                    {"dataset": "A", "exp": "pi", "short_name": "tas"},
                    {"dataset": "A", "exp": "hist", "short_name": "pr"},
                ],
                "B": [
                    {"dataset": "B", "exp": "pi", "short_name": "tas"},
                    {"dataset": "B", "exp": "hist", "short_name": "pr", "mip": "Amon"},
                ],
                "C": [
                    {"dataset": "C", "exp": "hist", "short_name": "pr", "mip": "Amon"},
                ],
                "D": [
                    {"dataset": "D", "exp": "hist", "mip": "Amon"},
                    {"dataset": "D", "exp": "pi", "short_name": "pr", "mip": "Amon"},
                    {"dataset": "D", "exp": "hist", "short_name": "tas", "mip": "Amon"},
                ],
            },
        ),
        (
            "short_name",
            ({"exp": "hist"},),
            {
                "tas": [
                    {"dataset": "A", "exp": "pi", "short_name": "tas"},
                    {"dataset": "B", "exp": "pi", "short_name": "tas"},
                    {"dataset": "D", "exp": "hist", "short_name": "tas", "mip": "Amon"},
                ],
                "pr": [
                    {"dataset": "A", "exp": "hist", "short_name": "pr"},
                    {"dataset": "B", "exp": "hist", "short_name": "pr", "mip": "Amon"},
                    {"dataset": "C", "exp": "hist", "short_name": "pr", "mip": "Amon"},
                    {"dataset": "D", "exp": "pi", "short_name": "pr", "mip": "Amon"},
                ],
            },
        ),
        (
            "exp",
            (
                {"dataset": "A", "short_name": "pr"},
                {"dataset": "B", "short_name": "pr", "mip": "Amon"},
                {"dataset": "C", "short_name": "pr", "mip": "Amon"},
            ),
            {
                "hist": [
                    {"dataset": "A", "exp": "hist", "short_name": "pr"},
                    {"dataset": "B", "exp": "hist", "short_name": "pr", "mip": "Amon"},
                    {"dataset": "C", "exp": "hist", "short_name": "pr", "mip": "Amon"},
                    {"dataset": "D", "exp": "hist", "mip": "Amon"},
                    {"dataset": "D", "exp": "hist", "short_name": "tas", "mip": "Amon"},
                ],
            },
        ),
    ],
)
def test_filter_intake_data_sources(
    group_by: str,
    required_facets: tuple[dict[str, str]],
    filtered_facets: dict[str, list[dict[str, str]]],
    generators: tuple[Generator[ESMValToolIntakeDataSource], ...],
) -> None:
    filtered_data_sources = filter_intake_data_sources(
        *generators,
        group_by=group_by,
        required_facets=required_facets,
    )

    assert len(filtered_data_sources) == len(filtered_facets)
    for group, data_sources in filtered_data_sources.items():
        assert group in filtered_facets
        actual_facets = {
            frozenset(f.esmvaltool_dataset_facets.items()) for f in data_sources
        }
        expected_facets = {frozenset(f.items()) for f in filtered_facets[group]}
        assert actual_facets == expected_facets


class _FakeDataset:
    """Record supplementaries instead of searching and loading data."""

    instances: ClassVar[list[_FakeDataset]] = []

    #: Supplementary variables "found" for the dataset.
    found_supplementaries: ClassVar[tuple[str, ...]] = ("sftlf", "areacella")

    def __init__(self, **facets: Any) -> None:
        self.facets = facets
        self.supplementaries: list[dict[str, Any]] = []
        self.instances.append(self)

    def add_supplementary(self, **facets: Any) -> None:
        self.supplementaries.append(facets)

    def from_files(self) -> Iterator[_FakeDataset]:
        yield self

    def load(self) -> Cube:
        cube = get_simple_2d_cube(var_name=self.facets["short_name"], units="1")
        if "sftlf" in self.found_supplementaries:
            cube.add_ancillary_variable(
                AncillaryVariable(
                    np.full(cube.shape[1:], 100.0),
                    standard_name="land_area_fraction",
                    var_name="sftlf",
                    units="%",
                ),
                (1, 2),
            )
        return cube


class _CESM2(ESMValToolIntakeDataSource):
    _information = DataSourceInformation(
        name="CESM2",
        category="CMIP6",
        institute="NCAR",
    )
    esmvaltool_dataset_facets: ClassVar[dict[str, Any]] = {
        "project": "CMIP6",
        "exp": "historical",
        "ensemble": "r1i1p1f1",
        "grid": "gn",
    }


@pytest.fixture
def fake_dataset(monkeypatch: pytest.MonkeyPatch) -> type[_FakeDataset]:
    monkeypatch.setattr(_FakeDataset, "instances", [])
    monkeypatch.setattr(climateeval.data._esmvaltool_intake, "Dataset", _FakeDataset)
    monkeypatch.setattr(
        climateeval.data._esmvaltool_intake,
        "_setup_esmvaltool_intake_data_source",
        lambda _cache_dir: contextlib.nullcontext(),
    )
    return _FakeDataset


@pytest.mark.parametrize(
    ("var_name", "supplementaries"),
    [("gpp", ["sftlf", "areacella"]), ("tas", [])],
)
def test_download_land_supplementaries(
    tmp_path: Path,
    fake_dataset: type[_FakeDataset],
    var_name: str,
    supplementaries: list[str],
) -> None:
    (path,) = _CESM2().download(Variable(var_name, var_name, "mon"), tmp_path)

    (dataset,) = fake_dataset.instances
    assert [s["short_name"] for s in dataset.supplementaries] == supplementaries
    for supplementary in dataset.supplementaries:
        assert supplementary["mip"] == "fx"
        assert supplementary["exp"] == supplementary["ensemble"] == "*"
    assert path.exists()


def test_download_land_variable_without_land_fraction_not_stored(
    tmp_path: Path,
    fake_dataset: type[_FakeDataset],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(fake_dataset, "found_supplementaries", ("areacella",))

    with pytest.raises(DownloadError, match=r"No land fraction \(sftlf\)"):
        _CESM2().download(Variable("gpp", "gpp", "mon"), tmp_path)

    # Nothing is cached, so a later run searches for the land fraction again
    assert not list(tmp_path.rglob("*.nc"))


def test_download_non_land_variable_needs_no_land_fraction(
    tmp_path: Path,
    fake_dataset: type[_FakeDataset],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(fake_dataset, "found_supplementaries", ())

    (path,) = _CESM2().download(Variable("tas", "tas", "mon"), tmp_path)

    assert path.exists()


# ----------------------------------------------------------------------------
# Intake-ESGF configuration used for downloads
# ----------------------------------------------------------------------------


def test_get_esmvaltool_intake_data_sources() -> None:
    data_sources = _get_esmvaltool_intake_data_sources()

    assert set(data_sources) == {"CMIP6", "CMIP5", "CMIP3", "obs4MIPs"}
    for data_source_config in data_sources.values():
        for data_source in data_source_config["data"].values():
            assert data_source["type"] == (
                "esmvalcore.io.intake_esgf.IntakeESGFDataSource"
            )
    # The facets ClimateEval reads from the discovered data sets are mapped
    cmip6_facets = data_sources["CMIP6"]["data"]["intake-esgf"]["facets"]
    assert cmip6_facets["dataset"] == "source_id"
    assert cmip6_facets["exp"] == "experiment_id"
    assert cmip6_facets["ensemble"] == "member_id"
    assert cmip6_facets["institute"] == "institution_id"
    assert cmip6_facets["short_name"] == "variable_id"
    assert cmip6_facets["mip"] == "table_id"


def test_setup_esmvaltool_intake_data_source(tmp_path: Path) -> None:
    """Downloads only use Intake-ESGF and the given cache, and only temporarily."""
    cache_dir = tmp_path / "cache"
    expected = _get_esmvaltool_intake_data_sources()
    projects_before = deepcopy(dict(CFG["projects"]))
    local_cache_before = list(intake_esgf.conf["local_cache"])
    esg_dataroot_before = list(intake_esgf.conf["esg_dataroot"])

    with _setup_esmvaltool_intake_data_source(cache_dir):
        assert intake_esgf.conf["local_cache"] == [cache_dir]
        assert intake_esgf.conf["esg_dataroot"] == []
        assert all(intake_esgf.conf["globus_indices"].values())
        assert all(intake_esgf.conf["solr_indices"].values())
        for project, data_source_config in expected.items():
            assert CFG["projects"][project]["data"] == data_source_config["data"]

    assert dict(CFG["projects"]) == projects_before
    assert intake_esgf.conf["local_cache"] == local_cache_before
    assert intake_esgf.conf["esg_dataroot"] == esg_dataroot_before


# ----------------------------------------------------------------------------
# Generator: discovery of local data sets
# ----------------------------------------------------------------------------


class _DiscoveringDataset:
    """Discover data sets only if the configured output directory is right.

    This stands in for a search that needs the data sources of the user
    configuration: it fails with any other configuration.

    """

    instances: ClassVar[list[_DiscoveringDataset]] = []

    #: Output directory of the configuration the search works with (`None`:
    #: it never works).
    working_output_dir: ClassVar[Path | None] = None

    found: ClassVar[tuple[dict[str, Any], ...]] = (
        {
            "dataset": "CESM2",
            "project": "CMIP6",
            "institute": "NCAR",
            "exp": "historical",
            "ensemble": "r1i1p1f1",
        },
        {
            "dataset": "MPI-ESM1-2-LR",
            "project": "CMIP6",
            "institute": ["MPI-M", "AWI"],
            "exp": ["historical", "ssp245"],
            "ensemble": "r2i1p1f1",
        },
    )

    def __init__(self, **facets: Any) -> None:
        self.facets = facets
        self.searched_with: list[Path] = []
        self.instances.append(self)

    def from_files(self) -> Iterator[_DiscoveringDataset]:
        output_dir = Path(CFG["output_dir"])
        self.searched_with.append(output_dir)
        if output_dir != self.working_output_dir:
            msg = f"no data sources configured ({output_dir.name})"
            raise RuntimeError(msg)
        for found_facets in self.found:
            yield type(self)(**{**self.facets, **found_facets})


class _Generator(ESMValToolIntakeDataSourceGenerator):
    esmvaltool_dataset_facets: ClassVar[dict[str, Any]] = {
        "project": "CMIP6",
        "exp": "historical",
        "dataset": "*",
    }

    def _get_references(self, **facets: Any) -> tuple[str, ...]:
        return (f"https://example.org/{facets['dataset']}",)


@pytest.fixture
def user_output_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Give the "user" a configuration and fake the search for data sets."""
    home = tmp_path / "home"
    config_dir = home / ".config" / "esmvaltool"
    config_dir.mkdir(parents=True)
    output_dir = tmp_path / "user_output"
    (config_dir / "config.yml").write_text(
        f"output_dir: {output_dir}\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(climateeval.data._esmvaltool_intake.Path, "home", lambda: home)
    monkeypatch.setattr(_DiscoveringDataset, "instances", [])
    monkeypatch.setattr(
        climateeval.data._esmvaltool_intake,
        "Dataset",
        _DiscoveringDataset,
    )
    return output_dir


def test_generate(
    tmp_path: Path,
    user_output_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ambient_output_dir = tmp_path / "ambient_output"
    monkeypatch.setattr(_DiscoveringDataset, "working_output_dir", ambient_output_dir)

    with CFG.context(output_dir=ambient_output_dir):
        data_sources = list(_Generator().generate(Variable("my_tas", "tas", "mon")))

    # The search uses the facets of the generator and those of the variable
    search = _DiscoveringDataset.instances[0]
    assert search.facets == {
        "project": "CMIP6",
        "exp": "historical",
        "dataset": "*",
        "mip": "Amon",
        "short_name": "tas",
        "frequency": "mon",
    }
    # The ambient configuration works, so the user's is not needed
    assert search.searched_with == [ambient_output_dir]
    assert user_output_dir not in search.searched_with

    assert [d.id for d in data_sources] == [
        "CMIP6_CESM2_historical_r1i1p1f1",
        "CMIP6_MPI-ESM1-2-LR_historical-ssp245_r2i1p1f1",
    ]
    assert [type(d).__name__ for d in data_sources] == ["_GeneratorDataSource"] * 2
    assert data_sources[0].information == DataSourceInformation(
        name="CESM2",
        category="CMIP6",
        institute="NCAR",
        exp="historical",
        variant="r1i1p1f1",
        references=("https://example.org/CESM2",),
    )
    assert data_sources[1].information.institute == "MPI-M-AWI"
    assert data_sources[1].esmvaltool_dataset_facets["exp"] == ["historical", "ssp245"]
    assert data_sources[1].esmvaltool_dataset_facets["short_name"] == "tas"


def test_generate_retries_with_user_config(
    tmp_path: Path,
    user_output_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A reset ambient configuration (no data sources) is not the last word."""
    ambient_output_dir = tmp_path / "ambient_output"
    monkeypatch.setattr(_DiscoveringDataset, "working_output_dir", user_output_dir)

    with CFG.context(output_dir=ambient_output_dir):
        data_sources = list(_Generator().generate(Variable("tas", "tas", "mon")))
        # The user configuration is only used for the search
        assert Path(CFG["output_dir"]) == ambient_output_dir

    searched_with = [
        output_dir
        for dataset in _DiscoveringDataset.instances
        for output_dir in dataset.searched_with
    ]
    assert searched_with == [ambient_output_dir, user_output_dir]
    assert [d.name for d in data_sources] == ["CESM2", "MPI-ESM1-2-LR"]


def test_generate_without_discoverable_data_warns(
    tmp_path: Path,
    user_output_dir: Path,
) -> None:
    messages: list[str] = []
    handle = logger.add(lambda message: messages.append(str(message)), level="WARNING")
    try:
        with CFG.context(output_dir=tmp_path / "ambient_output"):
            data_sources = list(_Generator().generate(Variable("tas", "tas", "mon")))
    finally:
        logger.remove(handle)

    assert data_sources == []
    (message,) = messages
    assert (
        "Could not discover local datasets for Variable(id='tas') (_Generator): "
        f"no data sources configured ({user_output_dir.name})"
    ) in message
