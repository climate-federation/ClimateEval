"""Provide ESMValTool Intake-ESGF data sources."""

from __future__ import annotations

import contextlib
import tempfile
from abc import abstractmethod
from collections import defaultdict
from copy import deepcopy
from importlib import resources
from pathlib import Path
from pprint import pformat
from typing import TYPE_CHECKING, Any, ClassVar

import intake_esgf
import iris
import yaml
from esmvalcore.config import CFG, Config
from esmvalcore.dataset import Dataset
from loguru import logger

from climateeval._config import setup_esmvaltool_config_and_logging
from climateeval.data._base import DataSource, DataSourceGenerator
from climateeval.data._utils import DataSourceInformation, facet_to_str
from climateeval.exceptions import DownloadError

if TYPE_CHECKING:
    from collections.abc import Generator, Iterable

    from climateeval import Variable


logger = logger.opt(colors=True)


#: Supplementary variables downloaded with land variables (fluxes are given
#: per unit land area, so they need the land fraction and the cell area).
LAND_SUPPLEMENTARIES = ("sftlf", "areacella")

#: Standard name of the land fraction (``sftlf``) attached to land variables.
LAND_FRACTION_STANDARD_NAME = "land_area_fraction"


ESMVALTOOL_INTAKE_DATA_SOURCES = (
    Path(str(resources.files("climateeval.data")))
    / "config"
    / "esmvaltool_intake_data_sources.yml"
)


def _get_esmvaltool_intake_data_sources() -> dict[str, Any]:
    """Get ESMValTool intake-esgf data sources."""
    with ESMVALTOOL_INTAKE_DATA_SOURCES.open("r", encoding="utf-8") as file:
        return yaml.safe_load(file)


@contextlib.contextmanager
def _setup_esmvaltool_intake_data_source(cache_dir: Path) -> Generator[None]:
    """Set up ESMValTool intake-esgf data sources."""
    intake_esgf_options = {
        "all_indices": True,
        "esg_dataroot": [],
        "local_cache": cache_dir,
    }

    with contextlib.ExitStack() as stack:
        stack.enter_context(intake_esgf.conf.set(**intake_esgf_options))
        stack.enter_context(setup_esmvaltool_config_and_logging())
        esmvaltool_config = deepcopy(CFG)
        for (
            project,
            data_config,
        ) in _get_esmvaltool_intake_data_sources().items():
            esmvaltool_config["projects"][project]["data"] = data_config["data"]
        stack.enter_context(CFG.context(esmvaltool_config))
        yield


class ESMValToolIntakeDataSource(DataSource):
    """Manage ESMValTool Intake-ESGF data source."""

    esmvaltool_dataset_facets: ClassVar[dict[str, Any]]
    """Facets used to download data."""

    def __getattr__(self, name: str) -> Any:
        """Access attributes."""
        if name == "esmvaltool_dataset_facets" and name not in self.__dict__:
            msg = (
                "Child classes of 'ESMValToolIntakeDataSource' should define the class "
                "variable 'esmvaltool_dataset_facets'"
            )
            raise TypeError(msg)
        return super().__getattr__(name)

    def download(self, variable: Variable, data_root_dir: Path | str) -> list[Path]:
        """Download data.

        See
        https://docs.esmvaltool.org/projects/ESMValCore/en/latest/quickstart/configure.html#data-sources.

        """
        data_root_dir = Path(data_root_dir)

        facets = {"dataset": self.name}
        facets.update(self.esmvaltool_dataset_facets)

        # Always read variable-related facets from variable
        facets.update(
            {
                "mip": variable.cmip6_table_id,
                "short_name": variable.var_name,
                "frequency": variable.frequency,
            },
        )

        dataset = Dataset(**facets)
        if variable.realm == "land":
            # Taken from any experiment and member of the same model and grid
            # if not available for the dataset itself; missing ones are skipped
            for short_name in LAND_SUPPLEMENTARIES:
                dataset.add_supplementary(
                    short_name=short_name,
                    mip="fx",
                    frequency="fx",
                    exp="*",
                    ensemble="*",
                )

        # Store downloaded data in temporary directory
        tmp_dir = Path(tempfile.TemporaryDirectory().name)
        tmp_dir.mkdir(parents=True, exist_ok=True)
        with _setup_esmvaltool_intake_data_source(tmp_dir):
            if dataset.supplementaries:
                dataset = next(iter(dataset.from_files()))
            cube = dataset.load()

        # Land diagnostics cannot use data without a land fraction. Saving it
        # would cache the gap for good, since cached data is never downloaded
        # again; failing instead lets a later run retry.
        if variable.realm == "land" and not cube.ancillary_variables(
            LAND_FRACTION_STANDARD_NAME,
        ):
            msg = (
                f"No land fraction (sftlf) found for {variable} of {self.id}, "
                f"which is needed to weight land variables; the data is not "
                f"stored"
            )
            raise DownloadError(msg)

        # Save file into data directory
        data_dir = self._get_data_dir(data_root_dir, variable)
        data_dir.mkdir(parents=True, exist_ok=True)
        output_path = data_dir / self._get_output_filename(cube, **facets)
        iris.save(cube, output_path)

        return [output_path]


class ESMValToolIntakeDataSourceGenerator(DataSourceGenerator):
    """Generate ESMValTool Intake-ESGF data sources."""

    esmvaltool_dataset_facets: ClassVar[dict[str, Any]]
    """Facets used to generate data sources."""

    def __getattr__(self, name: str) -> Any:
        """Access attributes."""
        if name == "esmvaltool_dataset_facets" and name not in self.__dict__:
            msg = (
                "Child classes of 'ESMValToolIntakeDataSourceGenerator' should define "
                "the class variable 'esmvaltool_dataset_facets'"
            )
            raise TypeError(msg)
        return super().__getattribute__(name)

    def generate(
        self,
        variable: Variable,
    ) -> Generator[ESMValToolIntakeDataSource]:
        """Generate data sources."""
        facets = dict(self.esmvaltool_dataset_facets)
        facets.update(
            {
                "mip": variable.cmip6_table_id,
                "short_name": variable.var_name,
                "frequency": variable.frequency,
            },
        )

        logger.debug(
            f"Generating data sources for {variable} using ESMValTool "
            f"Intake-ESGF facets\n{pformat(facets)}",
        )

        try:
            discovered = list(Dataset(**facets).from_files())
        except Exception:  # noqa: BLE001
            # The ambient ESMValTool config may have been reset to package
            # defaults (empty data sources) by a surrounding context manager.
            # Reload the user config from ~/.config/esmvaltool/ and retry.
            import warnings as _warnings  # noqa: PLC0415

            with _warnings.catch_warnings():
                _warnings.filterwarnings("ignore", category=UserWarning)
                user_cfg = Config()
            user_cfg.load_from_dirs([Path.home() / ".config" / "esmvaltool"])
            try:
                with CFG.context(user_cfg):
                    discovered = list(Dataset(**facets).from_files())
            except Exception as exc:  # noqa: BLE001
                logger.warning(
                    f"Could not discover local datasets for {variable} "
                    f"({self.__class__.__name__}): {exc}",
                )
                return

        for dataset in discovered:
            new_esmvaltool_dataset_facets = dict(dataset.facets)
            references = self._get_references(**new_esmvaltool_dataset_facets)
            new_data_source_information = DataSourceInformation(
                name=facet_to_str(new_esmvaltool_dataset_facets["dataset"]),
                category=facet_to_str(new_esmvaltool_dataset_facets["project"]),
                institute=facet_to_str(new_esmvaltool_dataset_facets["institute"]),
                exp=facet_to_str(new_esmvaltool_dataset_facets["exp"]),
                variant=facet_to_str(new_esmvaltool_dataset_facets["ensemble"]),
                references=references,
            )

            # Dynamically create subclass for each data set that has been found
            new_data_source_cls = type(
                f"{self.__class__.__name__}DataSource",
                (ESMValToolIntakeDataSource,),
                {
                    "_information": new_data_source_information,
                    "esmvaltool_dataset_facets": new_esmvaltool_dataset_facets,
                },
            )
            yield new_data_source_cls()

    @abstractmethod
    def _get_references(self, **facets: Any) -> tuple[str, ...]:
        """Get data source references."""


def filter_intake_data_sources(
    *generators: Generator[ESMValToolIntakeDataSource],
    group_by: str,
    required_facets: Iterable[dict[str, str]],
) -> dict[str, list[ESMValToolIntakeDataSource]]:
    """Filter out data sources where not all required facets are available.

    For each group, at least one data source per required facet must be
    present. Otherwise, this group is filtered out. Data sources are identified
    via their :attr:`~ESMValToolIntakeDataSource.esmvaltool_dataset_facets`
    attribute.

    Parameters
    ----------
    *generators:
        Generators that produce data sources. Can be the return value of
        :meth:`ESMValToolIntakeDataSource.generate`.
    group_by:
        Facets used to identify group elements. Values of these facets will be
        the dictionary keys of the return value of this function.
    required_facets:
        Required facet combinations. To not be filtered out, at least one data
        source per facet combination must be present per group.

    Returns
    -------
    :
        Filtered data sources.

    Example
    -------

    ```py
    group_by = "dataset"
    required_facets = [
        {"exp": "piControl", "short_name": "tas"},
        {"exp": "historical", "short_name": "pr"},
    ]
    facets_of_input_data_sources = [  # these are produced by the generators
        {"dataset": "A", "exp": "piControl", "short_name": "tas"},
        {"dataset": "A", "exp": "historical", "short_name": "pr"},
        {"dataset": "B", "exp": "historical", "short_name": "pr"},
        {"dataset": "C", "exp": "piControl", "short_name": "pr"},
    ]

    filtered_output = filter_intake_data_sources(
        *generators, group_by=group_by, required_facets=required_facets
    )

    # Facets of filtered_output
    {
        "A": [
            {"dataset": "A", "exp": "piControl", "short_name": "tas"},
            {"dataset": "A", "exp": "historical", "short_name": "pr"},
        ],
    }
    ```

    """
    # Generate all data sources and group them by group_by facet
    all_data_sources: dict[str, list[ESMValToolIntakeDataSource]] = defaultdict(list)
    for generator in generators:
        for data_source in generator:
            if group_by in data_source.esmvaltool_dataset_facets:
                all_data_sources[
                    data_source.esmvaltool_dataset_facets[group_by]
                ].append(
                    data_source,
                )

    # Check if each group contains all required facets
    filtered_data_sources: dict[str, list[ESMValToolIntakeDataSource]] = {}
    for group, data_sources in all_data_sources.items():
        for required_facet_dict in required_facets:
            data_sources_facets = tuple(
                {(f, d.esmvaltool_dataset_facets.get(f)) for f in required_facet_dict}
                for d in data_sources
            )
            required_facet_set = set(required_facet_dict.items())
            if required_facet_set not in data_sources_facets:
                break
        else:
            filtered_data_sources[group] = data_sources

    return filtered_data_sources
