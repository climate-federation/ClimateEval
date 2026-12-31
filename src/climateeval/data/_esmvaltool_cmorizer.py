"""Provide ESMValTool CMORizer data sources."""

from __future__ import annotations

import contextlib
import os
import re
import shutil
import tempfile
from collections import defaultdict
from pathlib import Path
from typing import TYPE_CHECKING, ClassVar

import iris
from esmvalcore.config import CFG
from esmvaltool.cmorizers.data.cmorizer import DataCommand
from loguru import logger

from climateeval import Variable
from climateeval._config import setup_esmvaltool_config_and_logging
from climateeval._utils import get_prepared_cube, load_cubes
from climateeval._variable import VARIABLES
from climateeval.data._base import DataSource, _paths_within_timerange

if TYPE_CHECKING:
    from collections.abc import Generator, Iterable

    from iris.cube import Cube, CubeList


#: Frequency encoded in a CMOR table name (e.g. ``Amon``, ``OImon``, ``Oday``,
#: ``E3hr``, ``Ofx``).
_MIP_FREQUENCY_PATTERN = re.compile(r"(\d+hr|day|mon|yr|fx)")


def _frequency_of_mip(mip: str) -> str | None:
    """Get the frequency of a CMOR table (``None`` if it cannot be read)."""
    match = _MIP_FREQUENCY_PATTERN.search(mip)
    return match.group(1) if match else None


class ESMValToolCMORizerDataSource(DataSource):
    """Manage ESMValTool CMORizer data source.

    If the environment variable ``CLIMATEEVAL_RAWOBS_DIR`` points to a directory
    with raw data in the layout of ESMValTool (``Tier<n>/<name>/``), data sets
    found there are formatted directly instead of being downloaded. This is also
    the way to use data sets that ESMValTool cannot download.

    """

    _RAW_DATA_ENV: ClassVar[str] = "CLIMATEEVAL_RAWOBS_DIR"

    _file_prefix_pattern: ClassVar[str] = "*"
    """Prefix to only select specific files."""

    _supported_frequencies: ClassVar[tuple[str, ...] | None] = None
    """Supported frequencies.

    Formatted files are sorted into directories by variable and by the
    frequency read from the CMOR table in their name (``Omon`` -> ``mon``).
    CMORizers whose output must be restricted further (e.g. to one hemisphere
    with :attr:`_file_prefix_pattern`) declare the frequencies they provide
    here.

    """

    _cmorizer_var_names: ClassVar[dict[str, str]] = {}
    """Variable names used by the CMORizer that differ from ClimateEval's.

    Some CMORizers write legacy (CMIP5) names, e.g. ``sic`` for the sea-ice
    concentration ``siconc``. Files of such variables are stored under the
    ClimateEval name and renamed when they are loaded.

    """

    _supported_var_names: ClassVar[tuple[str, ...] | None] = None
    """Supported variable names."""

    _tier: ClassVar[int] = 2
    """Tier of data set."""

    def download(self, variable: Variable, data_root_dir: Path | str) -> list[Path]:
        """Download data.

        See
        https://docs.esmvaltool.org/en/latest/input.html#using-a-cmorizer-script.

        """
        data_root_dir = Path(data_root_dir)

        self._check_supported_variables(variable)

        raw_data_dir = self._get_raw_data_dir()
        if raw_data_dir is not None:
            logger.debug(f"Using raw data of {self.id} in {raw_data_dir}")
            return self._esmvaltool_cmorizer_format(
                data_root_dir,
                variable,
                download_dir=raw_data_dir,
            )

        # Raw downloaded data by ESMValTool will be stored in temporary
        # directory. Our "raw" data will be the formatted data by ESMValTool.
        with tempfile.TemporaryDirectory() as tmp_name:
            tmp_dir = Path(tmp_name)

            # Download data
            with self._set_esmvaltool_output_dir(tmp_dir):
                DataCommand().download(self.name, original_data_dir=tmp_dir)

            # Format data
            return self._esmvaltool_cmorizer_format(
                data_root_dir,
                variable,
                download_dir=tmp_dir,
            )

    def get_cube(
        self,
        data_root_dir: Path | str,
        variable: Variable,
        *,
        download_missing_data: bool = True,
    ) -> Cube:
        """Get data cube (renaming CMORizer variable names if necessary)."""
        if not self._cmorizer_var_names:
            return super().get_cube(
                data_root_dir,
                variable,
                download_missing_data=download_missing_data,
            )

        data_root_dir = Path(data_root_dir)
        paths = _paths_within_timerange(
            list(self._get_data_dir(data_root_dir, variable).glob("*.nc")),
            variable.timerange,
        )
        if not paths:
            # Downloaded files are renamed when they are formatted
            return super().get_cube(
                data_root_dir,
                variable,
                download_missing_data=download_missing_data,
            )
        cubes = load_cubes(paths)
        self._rename_cmorizer_variables(cubes)
        return get_prepared_cube(cubes, variable)

    def _get_raw_data_dir(self) -> Path | None:
        """Get the root of the local raw data if it contains this data set."""
        root = os.environ.get(self._RAW_DATA_ENV)
        if not root or not (Path(root) / f"Tier{self._tier}" / self.name).is_dir():
            return None
        return Path(root)

    def _rename_cmorizer_variables_in_file(self, path: Path) -> None:
        """Rename variables written under another name by the CMORizer."""
        if not self._cmorizer_var_names:
            return
        cubes: CubeList = iris.load(path)
        if not any(cube.var_name in self._cmorizer_var_names for cube in cubes):
            return
        self._rename_cmorizer_variables(cubes)
        for cube in cubes:
            cube.data  # noqa: B018 - realize before overwriting the source file
        iris.save(cubes, path)

    def _rename_cmorizer_variables(self, cubes: Iterable[Cube]) -> None:
        """Rename variables written by the CMORizer under another name."""
        for cube in cubes:
            var_name = self._cmorizer_var_names.get(cube.var_name)
            if var_name is not None:
                cube.var_name = var_name
                cube.standard_name = VARIABLES[var_name]["standard_name"] or None

    def _check_supported_variables(self, variable: Variable) -> None:
        """Raise an error if a variable or its frequency is not supported."""
        if (
            self._supported_var_names is not None
            and variable.var_name not in self._supported_var_names
        ):
            msg = f"{self.id} does not provide variable '{variable.var_name}'"
            raise NotImplementedError(msg)
        if (
            self._supported_frequencies is not None
            and variable.frequency not in self._supported_frequencies
        ):
            msg = (
                f"{self.id} does not provide variable '{variable.var_name}' with "
                f"frequency '{variable.frequency}' (supported frequencies: "
                f"{', '.join(self._supported_frequencies)})"
            )
            raise NotImplementedError(msg)

    def _esmvaltool_cmorizer_format(
        self,
        data_root_dir: Path,
        variable: Variable,
        *,
        download_dir: Path,
    ) -> list[Path]:
        """Use ESMValTool CMORizer to format data.

        See
        https://docs.esmvaltool.org/en/latest/input.html#using-a-cmorizer-script.

        """
        logger.debug(f"Formatting {self.id} data (this may take while...)")

        # Store all ESMValTool output in temporary directory and only save the
        # relevant files.
        with tempfile.TemporaryDirectory() as tmp_name:
            tmp_dir = Path(tmp_name)

            with self._set_esmvaltool_output_dir(tmp_dir):
                DataCommand().format(self.name, original_data_dir=download_dir)

            latest_esmvaltool_output_dir = (
                sorted(tmp_dir.glob("data_formatting_*"))[-1]
                / f"Tier{self._tier}"
                / self.name
            )
            raw_files = latest_esmvaltool_output_dir.glob(
                f"{self._file_prefix_pattern}.nc",
            )

            # Save all downloaded variables (there might be more than the one
            # requested; this will potentially save lots of time). Files are
            # named <project>_<dataset>_<type>_<version>_<mip>_<var>_<dates>.nc
            # by the CMORizer; the variable and its frequency are read from
            # there, so that e.g. daily and monthly output of the same variable
            # end up in different directories.
            grouped_files = defaultdict(list)
            formatted_files: list[Path] = []
            for raw_file in raw_files:
                parts = raw_file.stem.split("_")
                cmorizer_var_name = parts[-2]
                var_name = self._cmorizer_var_names.get(
                    cmorizer_var_name,
                    cmorizer_var_name,
                )
                frequency = _frequency_of_mip(parts[-3]) or variable.frequency
                grouped_files[(var_name, frequency)].append(raw_file)
            for (var_name, frequency), var_files in grouped_files.items():
                is_requested = (var_name, frequency) == (
                    variable.var_name,
                    variable.frequency,
                )
                if is_requested:
                    formatted_variable = variable
                else:
                    try:
                        formatted_variable = Variable(var_name, var_name, frequency)
                    except NotImplementedError:
                        logger.debug(
                            f"Skipping '{var_name}' of {self.id} (not in "
                            f"variables.yml)",
                        )
                        continue
                data_dir = self._get_data_dir(data_root_dir, formatted_variable)

                # Do not overwrite existing other variables
                if not is_requested and list(data_dir.glob("*.nc")):
                    continue
                logger.debug(
                    f"Downloaded and formatted '{var_name}' ({frequency}) of {self.id}",
                )
                data_dir.mkdir(parents=True, exist_ok=True)

                for var_file in var_files:
                    formatted_file = data_dir / var_file.name
                    shutil.move(var_file, formatted_file)
                    self._rename_cmorizer_variables_in_file(formatted_file)
                    if is_requested:
                        formatted_files.append(formatted_file)

        # Only the files of the requested variable (and frequency) are returned
        return formatted_files

    @contextlib.contextmanager
    def _set_esmvaltool_output_dir(self, output_dir: Path) -> Generator[None]:
        """Set up ESMValTool output directory."""
        with contextlib.ExitStack() as stack:
            stack.enter_context(setup_esmvaltool_config_and_logging())
            stack.enter_context(CFG.context(output_dir=output_dir))
            yield
