"""Provide diagnostic base classes."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, ClassVar, Literal, Self

import ibis
import iris
import pandas as pd
from ibis import _
from iris.pandas import as_data_frame
from loguru import logger

from climateeval import NO_LEVEL
from climateeval.diags._utils import DEFAULT_GRID
from climateeval.exceptions import MissingDataError

if TYPE_CHECKING:
    from collections.abc import Iterable, Mapping

    from iris.cube import Cube

    from climateeval import Variable
    from climateeval.data import DataSourceInformation

if TYPE_CHECKING:
    from climateeval.data import DataSourceInformation


_DEFAULT_DATA_ROOT_DIR: Path = Path.home() / ".climateeval" / "data"


class Diagnostic(ABC):
    """Manage diagnostics."""

    _data_id_column: ClassVar[str] = "data_id"
    """Name of table column containing data ID."""

    _reference_data_id_column: ClassVar[str] = "reference_data_id"
    """Name of table column containing reference data ID."""

    _data_type_column: ClassVar[str] = "data_type"
    """Name of table column containing data type."""

    _dtype: ClassVar[ibis.DataType] = "float32"
    """Dtype of numerical values."""

    _variable_id_column: ClassVar[str] = "var_id"
    """Name of table column containing variable ID."""

    # Attributes that subclass instances need to define

    _data_root_dir: Path
    """Data root directory."""

    _download_missing_data: bool
    """Download missing data."""

    _fail_on_missing_data: bool
    """Fail on missing data."""

    _name: str
    """Diagnostic name."""

    _default_grid: ClassVar[str] = DEFAULT_GRID
    """Regridding target (ESMValCore ``target_grid``) if ``grid`` is not given."""

    _grid_spec: str | None = None
    """Value of the ``grid`` kwarg (class default so that subclasses that do not
    call ``super().__init__`` still regrid to the default grid)."""

    @property
    def _target_grid(self) -> str:
        """Get the grid to regrid to (``grid`` kwarg or the class default)."""
        return self._default_grid if self._grid_spec is None else self._grid_spec

    @property
    def data_root_dir(self) -> Path:
        """Get path to data root directory."""
        return self._data_root_dir

    @property
    def name(self) -> str:
        """Get diagnostic name."""
        return self._name

    @classmethod
    @abstractmethod
    def from_suite_dict(
        cls,
        name: str,
        suite_settings: dict[str, Any],
        additional_variable_kwargs: dict[str, Any],
        **additional_diagnostic_kwargs: Any,
    ) -> Self:
        """Load diagnostic from suite dictionary (given by YAML file)."""

    @abstractmethod
    def get_output(
        self,
        data: Any,  # type specified in subclasses
        data_information: DataSourceInformation,
    ) -> DiagnosticOutput:
        """Get diagnostic output."""

    def _get_data_root_dir(self, data_root_dir: Path | str | None) -> Path:
        """Get data root directory."""
        if data_root_dir is None:
            data_root_dir = _DEFAULT_DATA_ROOT_DIR
        data_root_dir = Path(data_root_dir)
        data_root_dir.mkdir(parents=True, exist_ok=True)
        logger.debug(f"Using data root directory {data_root_dir}")
        return data_root_dir

    def _get_data_sources_table(
        self,
        data_source_information: Iterable[DataSourceInformation],
    ) -> ibis.Table:
        """Get data sources table."""
        df = pd.DataFrame(sorted(set(data_source_information)))
        df["references"] = df["references"].map(" ".join)
        return ibis.memtable(df)

    def _get_raw_output_table(
        self,
        cube: Cube,
        *,
        variable: Variable,
        data_id: str,
        data_type: Literal["to_benchmark", "reference", "other"],
    ) -> ibis.Table:
        """Get data table of a single cube."""
        with iris.FUTURE.context(pandas_ndim=True):
            df = as_data_frame(cube).reset_index()
        if "time" in df.columns:
            df["time"] = df["time"].astype(str)
        raw_output_table = ibis.memtable(df)
        cast_operations = {
            c: {"time": "timestamp(6)"}.get(c, self._dtype)
            for c in raw_output_table.columns
        }
        raw_output_table = raw_output_table.cast(**cast_operations)
        raw_output_table = raw_output_table.rename(**{variable.id: cube.name()})
        raw_output_table = raw_output_table.mutate(
            **{self._data_id_column: ibis.literal(data_id)},
        )
        raw_output_table = raw_output_table.mutate(
            **{self._data_type_column: ibis.literal(data_type)},
        )
        return raw_output_table  # noqa: RET504

    def _get_variables_table(
        self,
        variables: Iterable[Variable],
        *,
        reference_timeranges: Mapping[Variable, str] | None = None,
        output_units: Mapping[Variable, str] | None = None,
    ) -> ibis.Table:
        """Get variables table.

        The ``reference_timerange`` column (window of the reference, if it
        differs from ``timerange``) is only present if any variable has one.
        ``output_units`` replace the units of variables for which the diagnostic
        computes another quantity (e.g. a latitude from a wind).
        """
        sorted_variables = sorted(set(variables))
        df = pd.DataFrame(sorted_variables)
        if output_units:
            df["units"] = [output_units.get(v, v.units) for v in sorted_variables]
        if reference_timeranges:
            df["reference_timerange"] = [
                reference_timeranges.get(v, "") for v in sorted_variables
            ]
        df["coordinates"] = df["coordinates"].map(
            lambda r: " ".join(c["var_name"] for c in r),
        )
        df["ar6_regions_mask"] = df["ar6_regions_mask"].map(" ".join)

        def vertical_level_dict_to_str(
            vertical_level_dict: dict[str, str | float | bool],
        ) -> str:
            """Convert vertical level dictionary to string."""
            if vertical_level_dict == asdict(NO_LEVEL):
                return ""
            return (
                f"{vertical_level_dict['coordinate_name']} = "
                f"{vertical_level_dict['value']} {vertical_level_dict['units']}"
            )

        def dict_to_str(dict_: dict[str, Any]) -> str:
            """Convert dictionary to string."""
            return " ".join(f"{k}={v}" for k, v in dict_.items())

        df["vertical_level"] = df["vertical_level"].map(vertical_level_dict_to_str)
        df["diagnostic_kwargs"] = df["diagnostic_kwargs"].map(dict_to_str)
        df["additional_preprocessors"] = df["additional_preprocessors"].map(
            lambda r: " ".join(f"{p}: {dict_to_str(s)}" for p, s in r.items()),
        )
        return ibis.memtable(df)

    def _handle_missing_data(
        self,
        data_id: str,
        variables: Iterable[Variable],
        exception: Exception,
    ) -> None:
        """Handle missing data."""
        msg = f"Failed to get data {data_id} for variable(s) {variables}: {exception}"
        if self._fail_on_missing_data:
            raise MissingDataError(msg) from exception
        logger.warning(msg)

    def _remove_superfluous_rows(
        self,
        table: ibis.Table,
        *,
        unique_columns: Iterable[str],
        variable_columns: Iterable[str],
    ) -> ibis.Table:
        """Drop superfluous rows by removing NaN entries.

        Note
        ----
        Currently, we first add NaNs and then remove it again. The reason for
        this is that the logic is simple and the code robust. There are
        certainly smarter and more efficient ways to do this, but since our
        tables are usually quite small, it's probably not necessary.

        """
        variable_columns = tuple(variable_columns)

        # A variable may produce no data at all (e.g. the benchmarked dataset
        # lacks it and its reference is unavailable). In that case the column is
        # missing from the combined table; add it (filled with NaNs) so the
        # output still has one column per variable.
        missing_columns = tuple(c for c in variable_columns if c not in table.columns)
        if missing_columns:
            table = table.mutate(
                **{c: ibis.literal(None).cast("float64") for c in missing_columns},
            )

        table = table.group_by(unique_columns).aggregate(
            **{v: _[v].first() for v in variable_columns},
        )
        return table.drop_null(variable_columns, how="all")


@dataclass(frozen=True, kw_only=True)
class DiagnosticOutput:
    """Manage diagnostic output."""

    raw_output: ibis.Table | None
    metrics: ibis.Table | None
    variables: ibis.Table
    data_sources: ibis.Table
