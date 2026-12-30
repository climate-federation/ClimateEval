"""Provide base class for evaluation suites."""

from __future__ import annotations

import hashlib
from dataclasses import fields
from importlib import resources
from pathlib import Path
from typing import TYPE_CHECKING, Any

import ibis
import yaml
from loguru import logger

from climateeval._provenance import (
    PROVENANCE_SCHEMA,
    RunRecorder,
    check_fingerprint_method,
    to_json,
)
from climateeval._utils import str_to_object
from climateeval.diags._base import Diagnostic

if TYPE_CHECKING:
    from collections.abc import Iterable, Mapping

    from iris.cube import CubeList
    from xarray import Dataset

    from climateeval._provenance import FingerprintMethod
    from climateeval.data import DataSourceInformation

logger = logger.opt(colors=True)


def resolve_suite_definition_file(suite_definition_file: str | Path) -> Path:
    """Resolve a shipped suite name or a path to the suite YAML file."""
    suite_dir = Path(str(resources.files("climateeval.suites")))
    if (
        isinstance(suite_definition_file, str)
        and (suite_dir / suite_definition_file).is_file()
    ):
        return suite_dir / suite_definition_file
    if (
        isinstance(suite_definition_file, str)
        and (suite_dir / f"{suite_definition_file}.yml").is_file()
    ):
        return suite_dir / f"{suite_definition_file}.yml"
    suite_definition_file = Path(suite_definition_file)
    if not suite_definition_file.is_file():
        msg = f"Suite definition file {suite_definition_file} does not exist"
        raise FileNotFoundError(msg)
    return suite_definition_file


class Suite:
    """Manage evaluation suites."""

    def __init__(
        self,
        suite_definition: str | Path,
        *,
        diagnostic_kwargs: dict[str, Any] | None = None,
        variable_kwargs: dict[str, Any] | None = None,
    ) -> None:
        """Initialize class instance."""
        self._suite_definition_file = self._get_suite_defintion_file(suite_definition)
        self._suite_definition = self._get_suite_defintion()
        logger.info(f"Initializing evaluation suite '{self.name}'")
        if diagnostic_kwargs is None:
            diagnostic_kwargs = {}
        if variable_kwargs is None:
            variable_kwargs = {}
        self._diagnostic_kwargs = diagnostic_kwargs
        self._variable_kwargs = variable_kwargs

    @property
    def name(self) -> str:
        """Get evaluation suite name."""
        return self._suite_definition_file.stem

    def get_database(  # noqa: PLR0913
        self,
        data: dict[str, CubeList | Dataset] | CubeList | Dataset,
        data_information: DataSourceInformation,
        *,
        database_resource: str = "duckdb://",
        append: bool = False,
        input_files: Iterable[Path | str]
        | Mapping[str, Iterable[Path | str]]
        | None = None,
        fingerprint: FingerprintMethod = "size-mtime",
        **database_kwargs: Any,
    ) -> ibis.BaseBackend:
        """Get database from evaluation suite.

        Parameters
        ----------
        append:
            If True, append results to an existing database instead of
            failing when diagnostic schemas already exist.  Use this to
            accumulate output from multiple model runs into one file.
        input_files:
            Files `data` was loaded from (e.g. given by
            :func:`climateeval._loader.find_cmor_files`), recorded as provenance.
            If not given, the origin of `data` is recorded as unknown.
        fingerprint:
            How to fingerprint the input files: ``size-mtime`` (cheap) or
            ``sha256`` (reads every file completely).
        """
        check_fingerprint_method(fingerprint)
        logger.debug(f"Using database {database_resource}")

        connection = ibis.connect(database_resource, **database_kwargs)
        existing_schemas = set(connection.list_databases()) if append else set()

        with RunRecorder(
            connection,
            data_id=getattr(data_information, "id", None),
            input_files=input_files,
            fingerprint=fingerprint,
            get_configuration=self._get_provenance,
        ) as run:
            for diag_name, diag in self._get_diagnostics().items():
                logger.info(
                    f"Processing diagnostic '{diag_name}' within suite '{self.name}'",
                )
                run.diagnostic = diag_name
                output = diag.get_output(data, data_information)
                run.flush()

                if diag_name not in existing_schemas:
                    connection.create_database(diag_name)

                existing_tables = (
                    set(connection.list_tables(database=diag_name))
                    if diag_name in existing_schemas
                    else set()
                )

                for output_field in fields(output):
                    table_name = output_field.name
                    table = getattr(output, table_name)
                    if table is None:
                        logger.debug(
                            f"Table '{table_name}' of diagnostic '{diag_name}' "
                            f"within suite '{self.name}' contains no data",
                        )
                        continue
                    if table_name in existing_tables:
                        connection.insert(table_name, table, database=diag_name)
                    else:
                        connection.create_table(table_name, table, database=diag_name)
                logger.info(
                    f"Created database for diagnostic '{diag_name}' within suite "
                    f"'{self.name}' at {database_resource}",
                )

        return connection

    def _get_diagnostics(self) -> dict[str, Diagnostic]:
        """Get diagnostics to run."""
        diagnostics: dict[str, Diagnostic] = {}
        for diag_index, diag_definition_ in enumerate(self._suite_definition):
            diag_definition = dict(diag_definition_)
            general_required_keys = ("name", "diagnostic")
            for required_key in general_required_keys:
                if required_key not in diag_definition:
                    msg = (
                        f"Expected key '{required_key}' in diagnostic located "
                        f"at index {diag_index} in suite '{self.name}'"
                    )
                    raise KeyError(msg)

            diag_name = diag_definition.pop("name")
            diag_cls = str_to_object(diag_definition.pop("diagnostic"))

            if diag_name == PROVENANCE_SCHEMA:
                msg = f"Diagnostic name '{diag_name}' is reserved for provenance"
                raise ValueError(msg)

            if diag_name in diagnostics:
                msg = (
                    f"Diagnostic names must be unique for suite '{self.name}', "
                    f"got multiple diagnostics named '{diag_name}'"
                )
                raise ValueError(msg)

            if not issubclass(diag_cls, Diagnostic):
                msg = (
                    f"Diagnostic '{diag_name}' is not a valid diagnostic; should "
                    f"be a subclass of climateeval.diags.simple.SimpleDiagnostic or "
                    f"climateeval.diags.copmlex.ComplexDiagnostic"
                )
                raise TypeError(msg)

            diag = diag_cls.from_suite_dict(
                diag_name,
                diag_definition,
                self._variable_kwargs,
                **self._diagnostic_kwargs,
            )
            diagnostics[diag_name] = diag

        return diagnostics

    def _get_provenance(self) -> dict[str, Any]:
        """Get name, hash and resolved settings of the suite."""
        diagnostic_kwargs: dict[str, Any] = {}
        variable_kwargs: dict[str, Any] = {}
        for definition in self._suite_definition:
            # Simple and complex diagnostics use different keys (see the
            # `from_suite_dict` methods, which also define the precedence)
            diagnostic_kwargs[definition["name"]] = {
                **definition.get("diagnostic_kwargs", {}),
                **definition.get("additional_diagnostic_kwargs", {}),
                **self._diagnostic_kwargs,
            }
            variable_kwargs[definition["name"]] = [
                {**variable, **self._variable_kwargs}
                for variable in definition.get("variables", ())
            ]
        suite_yaml = self._suite_definition_file.read_bytes()
        return {
            "suite_name": self.name,
            "suite_sha256": hashlib.sha256(suite_yaml).hexdigest(),
            "diagnostic_kwargs": to_json(diagnostic_kwargs),
            "variable_kwargs": to_json(variable_kwargs),
        }

    def _get_suite_defintion(self) -> list[dict[str, Any]]:
        """Get suite definition."""
        with self._suite_definition_file.open("r", encoding="utf-8") as file:
            return yaml.safe_load(file)

    def _get_suite_defintion_file(self, suite_definition_file: str | Path) -> Path:
        """Get suite definition file."""
        return resolve_suite_definition_file(suite_definition_file)
