"""Helpers for the tests of data sources that rely on an ESMValTool CMORizer.

The CMORizers themselves need the raw data of the provider, so they are faked:
:func:`install_fake_cmorizer` replaces ESMValTool's ``DataCommand`` with one
that writes small synthetic files where (and named as) the real CMORizer would
write its output.
"""

from __future__ import annotations

import tempfile
from pathlib import Path
from typing import TYPE_CHECKING

import iris
import yaml
from esmvalcore.config import CFG
from esmvaltool.cmorizers.data.cmorizer import DATASETS_FILE
from iris.coords import DimCoord

import climateeval.data._esmvaltool_cmorizer
from climateeval import Variable
from tests.sample_data.create_sample_data_sources import (
    get_simple_2d_cube,
    get_simple_3d_cube,
)

if TYPE_CHECKING:
    import pytest
    from iris.cube import Cube

    from climateeval.data import DataSource

#: The datasets ESMValTool knows, with the tier their output is written to.
ESMVALTOOL_DATASETS: dict = yaml.safe_load(DATASETS_FILE.read_text())["datasets"]


def get_depth_coord() -> DimCoord:
    """Get ocean depth coordinate."""
    return DimCoord(
        [5.0, 50.0],
        var_name="lev",
        standard_name="depth",
        long_name="ocean depth coordinate",
        units="m",
        attributes={"positive": "down"},
    )


def get_sample_cube(var_name: str, *, file_var_name: str | None = None) -> Cube:
    """Get a small cube with the metadata and dimensions of a variable.

    Parameters
    ----------
    var_name:
        Variable the cube describes (a key of ``variables.yml``).
    file_var_name:
        Variable name the cube is given, if the provider uses another one.

    Returns
    -------
    :
        Cube with 3 time steps (1970-01-16, 1971-01-16, 1972-02-19).

    """
    variable = Variable(var_name, var_name, "mon")
    kwargs = {
        "var_name": file_var_name or var_name,
        "standard_name": variable.standard_name or None,
        "long_name": variable.long_name,
        "units": variable.units,
    }
    if variable.ndim == 4:
        return get_simple_3d_cube(get_depth_coord(), **kwargs)
    return get_simple_2d_cube(**kwargs)


def stage(
    data_source: DataSource,
    data_root_dir: Path,
    variable: Variable,
    cube: Cube,
    filename: str = "data.nc",
) -> Path:
    """Save a cube where the data source expects the data of a variable."""
    data_dir = data_source._get_data_dir(data_root_dir, variable)
    data_dir.mkdir(parents=True, exist_ok=True)
    path = data_dir / filename
    iris.save(cube, path)
    return path


def install_fake_cmorizer(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    outputs: dict[str, Cube],
) -> list[tuple[str, str]]:
    """Fake ESMValTool's CMORizer command.

    Parameters
    ----------
    monkeypatch:
        Pytest fixture.
    tmp_path:
        Pytest fixture (temporary files are redirected into it).
    outputs:
        Formatted files the CMORizer "writes" (file name -> content). They end
        up where ESMValTool would put them: in the directory of the tier the
        dataset has *in ESMValTool*.

    Returns
    -------
    :
        The ``(command, dataset)`` calls, filled when the command is used.

    """
    calls: list[tuple[str, str]] = []

    class FakeDataCommand:
        def download(self, dataset: str, original_data_dir: Path) -> None:
            calls.append(("download", dataset))
            (Path(original_data_dir) / "raw.dat").write_text("raw")

        def format(self, dataset: str, original_data_dir: Path) -> None:
            calls.append(("format", dataset))
            assert (Path(original_data_dir) / "raw.dat").is_file()
            tier = ESMVALTOOL_DATASETS[dataset]["tier"]
            output_dir = (
                Path(CFG["output_dir"])
                / "data_formatting_20990101_000000"
                / f"Tier{tier}"
                / dataset
            )
            output_dir.mkdir(parents=True)
            for filename, cube in outputs.items():
                iris.save(cube, output_dir / filename)

    monkeypatch.setattr(
        climateeval.data._esmvaltool_cmorizer,
        "DataCommand",
        FakeDataCommand,
    )
    private_tempdir = tmp_path / "tmp"
    private_tempdir.mkdir()
    monkeypatch.setattr(tempfile, "tempdir", str(private_tempdir))
    return calls
