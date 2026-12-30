"""Provide OSI SAF OSI-450 sea-ice concentration data.

OSI-450 is the EUMETSAT OSI SAF global sea-ice concentration climate data
record, provided separately for the Northern (``OSI-450-nh``) and Southern
(``OSI-450-sh``) hemispheres. Both are CMORized via ESMValTool.

The CMORized OSI-450 files use the legacy variable name ``sic`` (rather than the
CMIP6 name ``siconc``) and come at daily and monthly frequency; the files are
stored by frequency and the variable is renamed to ``siconc``.
"""

from __future__ import annotations

from typing import ClassVar

from climateeval.data._esmvaltool_cmorizer import ESMValToolCMORizerDataSource
from climateeval.data._utils import DataSourceInformation


class _OSI450(ESMValToolCMORizerDataSource):
    """Manage OSI-450 sea-ice concentration data (one hemisphere)."""

    _supported_var_names = ("siconc",)

    #: The CMORizer writes the concentration under its legacy name ``sic``.
    _cmorizer_var_names: ClassVar[dict[str, str]] = {"sic": "siconc"}


class OSI450NH(_OSI450):
    """Manage OSI-450 Northern Hemisphere sea-ice concentration data."""

    _information = DataSourceInformation(
        name="OSI-450-nh",
        category="reanalysis",
        institute="EUMETSAT OSI SAF",
        references=("http://osisaf.met.no/p/ice/",),
    )


class OSI450SH(_OSI450):
    """Manage OSI-450 Southern Hemisphere sea-ice concentration data."""

    _information = DataSourceInformation(
        name="OSI-450-sh",
        category="reanalysis",
        institute="EUMETSAT OSI SAF",
        references=("http://osisaf.met.no/p/ice/",),
    )
