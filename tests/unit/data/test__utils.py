from __future__ import annotations

from dataclasses import FrozenInstanceError
from typing import Any

import pytest

from climateeval.data import DataSourceInformation
from climateeval.data._utils import facet_to_str, get_cmip6_reference


def test_data_source_information_defaults() -> None:
    data_source_info = DataSourceInformation(name="NAME", category="CATEGORY")

    assert data_source_info.name == "NAME"
    assert data_source_info.category == "CATEGORY"
    assert data_source_info.institute == ""
    assert data_source_info.exp == ""
    assert data_source_info.variant == ""
    assert data_source_info.references == ()


@pytest.mark.parametrize(
    ("data_source_information", "id_"),
    [
        (DataSourceInformation(name="N A M E", category="C"), "C_N-A-M-E"),
        (DataSourceInformation(name="N", category="C", exp="E X P"), "C_N_E-X-P"),
        (
            DataSourceInformation(
                name="N",
                category="C",
                institute="I",
                exp="E",
                variant="V",
                references=("REFERENCE1", "REFERENCE2"),
            ),
            "C_N_E_V",
        ),
    ],
)
def test_data_source_information_id(
    data_source_information: DataSourceInformation,
    id_: str,
) -> None:
    assert data_source_information.id == id_


@pytest.mark.parametrize(
    ("facet_value", "expected"),
    [
        ("historical", "historical"),
        (["historical", "ssp245"], "historical-ssp245"),
        (("historical", "ssp245", "ssp585"), "historical-ssp245-ssp585"),
        (["historical"], "historical"),
        ([], ""),
        (2, "2"),
        ([1850, 2014], "1850-2014"),
    ],
)
def test_facet_to_str(facet_value: Any, expected: str) -> None:
    assert facet_to_str(facet_value) == expected


def test_data_source_information_is_frozen() -> None:
    data_source_info = DataSourceInformation(name="NAME", category="CATEGORY")

    with pytest.raises(FrozenInstanceError):
        data_source_info.name = "OTHER"  # type: ignore[misc]


def test_data_source_information_cannot_set_id() -> None:
    with pytest.raises(TypeError, match="unexpected keyword argument 'id'"):
        DataSourceInformation(  # type: ignore[call-arg]
            id="ID",
            name="NAME",
            category="CATEGORY",
        )


def test_get_cmip6_reference() -> None:
    reference = get_cmip6_reference(
        mip="ScenarioMIP",
        institute="MPI-M",
        model="MPI-ESM1-2-LR",
    )

    assert reference == (
        "https://www.wdc-climate.de/ui/cmip6?input=CMIP6.ScenarioMIP.MPI-M."
        "MPI-ESM1-2-LR"
    )
