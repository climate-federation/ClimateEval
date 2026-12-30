"""Tests for :mod:`climateeval._combine`.

Each test reproduces one way a real CMIP6 archive disagrees with itself about
coordinate metadata, and asserts that the record comes back as **one** cube —
because the failure being tested for is silent: without normalisation
``concatenate()`` returns several cubes for one variable and every diagnostic
downstream sees a truncated record.
"""

from __future__ import annotations

import numpy as np
from cf_units import Unit
from iris.coords import AuxCoord, DimCoord
from iris.cube import Cube, CubeList
from loguru import logger

from climateeval._combine import (
    _describe_split,
    _equal,
    _unify_calendars,
    concatenate_cubes,
    normalise_coordinates,
    warn_on_split_variables,
)


def _cube(  # noqa: PLR0913
    year: int,
    *,
    var_name: str = "tas",
    calendar: str = "standard",
    lat_long_name: str | None = "latitude",
    time_attributes: dict | None = None,
    lat_dtype: type = np.float64,
    standard_name: str | None = "air_temperature",
) -> Cube:
    """One year of monthly data, with the metadata a test wants to vary."""
    time = DimCoord(
        np.arange(12) * 30.0 + 15.0 + (year - 2000) * 360.0,
        standard_name="time",
        var_name="time",
        units=Unit("days since 2000-01-01", calendar=calendar),
        attributes=dict(time_attributes or {}),
    )
    lat = DimCoord(
        np.array([-45.0, 45.0], dtype=lat_dtype),
        standard_name="latitude",
        long_name=lat_long_name,
        var_name="lat",
        units="degrees",
        bounds=np.array([[-90.0, 0.0], [0.0, 90.0]], dtype=lat_dtype),
    )
    lon = DimCoord(
        [0.0, 180.0],
        standard_name="longitude",
        var_name="lon",
        units="degrees",
    )
    return Cube(
        np.zeros((12, 2, 2), dtype=np.float32),
        standard_name=standard_name,
        var_name=var_name,
        units="K",
        dim_coords_and_dims=[(time, 0), (lat, 1), (lon, 2)],
    )


def _n_concatenated(cubes: list[Cube]) -> int:
    return len(CubeList(cubes).concatenate())


# ---------------------------------------------------------------------------
# The real archive defects
# ---------------------------------------------------------------------------


def test_per_file_time_attribute_no_longer_splits_the_record() -> None:
    """IPSL-CM6A-LR writes a different `time:time_origin` in every file."""
    cubes = [
        _cube(2000, time_attributes={"time_origin": "2000-01-01 00:00:00"}),
        _cube(2001, time_attributes={"time_origin": "2001-01-01 00:00:00"}),
    ]
    assert _n_concatenated([c.copy() for c in cubes]) == 2

    result = concatenate_cubes(CubeList(cubes))
    assert len(result) == 1
    assert result[0].shape == (24, 2, 2)
    assert "time_origin" not in result[0].coord("time").attributes


def test_a_shared_coordinate_attribute_is_kept() -> None:
    """Only attributes that *differ* are dropped."""
    cubes = CubeList(
        [
            _cube(2000, time_attributes={"time_origin": "x", "keep": "same"}),
            _cube(2001, time_attributes={"time_origin": "y", "keep": "same"}),
        ],
    )
    result = concatenate_cubes(cubes)
    assert len(result) == 1
    assert result[0].coord("time").attributes == {"keep": "same"}


def test_capitalised_long_name_no_longer_splits_the_record() -> None:
    """AWI-CM-1-1-MR: `lat:long_name` is 'latitude' then 'Latitude'."""
    cubes = [
        _cube(2000, lat_long_name="latitude"),
        _cube(2001, lat_long_name="Latitude"),
    ]
    assert _n_concatenated([c.copy() for c in cubes]) == 2

    result = concatenate_cubes(CubeList(cubes))
    assert len(result) == 1
    assert result[0].coord("latitude").long_name == "latitude"


def test_long_name_is_not_unified_across_different_standard_names() -> None:
    """A matching `var_name` is not licence to merge two quantities."""
    first = _cube(2000)
    second = _cube(2001)
    second.coord("latitude").standard_name = "grid_latitude"
    result = concatenate_cubes(CubeList([first, second]))
    assert len(result) == 2


def test_float32_and_float64_grids_are_reconciled() -> None:
    """MIROC6 publishes the same ocean grid at two precisions."""
    cubes = [
        _cube(2000, lat_dtype=np.float32),
        _cube(2001, lat_dtype=np.float64),
    ]
    # The float32 round trip moves the points, so they do not match exactly.
    cubes[0].coord("latitude").points = np.array(
        [-45.000004, 45.000004],
        dtype=np.float64,
    )
    assert _n_concatenated([c.copy() for c in cubes]) == 2

    result = concatenate_cubes(CubeList(cubes))
    assert len(result) == 1
    # The float64 source wins, so no precision is invented.
    assert result[0].coord("latitude").points.tolist() == [-45.0, 45.0]


def test_a_genuinely_different_grid_is_never_merged() -> None:
    """KIOST-ESM publishes `tos` on two grids; NorESM2-LM writes a 1e30 fill."""
    cubes = CubeList([_cube(2000), _cube(2001)])
    cubes[1].coord("latitude").points = np.array([-45.0, 1e30])
    result = concatenate_cubes(cubes)
    assert len(result) == 2


def test_gregorian_and_proleptic_gregorian_are_unified_after_1582() -> None:
    """EC-Earth3-Veg alternates the two spellings between files."""
    cubes = [
        _cube(2000, calendar="gregorian"),
        _cube(2001, calendar="proleptic_gregorian"),
    ]
    assert _n_concatenated([c.copy() for c in cubes]) == 2

    result = concatenate_cubes(CubeList(cubes))
    assert len(result) == 1
    assert result[0].coord("time").units.calendar == "standard"


def test_calendar_spellings_with_different_epochs_are_unified() -> None:
    """EC-Earth3: the historical and SSP files differ in calendar *and* epoch.

    `unify_time_units` picks one epoch per calendar, so it has to run after
    the calendars have been unified, or the records stay split on the epoch.
    """
    first = _cube(2000, calendar="gregorian")
    second = _cube(2001, calendar="proleptic_gregorian")
    second.coord("time").convert_units(
        Unit("days since 1850-01-01", calendar="proleptic_gregorian"),
    )
    assert _n_concatenated([first.copy(), second.copy()]) == 2

    result = concatenate_cubes(CubeList([first, second]))
    assert len(result) == 1
    time = result[0].coord("time")
    assert time.units.calendar == "standard"
    assert time.units.num2date(time.points[12]).year == 2001


def test_convertible_units_are_converted_not_relabelled() -> None:
    """One file in degC among files in K: the values must be converted."""
    cubes = CubeList([_cube(2000), _cube(2001), _cube(2002)])
    cubes[1].units = "degC"
    for cube in cubes:
        cube.data[:] = 1.0
    result = concatenate_cubes(cubes)
    assert len(result) == 1
    assert result[0].units == "K"
    np.testing.assert_allclose(result[0].data[0, 0, 0], 1.0)
    np.testing.assert_allclose(result[0].data[12, 0, 0], 274.15)
    np.testing.assert_allclose(result[0].data[24, 0, 0], 1.0)


def test_incompatible_units_are_never_relabelled() -> None:
    """`K` and `m` under one `var_name` is not one variable; it must stay split."""
    cubes = CubeList([_cube(2000), _cube(2001)])
    cubes[1].units = "m"
    result = concatenate_cubes(cubes)
    assert len(result) == 2
    assert {str(cube.units) for cube in result} == {"K", "m"}


def test_a_real_calendar_difference_is_never_papered_over() -> None:
    """`standard` vs `noleap` (NESM3) is a different calendar, not a spelling."""
    cubes = CubeList([_cube(2000, calendar="standard"), _cube(2001, calendar="noleap")])
    result = concatenate_cubes(cubes)
    assert len(result) == 2


def test_gregorian_calendars_are_not_unified_before_1582() -> None:
    """Before the transition the two calendars are genuinely different."""
    first = _cube(2000, calendar="gregorian")
    second = _cube(2001, calendar="proleptic_gregorian")
    for cube in (first, second):
        coord = cube.coord("time")
        coord.units = Unit("days since 1500-01-01", calendar=coord.units.calendar)
    result = concatenate_cubes(CubeList([first, second]))
    assert len(result) == 2


def test_disagreeing_cube_standard_names_are_unified_by_majority() -> None:
    """IPSL-CM6A-LR labels `prw` two ways inside one run."""
    cubes = CubeList(
        [
            _cube(2000, var_name="prw", standard_name=None),
            _cube(2001, var_name="prw", standard_name=None),
            _cube(2002, var_name="prw", standard_name=None),
        ],
    )
    cubes[0].long_name = "Water Vapor Path"
    cubes[1].long_name = "Water Vapor Path"
    cubes[2].long_name = "Atmosphere Water Vapor Content"
    result = concatenate_cubes(cubes)
    assert len(result) == 1
    assert result[0].long_name == "Water Vapor Path"


# ---------------------------------------------------------------------------
# The loud failure
# ---------------------------------------------------------------------------


def test_a_variable_that_stays_split_is_reported() -> None:
    """The point of the module: never return a truncated record in silence."""
    messages: list[str] = []
    handle = logger.add(lambda message: messages.append(str(message)), level="WARNING")
    try:
        cubes = CubeList(
            [_cube(2000, calendar="standard"), _cube(2001, calendar="noleap")],
        )
        result = concatenate_cubes(cubes, source="some/leaf")
    finally:
        logger.remove(handle)

    assert len(result) == 2
    assert any("did not concatenate into a single cube" in m for m in messages)
    assert any("'tas'" in m and "some/leaf" in m for m in messages)


def test_two_timeless_fields_of_one_name_are_not_a_split_record() -> None:
    """A CMORized observation file carries `area` on two grids; not a warning."""
    messages: list[str] = []

    handle = logger.add(lambda message: messages.append(str(message)), level="WARNING")
    try:
        first = _cube(2000)
        second = _cube(2000)
        for cube in (first, second):
            cube.remove_coord("time")
        second.coord("latitude").points = np.array([-30.0, 30.0])
        warn_on_split_variables(CubeList([first[0], second[0]]))
    finally:
        logger.remove(handle)
    assert messages == []


def test_warn_on_split_variables_is_quiet_when_nothing_is_split() -> None:
    messages: list[str] = []
    handle = logger.add(lambda message: messages.append(str(message)), level="WARNING")
    try:
        warn_on_split_variables(CubeList([_cube(2000)]))
    finally:
        logger.remove(handle)
    assert messages == []


def test_normalise_coordinates_returns_the_same_list() -> None:
    cubes = CubeList([_cube(2000)])
    assert normalise_coordinates(cubes) is cubes


# ---------------------------------------------------------------------------
# Corner cases of the individual steps
# ---------------------------------------------------------------------------


def _warnings_of(cubes: CubeList, source: str = "") -> list[str]:
    messages: list[str] = []
    handle = logger.add(lambda message: messages.append(str(message)), level="WARNING")
    try:
        warn_on_split_variables(cubes, source)
    finally:
        logger.remove(handle)
    return messages


def test_float32_points_and_bounds_are_upcast_and_snapped() -> None:
    """The same grid written entirely in float32 in one file of the record."""
    points = np.array([-45.1, 45.1])
    bounds = np.array([[-90.0, 0.1], [0.1, 90.0]])
    cubes = [_cube(2000), _cube(2001)]
    single = cubes[0].coord("latitude")
    single.points = points.astype(np.float32)
    single.bounds = bounds.astype(np.float32)
    double = cubes[1].coord("latitude")
    double.points = points
    double.bounds = bounds
    assert single.points.dtype == np.float32
    assert not np.array_equal(single.points.astype(np.float64), points)
    assert _n_concatenated([c.copy() for c in cubes]) == 2

    result = concatenate_cubes(CubeList(cubes))

    assert len(result) == 1
    latitude = result[0].coord("latitude")
    assert latitude.points.dtype == np.float64
    assert latitude.bounds.dtype == np.float64
    # The float64 file is the reference: its exact values survive
    np.testing.assert_array_equal(latitude.points, points)
    np.testing.assert_array_equal(latitude.bounds, bounds)


def test_array_attributes_of_different_shape_are_dropped() -> None:
    """Comparing them raises inside numpy; that counts as 'not identical'."""
    cubes = CubeList(
        [
            _cube(2000, time_attributes={"stamp": np.array([1, 2]), "kept": "x"}),
            _cube(2001, time_attributes={"stamp": np.array([1, 2, 3]), "kept": "x"}),
        ],
    )
    assert not _equal(np.array([1, 2]), np.array([1, 2, 3]))
    assert _equal(np.array([1, 2]), np.array([1, 2]))
    assert not _equal(np.array([1, 2]), np.array([1, 3]))

    result = concatenate_cubes(cubes)

    assert len(result) == 1
    assert dict(result[0].coord("time").attributes) == {"kept": "x"}


def test_an_empty_time_coordinate_does_not_block_calendar_unification() -> None:
    empty = AuxCoord(
        np.array([], dtype=np.float64),
        standard_name="time",
        units=Unit("days since 2000-01-01", calendar="proleptic_gregorian"),
    )
    filled = AuxCoord(
        np.array([15.0, 45.0]),
        standard_name="time",
        units=Unit("days since 2000-01-01", calendar="standard"),
    )

    _unify_calendars([empty, filled])

    assert empty.units.calendar == "standard"
    assert filled.units.calendar == "standard"
    assert empty.units.origin == "days since 2000-01-01"
    np.testing.assert_array_equal(filled.points, [15.0, 45.0])


def test_calendars_of_non_time_coordinates_are_left_alone() -> None:
    latitude = AuxCoord([0.0], standard_name="latitude", units="degrees")
    time = AuxCoord(
        [15.0],
        standard_name="time",
        units=Unit("days since 2000-01-01", calendar="proleptic_gregorian"),
    )
    _unify_calendars([latitude, time])
    assert latitude.units == "degrees"
    assert time.units.calendar == "proleptic_gregorian"


def test_cubes_without_var_name_are_not_unified() -> None:
    """Sharing a standard_name does not make two cubes the same variable."""
    first = _cube(2000)
    second = _cube(2001)
    for cube in (first, second):
        cube.var_name = None
    second.units = "degC"
    second.long_name = "Something Else"

    normalise_coordinates(CubeList([first, second]))

    assert first.units == "K"
    assert second.units == "degC"
    assert first.long_name is None
    assert second.long_name == "Something Else"


def test_split_report_names_a_segment_without_time_axis() -> None:
    timeless = _cube(2001)[0]
    timeless.remove_coord("time")

    messages = _warnings_of(CubeList([_cube(2000), timeless]), source="a/leaf")

    (message,) = messages
    assert "Variable 'tas' in a/leaf did not concatenate" in message
    assert "2 segments (2000-01..2000-12, no time axis)" in message


def test_split_report_of_segments_that_would_concatenate() -> None:
    """Nothing is wrong with the cubes themselves: say so instead of guessing."""
    messages = _warnings_of(CubeList([_cube(2000), _cube(2001)]))

    (message,) = messages
    assert "Variable 'tas' did not concatenate" in message
    assert "(2000-01..2000-12, 2001-01..2001-12)" in message
    assert "Reason: unknown (they concatenate in isolation)" in message


def test_describe_split_reports_iris_reason() -> None:
    reason = _describe_split([_cube(2000), _cube(2001, calendar="noleap")])
    assert "failed to concatenate into a single cube" in reason
    assert "\n" not in reason


def test_describe_split_reports_unexpected_errors() -> None:
    # Not a ConcatenateError: iris refuses an empty list with a ValueError
    assert _describe_split([]) == "can't concatenate an empty CubeList"
