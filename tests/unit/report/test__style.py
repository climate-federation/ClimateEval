from __future__ import annotations

import pytest

from climateeval.report._style import (
    _TIER_ACCENT_FALLBACK,
    _TIER_ACCENT_FALLBACK_DARK,
    _TIER_ACCENTS,
    _TIER_ACCENTS_DARK,
    _base_var,
    _bias_colorscale_for,
    _colorscale_for,
    _hovmoller_colorscale_for,
    _tier_accent,
)


def _expected_style(light: tuple[str, str, str], dark: tuple[str, str, str]) -> str:
    return (
        f"--tier-ink:{light[0]};--tier-tint:{light[1]};--tier-line:{light[2]};"
        f"--tier-ink-d:{dark[0]};--tier-tint-d:{dark[1]};--tier-line-d:{dark[2]};"
    )


@pytest.mark.parametrize(
    ("var_id", "expected"),
    [("tas", "tas"), ("siconc_nh_map", "siconc"), ("ta_850", "ta"), ("", "")],
)
def test_base_var(var_id: str, expected: str) -> None:
    assert _base_var(var_id) == expected


@pytest.mark.parametrize(
    ("var_id", "expected"),
    [
        ("pr", "Greens"),  # exact id
        ("ta200", "Plasma"),  # exact id of a level variant
        ("siconc_nh_map", "Blues_r"),  # composite id: physical variable
        ("ua_tropics", "PuOr"),
        ("zg", "RdBu_r"),  # unknown: default
        ("zg_500", "RdBu_r"),
    ],
)
def test_colorscale_for(var_id: str, expected: str) -> None:
    assert _colorscale_for(var_id) == expected


@pytest.mark.parametrize(
    ("var_id", "expected"),
    [
        ("pr", "BrBG"),
        ("rlut", "RdBu"),
        ("rlut_tropics", "RdBu"),
        ("pr_15S15N", "BrBG"),
        ("ua", "RdBu_r"),
        ("ua_tropics", "RdBu_r"),
    ],
)
def test_hovmoller_colorscale_for(var_id: str, expected: str) -> None:
    assert _hovmoller_colorscale_for(var_id) == expected


@pytest.mark.parametrize(
    ("var_id", "expected"),
    [("pr", "BrBG"), ("pr_land", "BrBG"), ("tas", "RdBu_r"), ("tas_land", "RdBu_r")],
)
def test_bias_colorscale_for(var_id: str, expected: str) -> None:
    assert _bias_colorscale_for(var_id) == expected


@pytest.mark.parametrize(
    ("label", "num"),
    [
        ("Tier 1 Sanity Checks", 1),
        ("tier2_atmosphere_monthly", 2),
        ("My TIER   3 run", 3),
        ("Tier4", 4),
    ],
)
def test_tier_accent_known_tier(label: str, num: int) -> None:
    style, badge = _tier_accent(label)

    assert badge == f"T{num}"
    assert style == _expected_style(_TIER_ACCENTS[num], _TIER_ACCENTS_DARK[num])


def test_tier_accent_differs_between_tiers() -> None:
    styles = {_tier_accent(f"Tier {num}")[0] for num in (1, 2, 3, 4)}

    assert len(styles) == 4


def test_tier_accent_unknown_tier_number_keeps_badge_with_fallback_colours() -> None:
    style, badge = _tier_accent("Tier 12 Experimental")

    assert badge == "T12"
    assert style == _expected_style(_TIER_ACCENT_FALLBACK, _TIER_ACCENT_FALLBACK_DARK)


@pytest.mark.parametrize("label", ["Output", "", "Tier", "3 tiers"])
def test_tier_accent_without_tier_number(label: str) -> None:
    style, badge = _tier_accent(label)

    assert badge == "•"
    assert style == _expected_style(_TIER_ACCENT_FALLBACK, _TIER_ACCENT_FALLBACK_DARK)
