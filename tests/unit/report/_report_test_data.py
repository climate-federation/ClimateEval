"""Hand-built result tables and databases shared by the report unit tests."""

from __future__ import annotations

from typing import TYPE_CHECKING

import ibis
import numpy as np
import pandas as pd

if TYPE_CHECKING:
    from pathlib import Path

MODEL = "MODEL"
REFERENCE = "ERA5"
OTHER = "OTHER"

_DATASETS = {MODEL: "to_benchmark", REFERENCE: "reference", OTHER: "other"}
_OFFSETS = {MODEL: 1.0, REFERENCE: 0.0, OTHER: 2.0}


def metrics_table(
    rows: list[tuple[str, str, float]],
    metric: str = "weighted_emd",
) -> pd.DataFrame:
    """Metrics table with one metric column from (data_id, var_id, value) rows."""
    return pd.DataFrame(
        {
            "var_id": [var_id for _, var_id, _ in rows],
            "data_id": [data_id for data_id, _, _ in rows],
            metric: [float(value) for _, _, value in rows],
        },
    )


def write_database(
    path: Path,
    diagnostics: dict[str, dict[str, pd.DataFrame]],
) -> Path:
    """Write tables in the layout of ``Suite.get_database`` (one db per diagnostic)."""
    connection = ibis.connect(f"duckdb://{path}")
    try:
        for diag_name, tables in diagnostics.items():
            connection.create_database(diag_name)
            for table_name, table in tables.items():
                connection.create_table(table_name, table, database=diag_name)
    finally:
        connection.disconnect()
    return path


def _variables() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "id": ["tas", "pr"],
            "long_name": ["Near-Surface Air Temperature", "Precipitation"],
            "units": ["K", "kg m-2 s-1"],
        },
    )


def _data_sources() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "id": [MODEL, REFERENCE, OTHER],
            "name": ["My Model", "ERA5 reanalysis", "Other Model"],
            "category": ["model", "reanalysis", "CMIP6"],
        },
    )


def _metrics(
    rmse: tuple[float, float],
    pearsonr: tuple[float, float],
    emd: tuple[float, float],
) -> pd.DataFrame:
    """Metrics of ``tas`` for (MODEL, OTHER) against the reference."""
    return pd.DataFrame(
        {
            "var_id": ["tas", "tas"],
            "weighted_rmse": list(rmse),
            "weighted_pearsonr": list(pearsonr),
            "weighted_emd": list(emd),
            "data_id": [MODEL, OTHER],
            "reference_data_id": [REFERENCE, REFERENCE],
        },
    )


def _map_raw() -> pd.DataFrame:
    rows = [
        {
            "data_id": data_id,
            "data_type": data_type,
            "latitude": lat,
            "longitude": lon,
            "tas": 280.0 + _OFFSETS[data_id] + lat / 10.0,
        }
        for data_id, data_type in _DATASETS.items()
        for lat in (-30.0, 0.0, 30.0)
        for lon in (0.0, 90.0, 180.0, 270.0)
    ]
    return pd.DataFrame(rows)


def _annual_cycle_raw() -> pd.DataFrame:
    rows = [
        {
            "data_id": data_id,
            "data_type": data_type,
            "month_number": month,
            "tas": 280.0 + _OFFSETS[data_id] + month,
            "pr": np.nan,  # a suite variable without any data
        }
        for data_id, data_type in _DATASETS.items()
        for month in range(1, 13)
    ]
    return pd.DataFrame(rows)


def _histogram_raw() -> pd.DataFrame:
    rows = [
        {
            "data_id": data_id,
            "data_type": data_type,
            "tas": 270.0 + 10.0 * bin_idx,
            "density_tas": 0.1 * (bin_idx + 1) + 0.01 * _OFFSETS[data_id],
        }
        for data_id, data_type in _DATASETS.items()
        for bin_idx in range(4)
    ]
    return pd.DataFrame(rows)


def demo_diagnostics() -> dict[str, dict[str, pd.DataFrame]]:
    """Return a small tier: three plottable diagnostics plus the awkward cases.

    - ``map``, ``annual_cycle``, ``histogram``: plottable, ``tas`` only.
    - ``performance_metrics``: metrics only, no ``raw_output``.
    - ``lonely``: a coordinate set no figure type matches (``Unknown``).
    - ``all_nan``: ``raw_output`` whose only variable holds no data.
    """
    all_nan = _annual_cycle_raw().drop(columns="tas")
    lonely = pd.DataFrame(
        {
            "data_id": [MODEL, MODEL],
            "data_type": ["to_benchmark", "to_benchmark"],
            "longitude": [0.0, 180.0],
            "tas": [280.0, 281.0],
        },
    )
    return {
        "map": {
            "raw_output": _map_raw(),
            "metrics": _metrics(rmse=(1.0, 2.0), pearsonr=(0.9, 0.5), emd=(1.0, 3.0)),
            "variables": _variables(),
            "data_sources": _data_sources(),
        },
        "annual_cycle": {
            "raw_output": _annual_cycle_raw(),
            "metrics": _metrics(rmse=(2.0, 1.0), pearsonr=(0.8, 0.6), emd=(1.0, 3.0)),
            "variables": _variables(),
            "data_sources": _data_sources(),
        },
        "histogram": {
            "raw_output": _histogram_raw(),
            "variables": _variables(),
        },
        "performance_metrics": {
            "metrics": _metrics(rmse=(5.0, 6.0), pearsonr=(0.1, 0.2), emd=(7.0, 8.0)),
        },
        "lonely": {"raw_output": lonely, "variables": _variables()},
        "all_nan": {"raw_output": all_nan, "variables": _variables()},
    }
