"""Hand-built report tables in the documented output schema.

Shared by the figure and HTML tests of the report package: small
``raw_output`` / ``metrics`` / ``variables`` / ``data_sources`` frames whose
values are simple enough to predict every plotted number by hand.
"""

from __future__ import annotations

from collections.abc import Mapping
from html.parser import HTMLParser
from typing import TYPE_CHECKING

import ibis
import numpy as np
import pandas as pd

if TYPE_CHECKING:
    from collections.abc import Sequence
    from pathlib import Path

MINUS = "\N{MINUS SIGN}"  # the minus sign the report uses in "model - reference" labels
DELTA = "\N{GREEK CAPITAL LETTER DELTA}"

VARIABLES_DF = pd.DataFrame(
    [
        {
            "id": "tas",
            "var_name": "tas",
            "long_name": "Near-Surface Air Temperature",
            "standard_name": "air_temperature",
            "units": "K",
        },
        {
            "id": "pr",
            "var_name": "pr",
            "long_name": "Precipitation",
            "standard_name": "precipitation_flux",
            "units": "mm day-1",
        },
        {
            "id": "ta",
            "var_name": "ta",
            "long_name": "Air Temperature",
            "standard_name": "air_temperature",
            "units": "K",
        },
        {
            "id": "ua",
            "var_name": "ua",
            "long_name": "Eastward Wind",
            "standard_name": "eastward_wind",
            "units": "m s-1",
        },
    ],
)

#: {data_id: (data_type, values)}
Datasets = Mapping[str, tuple[str, object]]


def line_frame(
    coord: str,
    xs: Sequence[object],
    datasets: Datasets,
    var: str = "tas",
) -> pd.DataFrame:
    """Rows of a 1-D diagnostic: one row per (dataset, coordinate value).

    ``datasets`` maps a data_id to ``(data_type, values)`` with one value per
    entry of ``xs``; ``None`` stands for a missing (NaN) value.
    """
    rows = [
        {
            "data_id": data_id,
            "data_type": data_type,
            coord: x,
            var: np.nan if value is None else float(value),
        }
        for data_id, (data_type, values) in datasets.items()
        for x, value in zip(xs, values, strict=True)  # type: ignore[call-overload]
    ]
    return pd.DataFrame(rows, columns=["data_id", "data_type", coord, var])


def grid_frame(  # noqa: PLR0913
    row_coord: str,
    row_vals: Sequence[object],
    col_coord: str,
    col_vals: Sequence[object],
    datasets: Datasets,
    var: str = "tas",
) -> pd.DataFrame:
    """Rows of a 2-D diagnostic from one ``[row, col]`` array per dataset."""
    rows = []
    for data_id, (data_type, values) in datasets.items():
        arr = np.asarray(values, dtype=float)
        assert arr.shape == (len(row_vals), len(col_vals))
        rows += [
            {
                "data_id": data_id,
                "data_type": data_type,
                row_coord: row,
                col_coord: col,
                var: arr[i, j],
            }
            for i, row in enumerate(row_vals)
            for j, col in enumerate(col_vals)
        ]
    return pd.DataFrame(
        rows,
        columns=["data_id", "data_type", row_coord, col_coord, var],
    )


def scalar_frame(datasets: Datasets, var: str = "tas") -> pd.DataFrame:
    """Rows of a 0-D diagnostic: ``{data_id: (data_type, value)}``."""
    return pd.DataFrame(
        [
            {
                "data_id": data_id,
                "data_type": data_type,
                var: np.nan if value is None else float(value),  # type: ignore[arg-type]
            }
            for data_id, (data_type, value) in datasets.items()
        ],
        columns=["data_id", "data_type", var],
    )


def histogram_frame(
    centers: Sequence[float],
    datasets: Datasets,
    var: str = "pr",
) -> pd.DataFrame:
    """Rows of a Histogram diagnostic: bin centres plus ``density_<var>``."""
    rows = [
        {
            "data_id": data_id,
            "data_type": data_type,
            var: center,
            f"density_{var}": np.nan if value is None else float(value),
        }
        for data_id, (data_type, values) in datasets.items()
        for center, value in zip(centers, values, strict=True)  # type: ignore[call-overload]
    ]
    return pd.DataFrame(
        rows,
        columns=["data_id", "data_type", var, f"density_{var}"],
    )


def metrics_frame(
    rows: Sequence[tuple[str, str, str, float]],
) -> pd.DataFrame:
    """Build a metrics table from ``(var_id, data_id, reference_data_id, rmse)``."""
    return pd.DataFrame(
        [
            {
                "var_id": var_id,
                "weighted_rmse": rmse,
                "weighted_pearsonr": 1.0 - rmse / 10.0,
                "weighted_emd": rmse / 2.0,
                "data_id": data_id,
                "reference_data_id": ref_id,
            }
            for var_id, data_id, ref_id, rmse in rows
        ],
    )


def data_sources_frame(rows: Sequence[tuple[str, str, str, str]]) -> pd.DataFrame:
    """Build a data_sources table from ``(id, name, institute, references)``."""
    return pd.DataFrame(
        [
            {
                "id": id_,
                "name": name,
                "category": "test",
                "institute": institute,
                "exp": "",
                "variant": "",
                "references": references,
            }
            for id_, name, institute, references in rows
        ],
    )


def write_database(
    db_path: Path,
    diagnostics: Mapping[str, Mapping[str, pd.DataFrame]],
) -> Path:
    """Write ``{diagnostic: {table: frame}}`` as a suite-shaped DuckDB file.

    One attached database per diagnostic, as ``Suite.get_database`` produces
    (see docs/output-schema.md).
    """
    conn = ibis.duckdb.connect(db_path)
    for diag_name, tables in diagnostics.items():
        conn.create_database(diag_name)
        for table_name, frame in tables.items():
            conn.create_table(table_name, frame, database=diag_name)
    conn.disconnect()
    return db_path


_VOID_TAGS = frozenset(
    {"meta", "input", "br", "hr", "img", "link", "area", "base", "col", "wbr"},
)


class PageParser(HTMLParser):
    """Parse a report page, checking that every opened element is closed.

    Collects what the tests look at: elements by tag (attribute dicts), the
    text of every element that carries an ``id`` or a ``class``, and the body
    of each ``<script>``.
    """

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.stack: list[tuple[str, dict[str, str]]] = []
        self.errors: list[str] = []
        self.elements: list[tuple[str, dict[str, str]]] = []
        self.scripts: list[tuple[dict[str, str], str]] = []
        self.text_by_id: dict[str, str] = {}
        self.text_by_class: dict[str, list[str]] = {}
        self._open_text: list[list[str]] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        attr_dict = {key: value or "" for key, value in attrs}
        self.elements.append((tag, attr_dict))
        if tag in _VOID_TAGS:
            return
        self.stack.append((tag, attr_dict))
        self._open_text.append([])

    def handle_startendtag(
        self,
        tag: str,
        attrs: list[tuple[str, str | None]],
    ) -> None:
        self.elements.append((tag, {key: value or "" for key, value in attrs}))

    def handle_endtag(self, tag: str) -> None:
        if tag in _VOID_TAGS:
            return
        if not self.stack or self.stack[-1][0] != tag:
            open_tag = self.stack[-1][0] if self.stack else None
            self.errors.append(f"</{tag}> closes <{open_tag}> at {self.getpos()}")
            return
        _, attrs = self.stack.pop()
        text = "".join(self._open_text.pop())
        if self._open_text:
            self._open_text[-1].append(text)
        if tag == "script":
            self.scripts.append((attrs, text))
        if "id" in attrs:
            self.text_by_id[attrs["id"]] = text
        for cls in attrs.get("class", "").split():
            self.text_by_class.setdefault(cls, []).append(text)

    def handle_data(self, data: str) -> None:
        if self._open_text:
            self._open_text[-1].append(data)

    def with_class(self, cls: str, tag: str | None = None) -> list[dict[str, str]]:
        """Attribute dicts of the elements carrying CSS class ``cls``."""
        return [
            attrs
            for name, attrs in self.elements
            if cls in attrs.get("class", "").split() and tag in (None, name)
        ]

    def by_id(self, element_id: str) -> dict[str, str]:
        """Attribute dict of the single element with this id."""
        (found,) = [
            attrs for _, attrs in self.elements if attrs.get("id") == element_id
        ]
        return found


def parse_page(html: str) -> PageParser:
    """Parse ``html`` and fail when its elements are not properly nested."""
    parser = PageParser()
    parser.feed(html)
    parser.close()
    assert not parser.errors, parser.errors[:5]
    assert not parser.stack, [tag for tag, _ in parser.stack]
    return parser
