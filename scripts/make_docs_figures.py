"""Make the screenshots and the GIF of the documentation.

Opens a running report server in a headless Chromium. It needs the databases of
`showcase_all_tiers.py` and two packages that are not in the Pixi environment
(Playwright and Pillow), so use a separate environment for this script:

    python -m venv venv && venv/bin/pip install playwright pillow
    venv/bin/playwright install chromium

    python report.py showcase_output/Tier*.ddb --model MPI-ESM1-2-LR --no-browser &
    venv/bin/python scripts/make_docs_figures.py http://127.0.0.1:8765 docs/images
"""

from __future__ import annotations

import argparse
import io
from pathlib import Path

from PIL import Image
from playwright.sync_api import Page, sync_playwright

SIZE = {"width": 1440, "height": 900}
#: File name -> (suite, diagnostic, variable)
PLOTS = {
    "tier1-timeseries": ("Tier1_sanity_checks", "timeseries", "asr"),
    "tier2-map": ("Tier2_atmosphere_monthly", "map", "pr"),
    "tier2-zonal-profile": ("Tier2_atmosphere_monthly", "zonal_profile", "ta"),
    "tier2-annual-cycle": ("Tier2_sea_ice_monthly", "annual_cycle", "siconc_nh"),
    "tier2-depth-profile": ("Tier2_ocean_amoc", "amoc_profile", "msftmz"),
    "tier3-hovmoller": ("Tier3_dynamics", "Hovmoller", "pr"),
    "tier3-qbo": ("Tier3_dynamics", "QBO", "ua"),
    "tier3-scalar": ("Tier3_ecs", "ecs", None),
}


class Report:
    """The report in a browser page."""

    def __init__(self, page: Page, url: str) -> None:
        self.page = page
        page.goto(url)
        page.wait_for_selector("#scoreboard-graph .main-svg, .scoreboard-wrap .main-svg")
        self.settle()
        # The toolbar of a tier names its database
        self.sections = {
            name.get_attribute("title").removesuffix(".ddb"): name.evaluate(
                "e => e.closest('.content-toolbar').id"
            ).removeprefix("toolbar-")
            for name in page.query_selector_all(".toolbar-db")
        }

    def settle(self, milliseconds: int = 700) -> None:
        """Wait until all requested figures are drawn."""
        self.page.wait_for_load_state("networkidle")
        self.page.wait_for_timeout(milliseconds)

    def open(self, suite: str) -> str:
        """Open the panel of a suite and return its selector."""
        section = self.sections[suite]
        self.page.click(f".sidebar-item[data-section='{section}']")
        self.settle()
        return f"#panel-{section}"

    def select(self, suite: str, diagnostic: str, variable: str | None) -> str:
        """Show one variable of a diagnostic and return the selector of its card."""
        card = f"{self.open(suite)} .diag-section[data-diag='{diagnostic}']"
        if variable:
            self.page.click(f"{card} .var-pill[data-var='{variable}']")
        self.settle()
        return card


def save(png: bytes, path: Path, colors: int = 128) -> None:
    """Save a screenshot with a reduced palette, which keeps the repository small."""
    image = Image.open(io.BytesIO(png)).convert("RGB")
    image.quantize(colors, dither=Image.Dither.NONE).save(path, optimize=True)
    print(f"{path}: {path.stat().st_size / 1024:.0f} KB")


def main() -> None:
    """Make all images."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("url")
    parser.add_argument("outdir", type=Path)
    parser.add_argument("--chromium", help="Path of the Chromium executable.")
    args = parser.parse_args()
    args.outdir.mkdir(parents=True, exist_ok=True)
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch(executable_path=args.chromium)
        page = browser.new_page(viewport=SIZE, color_scheme="light")
        report = Report(page, args.url)
        save(page.screenshot(), args.outdir / "leaderboard.png")
        for name, plot in PLOTS.items():
            if plot[0] not in report.sections:
                print(f"{name}: no {plot[0]} in this report")
                continue
            card = report.select(*plot)
            save(page.locator(card).screenshot(), args.outdir / f"{name}.png")
        browser.close()


if __name__ == "__main__":
    main()
