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
#: Maps have one row per dataset: keep the first three rows.
MAX_HEIGHT = {"tier2-map": 775}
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


#: Steps of the GIF: (suite, diagnostic, variable)
TOUR = [
    ("Tier1_sanity_checks", "timeseries", "tas"),
    ("Tier2_atmosphere_monthly", "map", "tas"),
    ("Tier2_atmosphere_monthly", "map", "pr"),
    ("Tier2_atmosphere_monthly", "zonal_profile", "ta"),
    ("Tier2_sea_ice_monthly", "map", "siconc_nh_map_sep"),
    ("Tier2_ocean_amoc", "amoc_profile", "msftmz"),
    ("Tier3_dynamics", "QBO", "ua"),
    ("Tier3_dynamics", "Hovmoller", "rlut"),
]
TOUR_SIZE = (960, 600)
TOUR_SECONDS = 2.0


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
        self.page.mouse.move(0, 0)  # no hover effects
        self.page.wait_for_load_state("networkidle")
        self.page.wait_for_function(
            "() => ![...document.querySelectorAll('.plot-loading')]"
            ".some(e => e.offsetParent)",
            timeout=900_000,  # the server builds all variables of a diagnostic
        )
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
        # Figures are only drawn when they are scrolled into view
        self.page.locator(card).evaluate("e => e.scrollIntoView({block: 'start'})")
        self.settle()
        return card


def save(png: bytes, path: Path, colors: int = 256) -> None:
    """Save a screenshot with a reduced palette, which keeps the repository small."""
    image = Image.open(io.BytesIO(png)).convert("RGB")
    image = image.crop((0, 0, image.width, MAX_HEIGHT.get(path.stem, image.height)))
    image.quantize(colors, dither=Image.Dither.NONE).save(path, optimize=True)
    print(f"{path}: {path.stat().st_size / 1024:.0f} KB")


def save_tour(report: Report, path: Path) -> None:
    """Save a GIF that walks through the tiers and ends in the dark theme."""
    page = report.page
    page.click(".sidebar-item[data-section='leaderboard']")
    page.get_by_role("heading", name="Leaderboard").scroll_into_view_if_needed()
    report.settle()
    shots = [page.screenshot()]
    for plot in TOUR:
        if plot[0] in report.sections:
            report.select(*plot)
            shots.append(page.screenshot())
    page.click("[data-theme-pref='dark']")
    report.settle()
    shots.append(page.screenshot())
    page.click("[data-theme-pref='light']")
    frames = [
        Image.open(io.BytesIO(shot))
        .convert("RGB")
        .resize(TOUR_SIZE, Image.Resampling.LANCZOS)
        .quantize(128, dither=Image.Dither.NONE)
        for shot in shots
    ]
    frames[0].save(
        path,
        save_all=True,
        append_images=frames[1:],
        duration=int(TOUR_SECONDS * 1000),
        loop=0,
        optimize=True,
    )
    print(f"{path}: {len(frames)} frames, {path.stat().st_size / 1024:.0f} KB")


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
        page.set_viewport_size({"width": SIZE["width"], "height": 1600})
        for name, plot in PLOTS.items():
            if plot[0] not in report.sections:
                print(f"{name}: no {plot[0]} in this report")
                continue
            card = report.select(*plot)
            save(page.locator(card).screenshot(), args.outdir / f"{name}.png")
        page.set_viewport_size(SIZE)
        save_tour(report, args.outdir / "report-tour.gif")
        browser.close()


if __name__ == "__main__":
    main()
