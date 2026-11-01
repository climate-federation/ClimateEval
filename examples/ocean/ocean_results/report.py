from pathlib import Path
from climateeval.report import generate_portable_html

results = Path(".").expanduser()
dbs = [results / f for f in ("seaice.ddb", "ocean_ohc.ddb",
                             "ocean_sst.ddb", "ocean_amoc.ddb")]
html = generate_portable_html(dbs, offline=True, model_name="MPI-ESM1-2-LR")
(results / "report.html").write_text(html)
