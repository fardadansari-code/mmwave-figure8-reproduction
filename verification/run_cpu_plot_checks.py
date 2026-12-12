"""Execute the delivered notebook's nonexperimental plot/storage route without Torch/data/Drive."""
import contextlib
import io
import json
import os
from pathlib import Path
import tempfile

os.environ["MPLBACKEND"]="Agg"
root=Path(__file__).resolve().parents[1]
notebook=json.loads((root/"reproduce_figure8.ipynb").read_text(encoding="utf-8"))
namespace={};log=io.StringIO()
with tempfile.TemporaryDirectory(prefix="figure8_cpu_fixture_") as temporary:
    with contextlib.redirect_stdout(log):
        for cell in notebook["cells"]:
            if cell["cell_type"]!="code":continue
            exec(compile("".join(cell["source"]),cell["id"],"exec"),namespace)
            if cell["id"]=="s8-controls":
                namespace["C8CFG"]["execution"]["mode"]="plot"
                namespace["C8CFG"]["drive"]["enabled"]=False
                namespace["C8CFG"]["paths"]["local_root"]=temporary
                namespace["T8_LOCKED_MODE"]="plot"
    assert namespace["STAGE8_UNIT_REPORT"]["status"]=="PASS_TINY_STORAGE_CONTROL_FIXTURES_ONLY"
    assert namespace["STAGE7_UNIT_REPORT"]["status"]=="PASS_MATHEMATICAL_PLOTTING_FIXTURES_ONLY"
    assert namespace["STAGE7_EXPORTS"]["status"]=="PENDING_EXPERIMENTAL_EXECUTION"
    assert not list(Path(temporary).rglob("figure8_reproduced.png"))
print(json.dumps({"status":"CPU_STORAGE_AND_PLOTTING_FIXTURES_PASS","storage_checks":namespace["STAGE8_UNIT_REPORT"]["checks"],
                  "plot_checks":namespace["STAGE7_UNIT_REPORT"]["checks"],
                  "scope":"Only deterministic fixtures; no original data, Torch/GPU, Drive authentication or research experiment."},indent=2))
