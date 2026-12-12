"""Standard-library verification of an extracted project package."""
import hashlib
import json
from pathlib import Path

def verify(root):
    root=Path(root).resolve()
    manifest=json.loads((root/"package_manifest.json").read_text(encoding="utf-8"))
    for relative,info in manifest["files"].items():
        path=(root/relative).resolve()
        if root not in path.parents or not path.is_file():raise ValueError("Missing/unsafe packaged file: "+relative)
        if path.stat().st_size!=info["bytes"] or hashlib.sha256(path.read_bytes()).hexdigest()!=info["sha256"]:
            raise ValueError("Package checksum mismatch: "+relative)
    notebook=json.loads((root/"reproduce_figure8.ipynb").read_text(encoding="utf-8"))
    code=[c for c in notebook["cells"] if c["cell_type"]=="code"]
    for cell in code:compile("".join(cell["source"]),cell["id"],"exec")
    return {"status":"PACKAGE_CHECKSUMS_AND_COMPILATION_PASS","files":len(manifest["files"]),"code_cells":len(code),
            "scope":"No dependencies, Drive, data, GPU or experiments executed."}

if __name__=="__main__":print(json.dumps(verify(Path(__file__).resolve().parents[1]),indent=2))
