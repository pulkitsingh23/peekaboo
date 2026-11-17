"""Bundle ntl/*.py + kernels/<name>/main.py into single-file Kaggle scripts.

    python tools/build_kernels.py            # build all -> build/<name>/{<name>.py, kernel-metadata.json}
    python tools/build_kernels.py k1_tfidf_svc

kernels/<name>/kernel.json holds the Kaggle metadata minus id/code_file/kernel_type.
"""
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
USER = "coderhqxg50"
MODULES = ["common", "embed", "svc", "head", "lora", "blend", "pipelines"]  # dependency order
IMPORT_RE = re.compile(r"^\s*(from ntl(\.\w+)? import .*|import ntl(\.\w+)?.*)$")


def strip(src):
    return "\n".join(l for l in src.splitlines() if not IMPORT_RE.match(l))


def build(name):
    kdir = ROOT / "kernels" / name
    meta = json.loads((kdir / "kernel.json").read_text())
    parts = [f'"""{name} - bundled by tools/build_kernels.py from ntl/ + kernels/{name}/main.py. Do not edit."""']
    for m in MODULES:
        parts.append(f"# {'=' * 30} ntl/{m}.py\n" + strip((ROOT / "ntl" / f"{m}.py").read_text(encoding="utf-8")))
    parts.append(f"# {'=' * 30} kernels/{name}/main.py\n" + strip((kdir / "main.py").read_text(encoding="utf-8")))
    out = ROOT / "build" / name
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{name}.py").write_text("\n\n".join(parts) + "\n", encoding="utf-8")
    meta.update({"id": f"{USER}/{meta.pop('slug')}", "code_file": f"{name}.py", "language": "python",
                 "kernel_type": "script", "is_private": True})
    if meta.get("enable_gpu") and not meta.get("machine_shape"):
        meta["machine_shape"] = "NvidiaTeslaT4"  # GPU T4 x2
    (out / "kernel-metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    compile((out / f"{name}.py").read_text(encoding="utf-8"), name, "exec")
    print(f"built build/{name}  ->  {meta['id']}")


if __name__ == "__main__":
    names = sys.argv[1:] or sorted(p.name for p in (ROOT / "kernels").iterdir() if (p / "main.py").exists())
    for n in names:
        build(n)
