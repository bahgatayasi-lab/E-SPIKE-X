"""Verify public E-SPIKE-X artifacts without fitting or importing models."""
from pathlib import Path, PurePosixPath
import argparse
import ast
import hashlib
import json
import stat
import zipfile

ROOT = Path(__file__).resolve().parents[1]

def sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()

def archive_check(path, kind):
    with zipfile.ZipFile(path) as z:
        names = z.namelist()
        if len(names) != len(set(names)):
            raise ValueError("Duplicate archive member")
        for info in z.infolist():
            rel = PurePosixPath(info.filename)
            if rel.is_absolute() or ".." in rel.parts or "\\" in info.filename:
                raise ValueError("Unsafe archive path")
            if stat.S_ISLNK(info.external_attr >> 16):
                raise ValueError("Archive contains symlink")
        name = "SOURCE_MANIFEST.json" if kind == "S1" else "DATA_MANIFEST.json"
        records = json.loads(z.read(name))
        allowed = {"README.md", name, "SOURCE_ARCHIVES.json", "RELEASE_METADATA.json"}
        if set(names) != set(records) | allowed:
            raise ValueError("Unexpected or missing archive members")
        for rel, rec in records.items():
            raw = z.read(rel)
            if len(raw) != rec["bytes"] or hashlib.sha256(raw).hexdigest() != rec["sha256"]:
                raise ValueError("Payload identity mismatch: " + rel)
            if rel.endswith(".py"):
                ast.parse(raw.decode("utf-8-sig"), filename=rel)
        return len(records)

def check(root=ROOT, assets=None):
    root = Path(root)
    release = json.loads((root/"releases/v0.19.0.json").read_text())
    figures = json.loads((root/"FIGURE_MANIFEST.json").read_text())
    for rel, rec in figures["files"].items():
        f = root/rel
        if not f.is_file() or sha256(f) != rec["sha256"]:
            raise ValueError("Figure source/input mismatch: " + rel)
    if len(release["assets"]) != 2:
        raise ValueError("Expected S1 and D1")
    validated = {}
    if assets is not None:
        for kind, item in release["assets"].items():
            p = Path(assets)/item["name"]
            if not p.is_file() or p.stat().st_size != item["bytes"] or sha256(p) != item["sha256"]:
                raise ValueError("Release asset mismatch: " + kind)
            count = archive_check(p, kind)
            if count != item["manifested_files"]:
                raise ValueError("Wrong manifested payload count")
            validated[kind] = count
    return {"status":"passed","release":release["tag"],
            "figure_source_and_input_files":len(figures["files"]),
            "validated_archive_payloads":validated,
            "scope":"source/packaging integrity only; no new model or simulation execution"}

if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--assets", type=Path)
    args = p.parse_args()
    print(json.dumps(check(assets=args.assets), indent=2))
