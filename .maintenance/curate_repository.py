"""Build a source-only research tree without changing scientific source bytes.

Writes only to a new destination. No model execution, network access or input edits.
"""
from pathlib import Path, PurePosixPath
import argparse
import hashlib
import json
import shutil
import zipfile

BASE = "cf7f68bfc5e7be5df9ec62906ca2592b5310e578"
ARCHIVES = {
    "v06_external_gate_execution.zip": "57102c389e76ceab4e948cb15dfc1ab72704b9ea7624b6559c43ff1a5acceb1e",
    "v07_visual_controls_execution.zip": "9d5b704906e4eb2751b59f7177b14a1170bfbdc04e8ef19c1fcc5bca31a7e5c6",
    "v08_pv_bess_execution_v081.zip": "4eaf898c633cc3c86d92ff98d109ddcb8df1ec80d40a5896125ac84d2aa8fc81",
    "v11_1_temporal_confirmation_execution.zip": "f571ad6b41cb5b5db1c3deeb0e026054ef755861df18ad94db9fcd8494f29818",
}
PREFIXES = {
    "v06_external_gate_execution.zip": "E_SPIKE_X_External_Benchmarks_v0_6/",
    "v07_visual_controls_execution.zip": "E_SPIKE_X_Stage_v0_7/",
    "v08_pv_bess_execution_v081.zip": "E_SPIKE_X_PV_BESS_v0_8_1/",
    "v11_1_temporal_confirmation_execution.zip": "",
}

def sha(raw):
    return hashlib.sha256(raw).hexdigest()

def read_archives(source):
    result = {}
    for name, expected in ARCHIVES.items():
        path = source / "reproducibility/source_archives" / name
        if sha(path.read_bytes()) != expected:
            raise ValueError("Archive identity mismatch: " + name)
        with zipfile.ZipFile(path) as z:
            if z.testzip() is not None:
                raise ValueError("Archive CRC mismatch: " + name)
            if len(z.namelist()) != len(set(z.namelist())):
                raise ValueError("Duplicate archive entries")
            members = {}
            for n in z.namelist():
                pp = PurePosixPath(n)
                if pp.is_absolute() or ".." in pp.parts or "\\" in n:
                    raise ValueError("Unsafe archive path")
                if n.endswith("/"):
                    continue
                prefix = PREFIXES[name]
                if not n.startswith(prefix):
                    raise ValueError("Unexpected archive root")
                members[n[len(prefix):]] = (n, z.read(n))
            result[name] = members
    return result

def build(source, destination):
    source, destination = Path(source).resolve(), Path(destination).resolve()
    if destination.exists():
        raise FileExistsError("Destination must be new: " + str(destination))
    if source == destination or source in destination.parents:
        raise ValueError("Destination must be separate from source")
    packages = read_archives(source)
    destination.mkdir(parents=True)
    manifest = {"source_snapshot": BASE,
                "scope": "unchanged scientific source bytes; reorganized source-only tree",
                "archive_sha256": ARCHIVES, "files": {}}

    def put(rel, raw, origin):
        pp = PurePosixPath(rel)
        if pp.is_absolute() or ".." in pp.parts:
            raise ValueError("Unsafe destination")
        q = destination / rel
        if q.exists():
            raise ValueError("Duplicate output: " + rel)
        q.parent.mkdir(parents=True, exist_ok=True)
        q.write_bytes(raw)
        manifest["files"][rel] = {"sha256": sha(raw), "bytes": len(raw), "origin": origin}

    def select(archive, predicate, target):
        for rel, (member, raw) in packages[archive].items():
            if predicate(rel):
                put(target + "/" + rel, raw, archive + "::" + member)

    # Keep only executable sources, tests and technical protocols. No drafts/reports.
    tech06 = {"docs/PROTOCOL.md", "docs/SOURCE_MAPPING.md", "docs/REFERENCES.bib",
              "docs/source_file_provenance.json"}
    select("v06_external_gate_execution.zip",
           lambda r: (r.endswith(".py") and r.startswith(("code/", "legacy_v03/", "tests/"))) or r in tech06,
           "workflows/benchmarks")
    select("v07_visual_controls_execution.zip",
           lambda r: (r.endswith(".py") and r.startswith(("code/", "tests/", "vendor_v06/code/", "vendor_v06/legacy_v03/", "vendor_v06/tests/")))
                     or r == "docs/PROTOCOL.md" or
                     (r.startswith("vendor_v06/") and r[len("vendor_v06/"):] in tech06),
           "workflows/visual_controls")
    select("v11_1_temporal_confirmation_execution.zip",
           lambda r: (r.endswith(".py") and r.startswith(("code/", "tests/", "vendor/", "vendor_v07/")))
                     or r.startswith("docs/") or r == "requirements.txt",
           "workflows/temporal_forecasting")
    for rel, (member, raw) in packages["v11_1_temporal_confirmation_execution.zip"].items():
        if rel.startswith("vendor/legacy_v03/") and rel.endswith(".py"):
            name = PurePosixPath(rel).name
            put("workflows/training/code/" + name, raw,
                "v11_1_temporal_confirmation_execution.zip::" + member)

    additions = source / ".maintenance/source_additions"
    for name, blob in {
        "run_image_campaign.py": "d29da3e5eb182cb76ccb1a09843b73a5300fc1d7",
        "run_baselines.py": "e205362914dca24cdcc96fa20b8f5fe029220833",
    }.items():
        raw = (additions / name).read_bytes()
        got = hashlib.sha1(b"blob " + str(len(raw)).encode() + b"\0" + raw).hexdigest()
        if got != blob:
            raise ValueError("Original training driver changed: " + name)
        put("workflows/training/code/" + name, raw,
            "E_SPIKE_X_Revised_Training_v0_3.zip::code/" + name)

    old = source / "reproducibility/v13_temporal_pv_bess"
    for sub in ["code", "tests", "reference"]:
        for f in sorted((old / sub).rglob("*")):
            if f.is_file():
                rel = f.relative_to(old).as_posix()
                put("workflows/pv_bess/" + rel, f.read_bytes(), "git:" + BASE + ":" + str(f.relative_to(source)))
    for src, dest in [("requirements.txt", "requirements.txt"), ("PROTOCOL.md", "docs/PROTOCOL.md")]:
        put("workflows/pv_bess/" + dest, (old / src).read_bytes(), "git:" + BASE + ":reproducibility/v13_temporal_pv_bess/" + src)
    put("workflows/pv_bess/docs/READ_RESULTS.md", (additions / "READ_RESULTS.md").read_bytes(),
        "E_SPIKE_X_Temporal_PV_BESS_v0_13.zip::docs/READ_RESULTS.md")
    select("v08_pv_bess_execution_v081.zip",
           lambda r: (r.endswith(".py") and r.startswith(("code/", "tests/"))) or r in {"requirements.txt", "docs/PROTOCOL.md"},
           "workflows/pv_bess/vendor/v081")
    shutil.copyfile(source / "LICENSE", destination / "LICENSE")
    for f in sorted((source / ".maintenance/site").rglob("*")):
        if f.is_file():
            rel = f.relative_to(source / ".maintenance/site")
            q = destination / rel
            if q.exists():
                raise ValueError("Template overwrites original source: " + str(rel))
            q.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(f, q)
    (destination / "SOURCE_MANIFEST.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    print(json.dumps({"output": str(destination), "retained_source_files": len(manifest["files"]),
                      "python_files": sum(p.endswith(".py") for p in manifest["files"]),
                      "source_bytes": sum(v["bytes"] for v in manifest["files"].values()),
                      "scientific_sources_modified": 0}, indent=2))
    return manifest

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", type=Path, required=True)
    ap.add_argument("--destination", type=Path, required=True)
    args = ap.parse_args()
    build(args.source, args.destination)
