"""Check source integrity and packaging without importing research dependencies."""
from pathlib import Path
import ast
import hashlib
import json
import sys

ROOT = Path(__file__).resolve().parents[1]

def check(root=ROOT):
    root = Path(root)
    manifest = json.loads((root / "SOURCE_MANIFEST.json").read_text())
    errors = []
    for rel, item in manifest["files"].items():
        p = root / rel
        if not p.is_file():
            errors.append("Missing source: " + rel)
            continue
        raw = p.read_bytes()
        if hashlib.sha256(raw).hexdigest() != item["sha256"]:
            errors.append("Source hash mismatch: " + rel)
        if p.suffix == ".py":
            try:
                ast.parse(raw.decode("utf-8-sig"), filename=rel)
            except (SyntaxError, UnicodeError) as exc:
                errors.append("Invalid Python: " + rel + ": " + str(exc))
    required = [
        "workflows/training/code/run_image_campaign.py",
        "workflows/training/code/run_baselines.py",
        "workflows/benchmarks/code/run_stage.py",
        "workflows/visual_controls/code/visual_controls.py",
        "workflows/temporal_forecasting/code/run_confirmation.py",
        "workflows/temporal_forecasting/docs/LOCKED_PROTOCOL.md",
        "workflows/pv_bess/code/run_temporal_pv_bess.py",
        "workflows/pv_bess/docs/PROTOCOL.md",
        "workflows/pv_bess/docs/READ_RESULTS.md",
        "workflows/pv_bess/vendor/v081/tests/test_pv_bess.py",
    ]
    for rel in required:
        if not (root / rel).is_file():
            errors.append("Required entry/dependency missing: " + rel)
    actual_sources = {str(p.relative_to(root)) for p in (root / "workflows").rglob("*") if p.is_file() and "__pycache__" not in p.parts and ".pytest_cache" not in p.parts}
    if actual_sources != set(manifest["files"]):
        errors.append("Workflow tree differs from source manifest")
    ident = json.loads((root / "workflows/pv_bess/reference/identities.json").read_text())
    engine = root / "workflows/pv_bess/vendor/v081/code"
    for name, h in ident["legacy_code_sha256"].items():
        p = engine / name
        if not p.is_file() or hashlib.sha256(p.read_bytes()).hexdigest() != h:
            errors.append("Frozen engine identity mismatch: " + name)
    plan = root / "workflows/pv_bess/reference/v08_locked_plan.json"
    if hashlib.sha256(plan.read_bytes()).hexdigest() != ident["v08_lock_sha256"]:
        errors.append("Frozen plant plan identity mismatch")
    figure_files = set(json.loads((root / "FIGURE_MANIFEST.json").read_text())["files"])
    forbidden = {".docx", ".pdf", ".tex", ".zip", ".pt", ".pth", ".npz", ".joblib"}
    for p in root.rglob("*"):
        if ".git" in p.parts or "__pycache__" in p.parts:
            continue
        rel = str(p.relative_to(root))
        permitted_figure = p.suffix.lower() == ".tex" and rel in figure_files
        if p.is_file() and p.suffix.lower() in forbidden and not permitted_figure:
            errors.append("Not part of a source-only release: " + str(p.relative_to(root)))
    for rel in ["README.md", "docs/DATA.md", "docs/REPRODUCING.md", "HISTORY.md", "CITATION.cff", "LICENSE"]:
        if not (root / rel).is_file():
            errors.append("Missing release document: " + rel)
    if errors:
        raise RuntimeError("\n".join(errors))
    return {"status": "passed", "source_files": len(actual_sources),
            "python_files": sum(r.endswith(".py") for r in actual_sources),
            "frozen_engine_modules": len(ident["legacy_code_sha256"]),
            "scope": "source hashes, syntax and structure; not model or full simulation execution"}

if __name__ == "__main__":
    try:
        print(json.dumps(check(), indent=2))
    except Exception as exc:
        print(str(exc), file=sys.stderr)
        sys.exit(1)
