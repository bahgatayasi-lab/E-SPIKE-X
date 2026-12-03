"""Dependency-free release metadata checks; not scientific execution."""
import importlib.util
from pathlib import Path
import unittest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("release_check", ROOT/"tools/check_public_release.py")
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)

class ReleaseTests(unittest.TestCase):
    def test_release_integrity(self):
        self.assertEqual(module.check()["status"], "passed")
    def test_payload_counts(self):
        import json
        rec = json.loads((ROOT/"releases/v0.19.0.json").read_text())
        self.assertEqual(rec["assets"]["S1"]["manifested_files"], 121)
        self.assertEqual(rec["assets"]["D1"]["manifested_files"], 1256)
    def test_no_manuscripts_or_correspondence(self):
        banned = {".pdf", ".docx", ".zip", ".pt", ".pth", ".npz"}
        for f in ROOT.rglob("*"):
            if ".git" not in f.parts and f.is_file():
                self.assertNotIn(f.suffix.lower(), banned, str(f))
    def test_four_authors(self):
        text = (ROOT/"CITATION.cff").read_text()
        self.assertEqual(text.count("family-names:"), 4)

if __name__ == "__main__":
    unittest.main()
