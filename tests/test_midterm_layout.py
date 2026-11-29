"""Integrity checks for the archived research files and the midterm layout."""

import hashlib
import json
from pathlib import Path
import unittest

ROOT = Path(__file__).resolve().parent.parent


class TestMidtermLayout(unittest.TestCase):
    def test_all_archived_files_keep_original_content(self):
        manifest = json.loads((ROOT / "backupcuoiki/manifest.json").read_text(encoding="utf-8"))
        self.assertEqual(len(manifest["files"]), 21)
        for entry in manifest["files"]:
            archive = ROOT / entry["archive"]
            self.assertEqual(hashlib.sha256(archive.read_bytes()).hexdigest(), entry["sha256"], str(archive))
        self.assertTrue((ROOT / "docs/HUONG_DAN_GIUA_KY.md").is_file())
        self.assertFalse((ROOT / "demo/gru_presentation.py").exists())
        self.assertTrue((ROOT / "demo/fe/gru_workflow.py").is_file())


if __name__ == "__main__":
    unittest.main(verbosity=2)
