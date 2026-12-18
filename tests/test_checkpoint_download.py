"""Ensure model selection and download integrity do not silently mix variants."""

import hashlib
import json
import importlib.util
from pathlib import Path
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
spec = importlib.util.spec_from_file_location("download_checkpoint", ROOT / "scripts/download_checkpoint.py")
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


class DownloadTest(unittest.TestCase):
    def test_method_and_loss_selection(self):
        rows = [
            dict(benchmark="robotwin", method="directact", loss=loss, status="uploaded_content_verified")
            for loss in ("huber", "mse")
        ]
        recipe = dict(benchmark="robotwin", method="directact", loss="mse")
        self.assertEqual(module.select_artifact(dict(checkpoints=rows), recipe)["loss"], "mse")
        self.assertEqual(module.select_artifact(dict(checkpoints=rows), recipe, "huber")["loss"], "huber")
        rows[0]["status"] = "pending_upload"
        with self.assertRaises(ValueError):
            module.select_artifact(dict(checkpoints=rows), recipe, "huber")

    def test_pinned_public_defaults(self):
        d = json.loads((ROOT / "configs/public_checkpoints.json").read_text())
        self.assertRegex(d["download_revision"], "^[0-9a-f]{40}$")
        self.assertEqual(len(d["checkpoints"]), 14)
        self.assertEqual(sum(bool(a["default_recipe_id"]) for a in d["checkpoints"]), 10)
        for entry in d["checkpoints"]:
            self.assertRegex(entry["inventory_sha256"], "^[0-9a-f]{64}$")
            if entry["default_recipe_id"]:
                recipe = module.get(entry["default_recipe_id"])
                self.assertEqual(module.select_artifact(d, recipe), entry)
                self.assertEqual(entry["bytes"], recipe["bytes"])
                if entry["method"] in ("directact", "endpoint_fm"):
                    self.assertEqual(recipe["loss"], "huber")

    def test_corrupt_and_missing_payloads_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            payload = root / "data"
            payload.write_bytes(b"correct weights")
            inventory = dict(
                files=[dict(path="data", bytes=15, sha256=hashlib.sha256(b"correct weights").hexdigest())]
            )
            module.verify(root, inventory)
            payload.write_bytes(b"corrupt weights")
            with self.assertRaises(ValueError):
                module.verify(root, inventory)
            payload.unlink()
            with self.assertRaises(ValueError):
                module.verify(root, inventory)


if __name__ == "__main__":
    unittest.main()
