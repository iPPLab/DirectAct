"""Ensure configuration customization and public documentation survive packaging."""

import ast
import importlib.util
import json
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import unittest
from unittest import mock
from types import SimpleNamespace
from urllib.parse import unquote

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "packages/common/src"))
from directact_common.registry import get, records


class ConfigurationTest(unittest.TestCase):
    def cli(self, script, *args, check=True):
        return subprocess.run(
            [sys.executable, str(ROOT / "scripts" / script), *args],
            cwd="/tmp",
            capture_output=True,
            text=True,
            check=check,
        )

    @unittest.skipUnless(importlib.util.find_spec("yaml"), "Native configuration requires PyYAML")
    def test_native_deployment_bindings(self):
        import os

        assets = ("VIDEO_DIT_ORBAX", "VAE_ORBAX", "ACTION_DIT_INIT", "TRAINING_DATA",
                  "DATASET_STATS", "TEXT_EMBEDDINGS", "RUNS", "JAX_CACHE", "CODE_PACKAGES")
        env = {key: "gs://bucket/" + key.lower() for key in assets}
        env.update(TPU_ZONE="example-region1-a", TPU_ACCELERATOR="v4-64", TPU_RUNTIME_VERSION="example-runtime")
        template = ROOT / "configs/native/robotwin.template.yaml"
        args = ("train.py", "fastwam_robotwin_directact", "--native-config")
        with mock.patch.dict(os.environ, env), tempfile.TemporaryDirectory() as temp:
            result = self.cli(*args, str(template))
            self.assertEqual(json.loads(result.stdout), get(args[1]))
            self.assertNotIn("gs://bucket/", result.stdout)
            with mock.patch.dict(os.environ, TPU_ZONE=""):
                self.assertIn("TPU_ZONE", self.cli(*args, str(template), check=False).stderr)
            with mock.patch.dict(os.environ, TPU_ZONE="example-region1"):
                self.assertIn("tpu.zone", self.cli(*args, str(template), check=False).stderr)
            with mock.patch.dict(os.environ, RUNS="gs://my-lab-models/run"):
                self.assertNotEqual(self.cli(*args, str(template), check=False).returncode, 0)
            invalid = Path(temp) / "invalid.yaml"
            invalid.write_text(template.read_text().replace("${TPU_ZONE}", "${UNRELATED}"))
            with mock.patch.dict(os.environ, UNRELATED="example-region1-a"):
                self.assertIn("TPU_ZONE", self.cli(*args, str(invalid), check=False).stderr)

    def test_custom_training_recipe_does_not_need_new_module(self):
        recipe = get("pi_vla_libero_directact")
        recipe.update(
            prediction_horizon=15, loss="mse", training_updates=1234, training_batch=128, id="my_directact"
        )
        with tempfile.TemporaryDirectory() as tmp:
            config = Path(tmp) / "custom.json"
            config.write_text(json.dumps(recipe))
            actual = json.loads(self.cli("train.py", str(config)).stdout)
            self.assertEqual(actual, recipe)

    def test_evaluation_overrides_change_only_execution(self):
        data = json.loads(
            self.cli(
                "evaluate.py", "robotwin_flow_matching", "--execution-steps", "12", "--inference-steps", "4"
            ).stdout
        )
        self.assertEqual(data["experiment"]["execution_schedule"], [12])
        self.assertEqual(data["experiment"]["inference_steps"], 4)
        self.assertEqual(data["checkpoint"]["prediction_horizon"], 32)
        self.assertEqual(data["checkpoint"]["id"], "fastwam_robotwin_flow_matching")
        for args in [
            ("libero_directact", "--execution-steps", "11"),
            ("libero_directact", "--inference-steps", "4"),
            ("libero_directact", "--episodes-per-task", "100"),
        ]:
            self.assertNotEqual(self.cli("evaluate.py", *args, check=False).returncode, 0)

    def test_no_retired_runtime_paths(self):
        forbidden = ("fastwam_tpu.paper", "directact_pi.recipes")
        for folder in ["packages", "scripts"]:
            for path in (ROOT / folder).rglob("*.py"):
                tree = ast.parse(path.read_text())
                for node in ast.walk(tree):
                    if isinstance(node, ast.ImportFrom) and node.module:
                        self.assertFalse(node.module.startswith(forbidden), str(path))
        for row in records():
            self.assertTrue((ROOT / row["config"]).is_file())
            self.assertNotRegex(row["id"], r"_(huber|mse|h\d+|step\d+)$")

    def test_documentation_local_links(self):
        for path in [*ROOT.glob("*.md"), *(ROOT / "docs").rglob("*.md")]:
            for target in re.findall(r"\]\(([^)]+)\)", path.read_text()):
                target = target.split("#")[0]
                if not target or re.match(r"[a-z]+:", target):
                    continue
                target = unquote(target.strip("<>"))
                self.assertTrue((path.parent / target).exists(), f"{path.relative_to(ROOT)} -> {target}")

    def test_publication_links_without_invented_arxiv(self):
        self.cli("project_links.py", "--check")
        spec = importlib.util.spec_from_file_location("project_links", ROOT / "scripts/project_links.py")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        metadata = json.loads((ROOT / "project.json").read_text())
        metadata["paper"]["url"] = None
        self.assertNotIn("arxiv.org", module.block(metadata))
        metadata["paper"]["url"] = "https://arxiv.org/abs/1234.56789"
        self.assertIn("[Paper](https://arxiv.org/abs/1234.56789)", module.block(metadata))
        self.assertIn("[论文]", module.block(metadata, True))

        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            pages = [folder / f for f in ("README.md", "README_zh.md")]
            for page in pages:
                page.write_text((ROOT / page.name).read_text())
            module.render(folder, metadata)
            module.render(folder, metadata, check=True)
            for page in pages:
                self.assertIn(metadata["paper"]["url"], page.read_text().split("</div>")[0])
            self.assertIn(metadata["paper"]["url"], (folder / "CITATION.md").read_text())

    def test_region_check_uses_bucket_metadata_not_its_name(self):
        from directact_common.storage import require_same_region

        client = mock.Mock()
        storage = SimpleNamespace(Client=lambda: client)
        modules = {"google": SimpleNamespace(), "google.cloud": SimpleNamespace(storage=storage)}
        with mock.patch.dict(sys.modules, modules):
            client.get_bucket.return_value.location = "EXAMPLE-REGION1"
            require_same_region(["gs://my-lab-models/initializer"], "example-region1")
            client.get_bucket.assert_called_once_with("my-lab-models")
            client.get_bucket.return_value.location = "EXAMPLE-REGION2"
            with self.assertRaises(ValueError):
                require_same_region(["gs://my-lab-models/initializer"], "example-region1")


if __name__ == "__main__":
    unittest.main()
