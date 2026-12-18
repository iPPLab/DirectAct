"""Exercise the vendored permission helpers without importing the ML stack."""

import ast
import logging
import os
from pathlib import Path
import pathlib
import stat
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]


class CachePermissions(unittest.TestCase):
    def helpers(self, cache):
        source = ROOT / "third_party/openpi/src/openpi/shared/download.py"
        module = ast.parse(source.read_text())
        nodes = [
            n
            for n in module.body
            if isinstance(n, ast.FunctionDef)
            and n.name in ("_set_permission", "_set_folder_permission", "_ensure_permissions")
        ]
        scope = dict(
            pathlib=pathlib, stat=stat, os=os, logger=logging.getLogger(__name__), get_cache_dir=lambda: cache
        )
        exec(compile(ast.Module(body=nodes, type_ignores=[]), str(source), "exec"), scope)
        return scope

    def test_no_automatic_group_world_write(self):
        with tempfile.TemporaryDirectory() as tmp:
            cache = Path(tmp)
            file = cache / "model"
            file.write_text("data")
            file.chmod(0o400)
            self.helpers(cache)["_ensure_permissions"](file)
            self.assertEqual(stat.S_IMODE(file.stat().st_mode), 0o600)
            self.assertEqual(stat.S_IMODE(cache.stat().st_mode), 0o700)

    def test_symbolic_link_target_is_not_modified(self):
        with tempfile.TemporaryDirectory() as tmp:
            cache = Path(tmp)
            outside = cache / "original"
            outside.write_text("data")
            outside.chmod(0o400)
            link = cache / "link"
            link.symlink_to(outside)
            with self.assertRaises(ValueError):
                self.helpers(cache)["_ensure_permissions"](link)
            self.assertEqual(stat.S_IMODE(outside.stat().st_mode), 0o400)


if __name__ == "__main__":
    unittest.main()
