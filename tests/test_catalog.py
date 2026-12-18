"""Check that discovery preserves recipe identities and evaluation protocols."""
import json
from pathlib import Path
import subprocess
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]


class CatalogTest(unittest.TestCase):
    def run_catalog(self, *args):
        return subprocess.run([sys.executable, str(ROOT / 'scripts/catalog.py'),
                               *args, '--json'], cwd='/tmp', capture_output=True,
                              text=True, check=True)

    def test_combined_filters_match_registry(self):
        all_rows = json.loads((ROOT / 'configs/checkpoints.json').read_text())['checkpoints']
        expected = {r['id'] for r in all_rows
                    if r['benchmark'] == 'robotwin' and r['method'] == 'directact'}
        rows = json.loads(self.run_catalog('--benchmark', 'robotwin', '--method', 'DirectAct').stdout)
        self.assertEqual({r['id'] for r in rows}, expected)
        self.assertTrue(all(r['method_label'] == 'DirectAct' for r in rows))

    def test_evaluation_records_preserved(self):
        source = json.loads((ROOT / 'configs/evaluation.json').read_text())['experiments']
        rows = json.loads(self.run_catalog('--evaluations').stdout)
        for row in rows:
            row.pop('method_label')
        self.assertEqual(rows, source)

    def test_unknown_method_rejected(self):
        result = subprocess.run([sys.executable, str(ROOT / 'scripts/catalog.py'),
                                 '--method', 'unknown'], capture_output=True, text=True)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn('Choose FlowMatching, Endpoint FM, MeanFlow, DirectAct', result.stderr)
