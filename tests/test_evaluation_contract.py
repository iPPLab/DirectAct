import hashlib
import json
from pathlib import Path
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from evaluation.campaign import load_cases, summary


class EvaluationContract(unittest.TestCase):
    def test_robotwin_exact_manifest_coverage(self):
        for condition in ("clean", "randomized"):
            rows = json.loads((ROOT / "evaluation/robotwin/protocols" / (condition + "66.json")).read_text())
            self.assertEqual(len(rows), 3300)
            self.assertEqual(len({r["case_id"] for r in rows}), 3300)
            self.assertEqual(len({r["task"] for r in rows}), 50)
            for row in rows:
                self.assertTrue(row["instruction"])
                self.assertNotIn("probe", row)
                self.assertNotIn("baseline_success", row)
                self.assertEqual(set(row["initial_observation"]), {"canvas", "qpos"})
            for task in {r["task"] for r in rows}:
                cases = [r for r in rows if r["task"] == task]
                self.assertEqual({r["slot"] for r in cases}, set(range(66)))
                self.assertEqual(len({r["actual_seed"] for r in cases}), 66)

    def test_libero_supplement_stays_separate(self):
        rows = load_cases(dict(benchmark="libero", cohorts=["standard50", "supplement_spatial_long50"]))
        self.assertEqual(len(rows), 3000)
        self.assertEqual(len({r["case_id"] for r in rows}), 3000)
        self.assertEqual(sum(r["cohort"] == "standard50" for r in rows), 2000)

    def test_infrastructure_errors_do_not_become_policy_failures(self):
        rows = [dict(case_id=f"clean/task/{i}", condition="clean") for i in range(3)]
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "results").mkdir()
            for i, result in enumerate([dict(status="complete", success=False), dict(status="error")]):
                (root / "results" / f"clean--task--{i}.json").write_text(json.dumps(result))
            group = summary(rows, root)["clean/full50"]
            self.assertEqual(
                group,
                dict(expected=3, complete=1, success=0, errors=1, success_rate=0.0, complete_cohort=False),
            )


if __name__ == "__main__":
    unittest.main()
