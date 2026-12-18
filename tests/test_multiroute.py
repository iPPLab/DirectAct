"""Offline tests for the published records, training sampler and interventions."""

import contextlib
import io
from pathlib import Path
import unittest

from multiroute import data, reproduce, study

try:
    import numpy as np
except ImportError:
    np = None

ROOT = Path(__file__).resolve().parents[1]


class StudyTest(unittest.TestCase):
    def test_main_and_interventions(self):
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            reproduce.report()
        report = output.getvalue()
        for page in ("README.md", "README_zh.md"):
            text = (ROOT / page).read_text()
            for line in report.splitlines():
                if "average" in line:
                    values = line.split()[2:]
                    means = values[::3]
                    self.assertEqual(len(means), 4)
                    best, second = sorted(means, key=float, reverse=True)[:2]
                    for i in range(0, 12, 3):
                        if values[i] == best:
                            values[i] = f"**{best}**"
                        elif values[i] == second:
                            values[i] = f"<ins>{second}</ins>"
                    row = " | ".join(" ".join(values[i : i + 3]) for i in range(0, 12, 3))
                    recipe = line.split()[0]
                    self.assertTrue(any(
                        r.startswith(f"| {recipe} · ") and r.endswith(f" | {row} |")
                        for r in text.splitlines()
                    ), (page, recipe, row))
        self.assertEqual(
            next(line for line in report.splitlines() if line.split()[:2] == ["4", "DirectAct"]).split()[2:],
            ["74.00", "91.42", "67.83"],
        )

    def test_study_seeds_forwarded_to_native_loader(self):
        import sys
        from unittest.mock import Mock, patch

        native = ROOT / "configs/native/multiroute.template.yaml"
        loader = Mock()
        with patch.object(sys, "path", [str(ROOT / "scripts"), *sys.path]), patch.dict(
            sys.modules, {"fastwam_tpu": Mock(load_config=loader)}
        ):
            from train import load_native

            for method in study.METHODS:
                for recipe in range(1, 6):
                    for seed in (42, 43, 44):
                        spec = study.config(recipe, method, seed)
                        load_native(native, spec)
                        loader.assert_called_with(native, configs_dir=native.parent, overrides=[f"seed={seed}"])
            load_native(native, {"role": "benchmark"})
            loader.assert_called_with(native, configs_dir=native.parent, overrides=None)
            spec["seed"] = 42
            with self.assertRaises(ValueError):
                load_native(native, spec)

    def test_short_guidance(self):
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            reproduce.report(guidance=True)
        rows = [s.split() for s in output.getvalue().splitlines()[2:]]
        self.assertEqual(len(rows), 24)
        self.assertIn(["4", "DirectAct", "12", "79.17", "88.58", "+9.42"], rows)
        self.assertIn(["4", "FlowMatching", "24", "89.33", "92.17", "+2.83"], rows)
        self.assertEqual(sum(row[3] == row[5] == "-" for row in rows), 6)

    def test_task_breakdown(self):
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            reproduce.report(by_task=True)
        self.assertEqual(output.getvalue(), (ROOT / "multiroute/RESULTS.md").read_text())

    def test_study_recipes_are_separate_from_benchmark_weights(self):
        configs = [study.config(r, m, s) for r in range(1, 6) for m in study.METHODS for s in (42, 43, 44)]
        self.assertEqual(len({c["checkpoint"] for c in configs}), 60)
        for c in configs:
            self.assertEqual((c["training_updates"], c["training_batch"]), (6006, 1024))
            self.assertEqual((c["prediction_horizon"], c["executed_prefix"]), (32, 24))
            self.assertEqual(int(c["study"]["decay_steps"] * 0.05), 643)
            if c["method"] in ("directact", "endpoint_fm"):
                self.assertEqual(c["loss"], "huber")

    @unittest.skipIf(np is None, "Sampler requires NumPy")
    def test_sampler(self):
        for r in range(1, 6):
            sampler = data.Sampler(r)
            batch = sampler.draw(np.random.default_rng(42), 1024)
            self.assertEqual(batch, sampler.draw(np.random.default_rng(42), 1024))
            self.assertGreaterEqual(sum(t == 0 for _, t in batch), 512)
            self.assertTrue(all(x[f"recipe{r}"] == "1" and 0 <= t < int(x["frames"]) - 1 for x, t in batch))
            self.assertEqual({x["domain"] for x, _ in batch}, {"clean", "randomized"})

    @unittest.skipIf(np is None, "Interventions require NumPy")
    def test_only_first_interval_is_replaced(self):
        class Env:
            def __init__(self):
                self.history = []

            def observe(self):
                return len(self.history)

            def step(self, target):
                self.history.append(target.copy())
                return self.observe(), self.observe() == 54, True

        a = np.zeros((24, 14))
        b = np.ones_like(a)
        self.assertEqual(study.prefix_distances(a, a, b), (0.5, 0.0))
        self.assertEqual(study.prefix_distances((a + b) / 2, a, b), (0.0, 0.5))
        for mode, value in [("original", -1.0), ("A", 0.0), ("B", 1.0), ("M", 0.5)]:
            for n in (3, 6, 12, 24):
                calls = []
                env = Env()

                def policy(obs):
                    calls.append(obs)
                    return np.full((32, 14), -1.0)

                self.assertTrue(study.rollout(env, policy, (a, b), intervention=mode, first_steps=n))
                self.assertEqual(calls, ([0] if mode == "original" else []) + list(range(n, 54, 24)))
                np.testing.assert_equal(np.array(env.history[:n]), value)
                np.testing.assert_equal(np.array(env.history[n:]), -1.0)
