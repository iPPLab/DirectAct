"""Run with a backend environment; metadata-only users may skip NumPy tests."""

import json
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
try:
    import numpy as np
except ImportError:
    np = None


@unittest.skipIf(np is None, "NumPy is available in either backend environment")
class RuntimeContract(unittest.TestCase):
    def test_transport_roundtrip_and_reject_object_dtype(self):
        from evaluation.transport import encode, decode, request

        value = np.arange(24, dtype=np.float32).reshape(3, 8)
        result = json.loads(json.dumps({"a": value}, default=encode), object_hook=decode)
        np.testing.assert_array_equal(value, result["a"])
        with self.assertRaises(ValueError):
            encode(np.array([object()]))
        with self.assertRaises(ValueError):
            decode(dict(__array__="", dtype="O", shape=[0]))
        with self.assertRaises(ValueError):
            request("https://example.com", {})

    def test_robotwin_mismatched_scene_stops_before_inference(self):
        from evaluation.robotwin.runner import check_initial

        case = json.loads((ROOT / "evaluation/robotwin/protocols/clean66.json").read_text())[0]
        with self.assertRaises(ValueError):
            check_initial(dict(canvas=np.zeros((384, 320, 3), np.uint8), qpos=np.zeros(14, np.float32)), case)

    def test_libero_control_conventions(self):
        from evaluation.libero.runner import rollout

        class Env:
            def __init__(self):
                self.actions = []

            def seed(self, seed):
                self.seed_value = seed

            def reset(self):
                pass

            def set_init_state(self, state):
                self.state = state
                return self.observation()

            def observation(self):
                return {
                    k: np.zeros(2)
                    for k in [
                        "agentview_image",
                        "robot0_eye_in_hand_image",
                        "robot0_eef_pos",
                        "robot0_eef_quat",
                        "robot0_gripper_qpos",
                    ]
                }

            def step(self, action):
                self.actions.append(action)
                return self.observation(), 0, len(self.actions) == 37, {}

        env = Env()
        calls = []

        def infer(obs):
            calls.append(obs)
            return np.full((10, 7), 0.2, np.float32)

        result = rollout(
            env,
            dict(env_seed=42, init_state=[0], suite="libero_spatial", instruction="task"),
            infer,
            10,
            5,
            prepare=lambda obs, prompt: prompt,
        )
        self.assertEqual(len(calls), 2)
        self.assertEqual(result["control_steps"], 7)
        self.assertTrue(result["success"])
        self.assertEqual(env.actions[:30], [[0, 0, 0, 0, 0, 0, -1]] * 30)
        self.assertTrue(all(a[-1] == 1 for a in env.actions[30:]))


if __name__ == "__main__":
    unittest.main()
