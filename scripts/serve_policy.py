"""Serve one policy on localhost; run separately from simulator dependencies."""

import _bootstrap
import argparse
from functools import lru_cache
from http.server import BaseHTTPRequestHandler, HTTPServer
import json
import hashlib
from pathlib import Path
import time

import numpy as np
from directact_common.registry import get, checkpoint
from evaluation.transport import MAX_BYTES, encode, decode


def make_policy(a, recipe, cp, p):
    """Share the exact host-to-action path with the offline latency benchmark."""
    if recipe["model"] == "pi_vla":
        if not a.tokenizer:
            p.error("--tokenizer is required for the VLA backend")
        import jax
        from directact_pi.policy import load

        policy = load(recipe, cp, stats_path=a.stats, tokenizer_path=a.tokenizer)

        text = None

        def reset():
            policy._rng = jax.random.key(0)

        def infer(obs):
            return policy.infer(obs)["actions"]
    else:
        if not all([a.native_config, a.vae, a.text_model]):
            p.error("--native-config, --vae and --text-model are required for Fast-WAM")
        import jax.numpy as jnp
        from fastwam_tpu import load_config
        from fastwam_tpu.models.factory import load_model
        from fastwam_tpu.models.wan.vae import load_vae
        from fastwam_tpu.inference.load import load_stats
        from fastwam_tpu.inference.policy import FastWAMPolicy
        from fastwam_tpu.inference.text import Umt5Encoder, build_prompt

        config_path = Path(a.native_config).resolve()
        cfg = load_config(config_path, configs_dir=config_path.parent)
        model = load_model(recipe, cfg, cp)
        vae = load_vae(a.vae, dtype=jnp.bfloat16, weights_dtype=jnp.bfloat16)
        policy = FastWAMPolicy(
            model=model, vae=vae, stats=load_stats(a.stats), num_inference_steps=recipe["inference_steps"]
        )
        encoder = Umt5Encoder(repo=a.text_model, device="cpu")

        @lru_cache(maxsize=256)
        def text(instruction):
            rows, length = encoder.encode_one(build_prompt(instruction))
            context = np.zeros((128, 4096), np.float32)
            context[:length] = rows[:length]
            return context

        reset = policy.reset

        def infer(obs):
            return policy.infer_action(
                canvas=obs["canvas"],
                qpos=obs["qpos"],
                context=text(obs["instruction"]),
                context_mask=np.ones(128, bool),
            )

    return reset, infer, policy, text


def main():
    p = argparse.ArgumentParser()
    p.add_argument("identity")
    p.add_argument("--checkpoint")
    p.add_argument("--stats", required=True)
    p.add_argument("--tokenizer")
    p.add_argument("--native-config")
    p.add_argument("--vae")
    p.add_argument("--text-model")
    p.add_argument("--port", type=int, default=8765)
    p.add_argument("--inference-steps", type=int)
    a = p.parse_args()
    recipe = get(a.identity)
    if a.inference_steps is not None:
        if a.inference_steps < 1 or (recipe["method"] != "flow_matching" and a.inference_steps != 1):
            p.error("Only FlowMatching supports multiple integration steps")
        recipe["inference_steps"] = a.inference_steps
    if recipe["benchmark"] == "franka":
        p.error("This server is for simulation; real robots require a reviewed controller")
    cp = checkpoint(recipe, a.checkpoint).resolve()
    inventory = [
        (str(f.relative_to(cp)), f.stat().st_size, f.stat().st_mtime_ns)
        for f in sorted(cp.rglob("*"))
        if f.is_file()
    ]
    weight_fingerprint = hashlib.sha256(json.dumps([str(cp), inventory]).encode()).hexdigest()
    reset, infer, _, _ = make_policy(a, recipe, cp, p)
    current_case = None

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            nonlocal current_case
            try:
                size = int(self.headers.get("Content-Length", "0"))
                if not 0 < size <= MAX_BYTES:
                    raise ValueError("Invalid request size")
                msg = json.loads(self.rfile.read(size), object_hook=decode)
                event = msg["event"]
                if event == "info":
                    result = dict(identity=recipe["id"], recipe=recipe, weight_fingerprint=weight_fingerprint)
                elif event == "reset":
                    reset()
                    current_case = msg["case_id"]
                    result = dict(ready=True)
                elif event == "infer":
                    if msg["case_id"] != current_case:
                        raise ValueError("Use one simulator worker per server; reset before inference")
                    start = time.perf_counter()
                    actions = np.asarray(infer(msg["observation"]), dtype=np.float32)
                    result = dict(actions=actions, seconds=time.perf_counter() - start)
                else:
                    raise ValueError("Unknown event")
            except Exception as exc:
                result = dict(error=f"{type(exc).__name__}: {exc}")
            data = json.dumps(result, default=encode).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def log_message(self, *args):
            pass

    print(json.dumps(dict(ready=True, identity=a.identity, port=a.port)), flush=True)
    HTTPServer(("127.0.0.1", a.port), Handler).serve_forever()


if __name__ == "__main__":
    main()
