"""Loopback-only JSON transport; numeric arrays never use pickle."""

import base64
import json
from urllib.request import Request, urlopen
from urllib.parse import urlparse

import numpy as np

MAX_BYTES = 16 * 1024 * 1024


def encode(value):
    if isinstance(value, np.ndarray):
        if value.dtype.kind not in "biuf":
            raise ValueError("Only numeric arrays are supported")
        return {
            "__array__": base64.b64encode(value.tobytes()).decode(),
            "dtype": value.dtype.str,
            "shape": list(value.shape),
        }
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError(type(value).__name__)


def decode(value):
    if "__array__" not in value:
        return value
    dtype = np.dtype(value["dtype"])
    if dtype.kind not in "biuf":
        raise ValueError("Only numeric arrays are supported")
    return (
        np.frombuffer(base64.b64decode(value["__array__"], validate=True), dtype=dtype)
        .reshape(value["shape"])
        .copy()
    )


def request(url, payload, timeout=600):
    parsed = urlparse(url)
    if parsed.scheme != "http" or parsed.hostname not in ("localhost", "127.0.0.1"):
        raise ValueError("Evaluation transport must use an HTTP loopback address")
    body = json.dumps(payload, default=encode).encode()
    if len(body) > MAX_BYTES:
        raise ValueError("Request exceeds the observation size limit")
    req = Request(url, data=body, headers={"Content-Type": "application/json"})
    with urlopen(req, timeout=timeout) as response:
        raw = response.read(MAX_BYTES + 1)
    if len(raw) > MAX_BYTES:
        raise ValueError("Response exceeds the size limit")
    result = json.loads(raw, object_hook=decode)
    if "error" in result:
        raise RuntimeError(result["error"])
    return result
