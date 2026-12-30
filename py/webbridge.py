# -*- coding: utf-8 -*-
"""Web 版：ブラウザ側（画面の方）の AI モデルに頼み、結果が出るまで待って受け取る（worker.js の rpcCall）"""
import json
import numpy as np


def call(kind: str, meta: dict, data: bytes):
    import js
    from pyodide.ffi import to_js
    r = js.rpcCall(kind, json.dumps(meta), to_js(memoryview(data)))
    if r.error:
        raise RuntimeError(f"{kind}: {r.error}")
    return json.loads(r.meta), r.bin.to_bytes()


def yolo(blob: np.ndarray) -> np.ndarray:
    meta, b = call("yolo", {"shape": list(blob.shape)}, np.ascontiguousarray(blob, np.float32).tobytes())
    return np.frombuffer(b, np.float32).reshape(meta["dims"])
