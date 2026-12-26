"""C++ 的 decode_dfl 和 Python 的 decode_dfl 对答案。用法：python cpp/tests/test_dfl.py cpp/build/dfl_check"""

import subprocess
import sys
import tempfile
import types
from pathlib import Path

import numpy as np

# rknnlite 只有板子上有；这里只用解码函数，拿空壳顶替。
fake = types.ModuleType("rknnlite.api")
fake.RKNNLite = type("RKNNLite", (), {"NPU_CORE_0": 1})
sys.modules["rknnlite"] = types.ModuleType("rknnlite")
sys.modules["rknnlite.api"] = fake
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from rknn_session import decode_dfl

rng = np.random.default_rng(0)
edges = rng.normal(0, 4, (64, 8400)).astype(np.float32)
scores = rng.uniform(0, 0.2, (8, 8400)).astype(np.float32)
scores[:, ::3] = 0.01  # 三分之一的格子低于门槛，应该留 0
with tempfile.TemporaryDirectory() as d:
    np.concatenate([edges, scores]).tofile(f"{d}/in.bin")
    subprocess.run([sys.argv[1], f"{d}/in.bin", f"{d}/out.bin"], check=True)
    got = np.fromfile(f"{d}/out.bin", np.float32).reshape(4, 8400)
want = decode_dfl(edges)
keep = scores.max(axis=0) > 0.05
diff = np.abs(got[:, keep] - want[:, keep]).max()
assert keep.sum() > 5000 and (got[:, ~keep] == 0).all(), "门槛处理不对"
assert diff < 0.01, f"最大差 {diff} 像素"
print(f"DFL 一致：{keep.sum()} 个格子，最大差 {diff:.5f} 像素")
