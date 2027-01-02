"""把 RKNN 运行库包成一个类，用法和 onnxruntime 的 session 一样。只能在板子上运行。"""

import time

import numpy as np
from rknnlite.api import RKNNLite  # pip 包 rknn-toolkit-lite2，装在板子的 ~/venv-rknn


def make_grid():
    """返回 8400 个格子的中心 (2, 8400) 和每格的像素数 (8400,)，顺序和模型输出一致。"""
    centers, strides = [], []
    for stride in (8, 16, 32):  # 80×80、40×40、20×20 三张网格
        n = 640 // stride
        y, x = np.mgrid[0:n, 0:n]  # 一行一行地数格子
        centers.append(np.stack([x.ravel(), y.ravel()]) + 0.5)  # +0.5 = 格子中心
        strides.append(np.full(n * n, stride))
    return np.float32(np.concatenate(centers, axis=1)), np.float32(np.concatenate(strides))


CENTERS, STRIDES = make_grid()


def decode_dfl(scores):
    """(64, 8400) 的分数 → (4, 8400) 的框 (中心x, 中心y, 宽, 高)，单位是像素。"""
    scores = scores.reshape(4, 16, -1)  # 4 条边，每条边 16 个分数
    # softmax：先减最大值，避免 exp 的结果太大。
    p = np.exp(scores - scores.max(axis=1, keepdims=True))
    p /= p.sum(axis=1, keepdims=True)
    # 加权平均：距离 0–15 各乘自己的概率再相加，得到每条边离中心几格。
    dist = (p * np.arange(16, dtype=np.float32).reshape(1, 16, 1)).sum(axis=1)
    p1 = CENTERS - dist[:2]  # 左上角 = 中心 - (左, 上)
    p2 = CENTERS + dist[2:]  # 右下角 = 中心 + (右, 下)
    return np.concatenate([(p1 + p2) / 2, p2 - p1]) * STRIDES  # 格 → 像素


class RknnSession:
    def __init__(self, path, core=RKNNLite.NPU_CORE_0):
        """path：.rknn 文件；core：用哪个 NPU 核。加载模型、准备 NPU 只做一次，所以放在构造函数里。"""
        self.rknn = RKNNLite()
        # 这两个函数失败时不抛异常，只返回非 0，所以要自己检查。
        if self.rknn.load_rknn(path) != 0:
            raise RuntimeError(f"读模型失败：{path}")
        if self.rknn.init_runtime(core_mask=core) != 0:
            raise RuntimeError("初始化 NPU 失败")
        self.pre_ms = 0.0  # 前处理花的毫秒数
        self.net_ms = 0.0  # 最近一次推理花的毫秒数，不含 DFL
        self.post_ms = 0.0  # 后处理花的毫秒数，含 DFL

    def run(self, names, inputs):
        """和 session.run(None, {"images": x}) 一样，返回列表，里面只有一个 (1, 4 + 类别数, 8400)。

        x：(1, 640, 640, 3)，RGB，0–255 的 uint8。除以 255 由模型自己做。
        """
        start = time.perf_counter()
        outputs = self.rknn.inference(inputs=[inputs["images"]], data_format=["nhwc"])
        self.net_ms = (time.perf_counter() - start) * 1000
        if outputs is None:
            raise RuntimeError("推理失败")
        boxes, classes = outputs  # 第二个输出是 (1, 类别数, 8400)
        # 第一个输出有两种：(1, 64, 8400) 是在 DFL 之前剪断的模型，在 CPU 上补完；
        # (1, 4, 8400) 是 DFL 留在 NPU 上的模型（fix_dfl_shape.py），已经是像素坐标。
        boxes = decode_dfl(boxes[0]) if boxes.shape[1] == 64 else boxes[0]
        return [np.concatenate([boxes, classes[0]])[None]]

    def release(self):
        """用完释放 NPU。"""
        self.rknn.release()
