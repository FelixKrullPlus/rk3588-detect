"""板子上运行：几个模型轮流测网络耗时。用法：python bench_rknn.py 图片 a.rknn b.rknn ..."""

import sys

import cv2
import numpy as np

from rknn_detect import preprocess
from rknn_session import RknnSession

if __name__ == "__main__":
    x = preprocess(cv2.imread(sys.argv[1]))[0]
    sessions = {path: RknnSession(path) for path in sys.argv[2:]}
    times = {path: [] for path in sessions}
    for turn in range(6):  # 轮流测，避免温度或频率变化只影响其中一个
        for path, session in sessions.items():
            for i in range(35):
                session.run(None, {"images": x})
                if i >= 5:  # 每轮前 5 次是预热
                    times[path].append(session.net_ms)
    for path, session in sessions.items():
        t = np.array(times[path])
        print(f"{path}: 中位数 {np.median(t):.1f} ms，最小 {t.min():.1f}，最大 {t.max():.1f}")
        session.release()
