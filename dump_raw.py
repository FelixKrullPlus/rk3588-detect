"""板子上运行：跑一批图，把 NMS 之前的候选框存下来，拿回电脑算 mAP。

用法：python dump_raw.py 模型.rknn 图片文件夹 输出.npz 第几份(0/1/2)
三份各用一个 NPU 核同时跑，只为了省时间；这里不测速度。
"""

import sys
from pathlib import Path

import cv2
import numpy as np
from rknnlite.api import RKNNLite

from rknn_detect import preprocess
from rknn_session import RknnSession

if __name__ == "__main__":
    model, folder, out, part = sys.argv[1:5]
    part = int(part)
    cores = [RKNNLite.NPU_CORE_0, RKNNLite.NPU_CORE_1, RKNNLite.NPU_CORE_2]
    session = RknnSession(model, cores[part])
    data = {}
    for path in sorted(Path(folder).iterdir())[part::3]:
        x = preprocess(cv2.imread(str(path)))[0]
        pred = session.run(None, {"images": x})[0][0].T  # (8400, 4 + 类别数)
        # mAP 要看所有置信度的框，所以门槛很低，只去掉几乎为 0 的。
        data[path.stem] = pred[pred[:, 4:].max(axis=1) > 0.001]
    session.release()
    np.savez(out, **data)
