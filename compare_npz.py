"""电脑上运行（dl 环境）：板子上 C++ 的框，和板子上 Python 版（dump_raw.py 存的候选框）逐个对比。

用法：python compare_npz.py output/boxes_i8.txt output/kitti_i8
两边是同一个 .rknn，所以差异只可能来自前后处理的代码，不会来自量化。
"""

import sys
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

from iou import iou
from letterbox import letterbox
from nms import nms
from run_onnx import to_corners

VAL = Path("data/kitti/images/val")
cpp = defaultdict(list)
for line in open(sys.argv[1]):
    name, cls, *v = line.split("\t")
    conf, *box = map(float, v)
    cpp[Path(name).stem].append((int(cls), conf, tuple(box)))
parts = [np.load(f"{sys.argv[2]}_{i}.npz") for i in range(3)]
raw = {k: z[k] for z in parts for k in z.files}

total = hit = 0
conf_d, pix_d, missed = [0], [0], []
for stem, pred in raw.items():
    h, w = cv2.imread(str(VAL / f"{stem}.png")).shape[:2]
    _, scale, left, top = letterbox(np.zeros((h, w, 3), np.uint8), 640)
    pred = pred[pred[:, 4:].max(axis=1) > 0.25]
    conf, cls = pred[:, 4:].max(axis=1), pred[:, 4:].argmax(axis=1)
    boxes = [to_corners(p[:4], scale, left, top, w, h) for p in pred]
    rest = list(cpp[stem])
    for k in range(8):
        ids = np.where(cls == k)[0]
        for j in nms([boxes[i] for i in ids], [conf[i] for i in ids], 0.5):
            i = ids[j]
            total += 1
            best = max((b for b in rest if b[0] == k), key=lambda b: iou(b[2], boxes[i]), default=None)
            if best is None or iou(best[2], boxes[i]) <= 0.9:
                missed.append((round(float(conf[i]), 3), stem))
                continue
            rest.remove(best)
            hit += 1
            conf_d.append(abs(best[1] - conf[i]))
            pix_d.append(max(abs(p - q) for p, q in zip(best[2], boxes[i])))
print(f"图片 {len(raw)} 张；框：Python {total}，C++ {sum(map(len, cpp.values()))}，对上 {hit}")
print(f"最大置信度差 {max(conf_d):.4f}，最大坐标差 {max(pix_d):.2f} 像素；没对上 {len(missed)} 个 {sorted(missed)[-5:]}")
