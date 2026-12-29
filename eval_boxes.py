"""电脑上运行（dl 环境）：用同样的门槛（置信度 0.25，NMS 0.5）比较 C++ 版和 Python 版最终检出框的 mAP。

门槛比 eval_map.py 高，所以数值偏低，只能互相比较，不能和 README 里的 mAP 比。
用法：python eval_boxes.py output/boxes_i8.txt output/kitti_i8
"""

import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from torchvision.ops import batched_nms
from ultralytics.utils.metrics import ap_per_class

from eval_map import VAL, load, match, truth
from letterbox import letterbox

import cv2

shapes = {p.stem: cv2.imread(str(p)).shape[:2] for p in sorted(VAL.iterdir())}
truths = {p.stem: truth(p) for p in sorted(VAL.iterdir())}


def from_txt(path):
    """C++ 的框在原图坐标，换到 letterbox 坐标，和标签一致。"""
    data = defaultdict(list)
    for line in open(path):
        name, cls, *v = line.split("\t")
        if float(v[0]) > 0.25:  # C++ 的行人门槛是 0.20，统一成和 Python 版一样
            data[Path(name).stem].append([int(cls), *map(float, v)])
    out = {}
    for stem, (h, w) in shapes.items():
        a = np.array(data[stem], np.float32).reshape(-1, 6)
        _, s, left, top = letterbox(np.zeros((h, w, 3), np.uint8), 640)
        box = a[:, 2:] * np.array([round(w * s) / w, round(h * s) / h] * 2)
        out[stem] = torch.tensor(box + [left, top, left, top]).float(), torch.tensor(a[:, 1]), torch.tensor(a[:, 0]).long()
    return out


def from_npz(prefix):
    out = {}
    for stem, p in load(prefix).items():
        p = torch.from_numpy(p).float()
        conf, cls = p[:, 4:].max(1)
        k = conf > 0.25
        p, conf, cls = p[k], conf[k], cls[k]
        box = torch.cat([p[:, :2] - p[:, 2:4] / 2, p[:, :2] + p[:, 2:4] / 2], 1)
        keep = batched_nms(box, conf, cls, 0.5)
        out[stem] = box[keep], conf[keep], cls[keep]
    return out


for name, data in (("C++   ", from_txt(sys.argv[1])), ("Python", from_npz(sys.argv[2]))):
    stats = [(match(b, k, *truths[s]), c.numpy(), k.numpy(), truths[s][1].numpy()) for s, (b, c, k) in data.items()]
    ap = ap_per_class(*[np.concatenate(x) for x in zip(*stats)])[5]
    print(f"{name} {sys.argv[1]}: mAP50 {ap[:, 0].mean():.4f}  mAP50-95 {ap.mean():.4f}")
