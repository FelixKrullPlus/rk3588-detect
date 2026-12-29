"""电脑上运行（dl 环境）：C++ 检测的框和 Python + ONNX 的框逐个对比。

用法：python compare_cpp.py boxes.txt
"""

import sys
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import onnxruntime as ort

import run_onnx
from iou import iou

run_onnx.NAMES = ["car", "van", "truck", "pedestrian", "person_sitting", "cyclist", "tram", "misc"]
VAL = Path("data/kitti/images/val")

cpp = defaultdict(list)
for line in open(sys.argv[1]):
    name, cls, *nums = line.rstrip("\n").split("\t")
    conf, *box = map(float, nums)
    if conf > 0.25:  # C++ 的行人门槛是 0.20，Python 版都是 0.25；统一以后才能比
        cpp[name].append((int(cls), conf, tuple(box)))

opts = ort.SessionOptions()
opts.intra_op_num_threads = 2
session = ort.InferenceSession("models/kitti.onnx", opts, providers=["CPUExecutionProvider"])
files = sorted(VAL.glob("*.png"))
with ThreadPoolExecutor(6) as pool:  # 推理时会释放 GIL，多线程有用
    py = dict(zip([f.name for f in files], pool.map(lambda f: run_onnx.detect(session, cv2.imread(str(f))), files)))

total = matched = 0
conf_diff, pixel_diff, missed = [], [], []
for name, boxes in py.items():
    rest = list(cpp[name])
    for k, conf, box in boxes:
        total += 1
        best = max((b for b in rest if b[0] == k), key=lambda b: iou(b[2], box), default=None)
        if best is None or iou(best[2], box) <= 0.9:
            missed.append(conf)
            continue
        rest.remove(best)
        matched += 1
        conf_diff.append(abs(best[1] - conf))
        pixel_diff.append(max(abs(p - q) for p, q in zip(best[2], box)))
print(f"图片 {len(files)} 张；框：Python {total}，C++ {sum(map(len, cpp.values()))}，对上 {matched}")
print(f"最大置信度差 {max(conf_diff):.4f}，最大坐标差 {max(pixel_diff):.2f} 像素")
if missed:
    print(f"没对上 {len(missed)} 个，置信度：", [round(c, 3) for c in sorted(missed)[-10:]])
