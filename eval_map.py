"""电脑上运行（dl 环境）：用同一套 NMS 和 mAP 计算，比较 ONNX、FP16、INT8。

用法：python eval_map.py onnx output/kitti_fp16 output/kitti_i8
"""

import sys
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort
import torch
from torchvision.ops import batched_nms
from ultralytics.utils.metrics import ap_per_class, box_iou

from letterbox import letterbox
from run_onnx import preprocess

NAMES = ["car", "van", "truck", "pedestrian", "person_sitting", "cyclist", "tram", "misc"]
VAL = Path("data/kitti/images/val")
IOUS = torch.linspace(0.5, 0.95, 10)  # mAP50-95 用的 10 个 IoU 门槛


def load(source):
    """返回 {图片名: (N, 4 + 类别数) 的候选框}。"""
    if source != "onnx":
        parts = [np.load(f"{source}_{i}.npz") for i in range(3)]
        return {k: z[k] for z in parts for k in z.files}
    s = ort.InferenceSession("models/kitti.onnx", providers=["CPUExecutionProvider"])
    data = {}
    for path in sorted(VAL.iterdir()):
        pred = s.run(None, {"images": preprocess(cv2.imread(str(path)))[0]})[0][0].T
        data[path.stem] = pred[pred[:, 4:].max(axis=1) > 0.001]
    return data


def truth(path):
    """标签 → letterbox 后 640×640 图上的框 (x1, y1, x2, y2) 和类别。"""
    h, w = cv2.imread(str(path)).shape[:2]
    _, scale, left, top = letterbox(np.zeros((h, w, 3), np.uint8), 640)
    rows = np.loadtxt(VAL.parents[1] / "labels/val" / f"{path.stem}.txt", ndmin=2)
    cx, cy, bw, bh = rows[:, 1] * w, rows[:, 2] * h, rows[:, 3] * w, rows[:, 4] * h
    box = np.stack([cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2], 1) * scale
    return torch.tensor(box + [left, top, left, top]).float(), torch.tensor(rows[:, 0])


def match(boxes, cls, gt, gt_cls):
    """每个预测框在 10 个 IoU 门槛下算不算对；一个真实框只能被用一次。"""
    ok = np.zeros((len(boxes), len(IOUS)), bool)
    iou = (box_iou(gt, boxes) * (gt_cls[:, None] == cls)).numpy()
    for t, limit in enumerate(IOUS.numpy()):
        g, p = np.nonzero(iou >= limit)
        order = iou[g, p].argsort()[::-1]
        g, p = g[order], p[order]
        first = np.unique(p, return_index=True)[1]
        g, p = g[first], p[first]
        first = np.unique(g, return_index=True)[1]
        ok[p[first], t] = True
    return ok


if __name__ == "__main__":
    truths = {p.stem: truth(p) for p in sorted(VAL.iterdir())}
    for source in sys.argv[1:]:
        data = load(source)
        if data.keys() != truths.keys():
            raise SystemExit(f"{source}：图片数量不对，{len(data)} / {len(truths)}")
        stats = []
        for name, (gt, gt_cls) in truths.items():
            pred = torch.from_numpy(data[name]).float()
            i, cls = (pred[:, 4:] > 0.001).nonzero(as_tuple=True)
            conf = pred[i, 4 + cls]
            c, half = pred[i, :2], pred[i, 2:4] / 2
            boxes = torch.cat([c - half, c + half], 1)
            keep = batched_nms(boxes, conf, cls, 0.7)[:300]
            boxes, conf, cls = boxes[keep], conf[keep], cls[keep]
            stats.append((match(boxes, cls, gt, gt_cls), conf.numpy(), cls.numpy(), gt_cls.numpy()))
        ap = ap_per_class(*[np.concatenate(s) for s in zip(*stats)])[5]  # (类别数, 10)
        print(f"{source}: mAP50 {ap[:, 0].mean():.3f}  mAP50-95 {ap.mean():.3f}")
        print("   ", "  ".join(f"{n} {a.mean():.3f}" for n, a in zip(NAMES, ap)))
