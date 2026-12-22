"""电脑上运行（dl 环境）：在全部验证图上，逐框比较 ONNX 和板子上 RKNN 的结果。"""

import json
import zlib
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort

from iou import iou
from letterbox import letterbox
from run_onnx import NAMES, detect

if __name__ == "__main__":
    rknn = json.loads(Path("output/rknn_fp16.json").read_text())
    session = ort.InferenceSession(
        "models/wildlife.onnx", providers=["CPUExecutionProvider"]
    )
    images = sorted(Path("images/val").glob("*.jpg"))
    if [p.name for p in images] != list(rknn):
        raise SystemExit("两边的图片不一样，不能比较")

    same_input = total_onnx = total_rknn = matched = 0
    min_iou, max_conf_diff, max_pixel_diff = 1.0, 0.0, 0.0
    for path in images:
        img = cv2.imread(str(path))
        x = np.ascontiguousarray(letterbox(img, 640)[0][:, :, ::-1])
        same_input += zlib.crc32(x) == rknn[path.name]["crc"]

        boxes_onnx = detect(session, img)
        rest = list(rknn[path.name]["boxes"])
        total_onnx += len(boxes_onnx)
        total_rknn += len(rest)

        # 给每个 ONNX 的框找同类别、IoU 最高的框，IoU 超过 0.9 才算对上。
        for k, conf, box in boxes_onnx:
            same = [b for b in rest if b[0] == k]
            best = max(same, key=lambda b: iou(b[2], box), default=None)
            if best is None or iou(best[2], box) <= 0.9:
                print("没对上：", path.name, NAMES[k], round(conf, 3))
                continue
            rest.remove(best)
            matched += 1
            min_iou = min(min_iou, iou(best[2], box))
            max_conf_diff = max(max_conf_diff, abs(best[1] - conf))
            diff = max(abs(p - q) for p, q in zip(best[2], box))
            max_pixel_diff = max(max_pixel_diff, diff)
        for k, conf, _ in rest:
            print("RKNN 多出：", path.name, NAMES[k], round(conf, 3))

    print(f"图片 {len(images)} 张，其中前处理结果逐字节相同的 {same_input} 张")
    print(f"框：ONNX {total_onnx}，RKNN {total_rknn}，对上 {matched}")
    print(f"对上的框里：最小 IoU {min_iou:.4f}，最大置信度差 {max_conf_diff:.4f}，"
          f"最大坐标差 {max_pixel_diff:.2f} 像素")
