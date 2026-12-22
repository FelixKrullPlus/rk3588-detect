"""板子上运行：检测 images/val 里的全部图片，把框存成 JSON，拿回电脑和 ONNX 比较。"""

import json
import zlib
from pathlib import Path

import cv2

from rknn_detect import MODEL, detect, preprocess
from rknn_session import RknnSession

if __name__ == "__main__":
    session = RknnSession(MODEL)
    images = sorted(Path("images/val").glob("*.jpg"))
    if not images:
        raise SystemExit("images/val 里没有图片")

    x = preprocess(cv2.imread(str(images[0])))[0]
    for _ in range(10):  # 预热，不计时
        session.run(None, {"images": x})

    results, times = {}, []
    for path in images:
        img = cv2.imread(str(path))
        x = preprocess(img)[0]
        # crc32：把整张输入算成一个数，两边相同就说明前处理结果一致。
        results[path.name] = {"crc": zlib.crc32(x), "boxes": detect(session, img)}
        times.append(session.net_ms)
    session.release()

    Path("output").mkdir(exist_ok=True)
    Path("output/rknn_fp16.json").write_text(json.dumps(results))
    times.sort()
    print(f"{len(images)} 张图，网络部分中位数 {times[len(times) // 2]:.1f} ms（1 个 NPU 核）")
