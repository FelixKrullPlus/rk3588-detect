"""准备 INT8 校准图：从训练集随机挑一批图（默认 100 张），做好 letterbox，存到 data/calib。dl 环境运行。"""

import argparse
import random
from pathlib import Path

import cv2

from letterbox import letterbox

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--count", type=int, default=100, help="校准集的图片数量")
    args = parser.parse_args()

    images = sorted(Path("data/kitti/images/train").iterdir())
    random.seed(0)  # 固定种子，每次挑到同样的图
    out = Path("data/calib")
    out.mkdir(exist_ok=True)
    lines = []
    for path in random.sample(images, args.count):
        # 先做 letterbox：否则转换工具会直接把图压成 640×640，和运行时看到的不一样。
        img = letterbox(cv2.imread(str(path)), 640)[0]
        cv2.imwrite(str(out / path.name), img)
        lines.append(str((out / path.name).resolve()))
    (out / "dataset.txt").write_text("\n".join(lines) + "\n")
    print(f"{len(lines)} 张校准图，列表在 {out / 'dataset.txt'}")
