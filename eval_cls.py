"""电脑上运行（dl 环境）：每个类别找到多少、误报多少。和标注框同类、IoU ≥ 0.5 才算找到。

用法：python eval_cls.py 改动前.txt 改动后.txt
"""

import sys
from collections import defaultdict
from pathlib import Path

import cv2

from iou import iou

NAMES = ["car", "van", "truck", "pedestrian", "person_sitting", "cyclist", "tram", "misc"]
VAL = Path("data/kitti/images/val")


def load_truth():
    truth = defaultdict(list)
    for p in VAL.glob("*.png"):
        h, w = cv2.imread(str(p)).shape[:2]
        label = Path("data/kitti/labels/val") / f"{p.stem}.txt"
        for line in label.read_text().splitlines() if label.exists() else []:
            c, x, y, bw, bh = map(float, line.split()[:5])
            truth[p.name, int(c)].append(
                ((x - bw / 2) * w, (y - bh / 2) * h, (x + bw / 2) * w, (y + bh / 2) * h)
            )
    return truth


def count(path, truth):
    """返回 {类别: [检出框数, 找对的框数]}。每个标注框只能被用一次，分数高的框先挑。"""
    boxes = defaultdict(list)
    for line in open(path):
        name, c, *v = line.split("\t")
        conf, *box = map(float, v)
        boxes[name, int(c)].append((conf, box))
    result = defaultdict(lambda: [0, 0])
    for key, found in boxes.items():
        rest = list(truth.get(key, []))
        for _, box in sorted(found, key=lambda b: b[0], reverse=True):
            result[key[1]][0] += 1
            best = max(rest, key=lambda t: iou(t, box), default=None)
            if best is not None and iou(best, box) >= 0.5:
                rest.remove(best)
                result[key[1]][1] += 1
    return result


if __name__ == "__main__":
    truth = load_truth()
    total = defaultdict(int)
    for (_, c), t in truth.items():
        total[c] += len(t)
    for path in sys.argv[1:]:
        print(path)
        result = count(path, truth)
        for c, name in enumerate(NAMES):
            n, ok = result[c]
            print(f"  {name:15} 标注 {total[c]:5}  检出 {n:5}  找对 {ok:5}  误报 {n - ok:4}  "
                  f"召回率 {ok / max(total[c], 1):.3f}  精确率 {ok / max(n, 1):.3f}")
