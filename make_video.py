"""把 KITTI 验证图拼成一段测试视频。画面不连续，只用来测速度和稳定性。

用法：python make_video.py output/kitti_val.avi [帧数]
"""

import sys
from pathlib import Path

import cv2

out, count = sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 600
files = sorted(Path("data/kitti/images/val").glob("*.png"))[:count]
writer = cv2.VideoWriter(out, cv2.VideoWriter_fourcc(*"MJPG"), 30, (1242, 375))
for f in files:
    writer.write(cv2.resize(cv2.imread(str(f)), (1242, 375)))
writer.release()
print(out, len(files), "帧")
