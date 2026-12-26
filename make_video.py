"""把一个文件夹里的 PNG 拼成视频。

用法：python make_video.py 输出.avi [帧数] [图片文件夹] [帧率]
默认用 KITTI 验证图：画面不连续，只用来测速度和稳定性。
"""

import sys
from pathlib import Path

import cv2

out, count = sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 600
folder = sys.argv[3] if len(sys.argv) > 3 else "data/kitti/images/val"
fps = int(sys.argv[4]) if len(sys.argv) > 4 else 30
files = sorted(Path(folder).glob("*.png"))[:count]
writer = cv2.VideoWriter(out, cv2.VideoWriter_fourcc(*"MJPG"), fps, (1242, 375))
for f in files:
    writer.write(cv2.resize(cv2.imread(str(f)), (1242, 375)))
writer.release()
print(out, len(files), "帧")
