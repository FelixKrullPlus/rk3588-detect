#!/bin/bash
# 电脑上运行：把代码、模型、测试视频和 RKNN 头文件传到板子（ssh 别名 opi）。
set -euo pipefail
cd "$(dirname "$0")/.."
HEADER=${RKNN_HEADER:-$HOME/code/rknn_model_zoo/3rdparty/rknpu2/include/rknn_api.h}
ssh opi 'mkdir -p ~/rk3588-detect-cpp/{models,output,include}'
rsync -a --exclude 'build*' cpp tools opi:rk3588-detect-cpp/
rsync -a models/kitti_fp16.rknn models/kitti_i8.rknn opi:rk3588-detect-cpp/models/
rsync -a output/kitti_val.avi opi:rk3588-detect-cpp/output/
rsync -a "$HEADER" opi:rk3588-detect-cpp/include/
echo "传好了。下一步：ssh opi，然后 cd ~/rk3588-detect-cpp && tools/board_bench.sh"
