#!/bin/bash
# 板子上运行：编译 → 单元测试 → 性能对比表。约 2 分钟。
# 长时间稳定性测试：cpp/build/realtime models/kitti_i8.rknn output/kitti_val.avi --workers=3 --loop --seconds=1800
set -euo pipefail
cd "$(dirname "$0")/.."
cmake -S cpp -B cpp/build -DRKNN_INCLUDE="$PWD/include" >/dev/null
cmake --build cpp/build -j4 | grep -E 'error|warning|Built' || true
cpp/build/test_pipeline

echo "== 频率（测速前要固定，见笔记 04-npu-benchmark）"
fixed=1
for f in /sys/class/devfreq/dmc/governor /sys/devices/system/cpu/cpufreq/policy{4,6}/scaling_governor; do
    g=$(cat "$f"); echo "$f: $g"; [[ $g == performance ]] || fixed=0
done
if [[ $fixed == 0 ]]; then
    echo "频率没固定，结果不可信。先运行（要 sudo 密码）："
    echo "  echo performance | sudo tee /sys/class/devfreq/dmc/governor /sys/devices/system/cpu/cpufreq/policy{4,6}/scaling_governor"
    [[ ${1:-} == --anyway ]] || exit 1
fi

for model in kitti_fp16 kitti_i8; do
    for mode in --single --workers=1 --workers=3; do
        echo "== $model $mode  （$(($(cat /sys/class/thermal/thermal_zone0/temp) / 1000))°C）"
        cpp/build/realtime models/$model.rknn output/kitti_val.avi --loop --seconds=10 $mode
    done
done
