#!/bin/bash
# 板子上运行：长时间稳定性测试。用法：stability.sh 秒数。每分钟记录帧率、温度、内存、风扇、频率。
set -euo pipefail
cd "$(dirname "$0")/.."
taskset -c 4-7 cpp/build/realtime models/kitti_i8.rknn output/kitti_val.avi --workers=3 --loop --seconds="$1" --report=60 2>&1 | grep --line-buffered -v "W RKNN" &
sleep 5
while pid=$(pgrep -x realtime); do
    echo "    $(date +%T) $(($(cat /sys/class/thermal/thermal_zone0/temp) / 1000))°C  内存 $(awk '/VmRSS/{print int($2/1024)}' /proc/$pid/status 2>/dev/null) MB  NPU $(($(cat /sys/class/devfreq/fdab0000.npu/cur_freq) / 1000000)) MHz  大核 $(($(cat /sys/devices/system/cpu/cpufreq/policy4/scaling_cur_freq) / 1000)) MHz"
    for _ in $(seq 60); do sleep 1; pgrep -x realtime >/dev/null || break; done
done
wait
