#!/bin/bash
# 板子上运行，要 sudo。测速前固定内存、大核和 NPU 的频率；重启后自动恢复。
# 用法：sudo ./fix_freq.sh        恢复：sudo ./fix_freq.sh off
[[ $EUID == 0 ]] || { echo "要用 sudo 运行"; exit 1; }
dmc=performance cpu=performance npu=performance
[[ ${1:-} == off ]] && dmc=dmc_ondemand cpu=ondemand npu=rknpu_ondemand
echo $dmc > /sys/class/devfreq/dmc/governor
for p in 4 6; do echo $cpu > /sys/devices/system/cpu/cpufreq/policy$p/scaling_governor; done
echo $npu > /sys/class/devfreq/fdab0000.npu/governor 2>/dev/null
echo "内存 $(($(cat /sys/class/devfreq/dmc/cur_freq) / 1000000)) MHz"
echo "大核 $(($(cat /sys/devices/system/cpu/cpufreq/policy4/scaling_cur_freq) / 1000)) MHz"
echo "NPU  $(($(cat /sys/class/devfreq/fdab0000.npu/cur_freq) / 1000000)) MHz"
