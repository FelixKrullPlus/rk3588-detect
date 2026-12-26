#!/bin/bash
# 只需运行一次，在电脑上：ssh -t opi sudo rk3588-detect-cpp/tools/setup_remote.sh
# 1. 固定频率以后不用输密码：只放行 /usr/local/sbin/fix-freq 这一个程序，它归 root 所有，普通用户改不了
# 2. 网线连接在重启后优先自动连上，而且不当作上网的路
# 撤销：sudo rm /etc/sudoers.d/fix-freq /usr/local/sbin/fix-freq
set -euo pipefail
[[ $EUID == 0 ]] || { echo "要用 sudo 运行"; exit 1; }
install -o root -g root -m 755 "$(dirname "$0")/fix_freq.sh" /usr/local/sbin/fix-freq
tmp=$(mktemp)
echo "orangepi ALL=(root) NOPASSWD: /usr/local/sbin/fix-freq" > "$tmp"
visudo -cqf "$tmp" || { echo "规则有语法错误，没有安装"; rm "$tmp"; exit 1; }  # 写错会让 sudo 整个不能用，所以先检查
install -o root -g root -m 440 "$tmp" /etc/sudoers.d/fix-freq
rm "$tmp"
nmcli con mod pc-direct connection.autoconnect yes connection.autoconnect-priority 10 ipv4.never-default yes
echo "设置完成，现在固定频率："
/usr/local/sbin/fix-freq
