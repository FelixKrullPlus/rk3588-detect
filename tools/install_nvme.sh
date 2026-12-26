#!/bin/bash
# 把正在运行的系统（TF 卡）搬到 NVMe 固态，并把引导程序写进 SPI Flash
# 在板子上用 root 运行。只写 /dev/nvme0n1 和 /dev/mtdblock0，不改 TF 卡上的系统
set -euo pipefail
export LC_ALL=C PATH=/usr/sbin:/usr/bin:/sbin:/bin

DISK=/dev/nvme0n1
PART=${DISK}p1
SERIAL=Y6SS10AGT18T
SPI=/dev/mtdblock0
LOADER=$(ls /usr/lib/linux-u-boot-*/rkspi_loader.img)
HOME_DIR=/home/orangepi
SRC=/mnt/nvme_src
DST=/mnt/nvme_dst

exec > >(tee $HOME_DIR/install_nvme.log) 2>&1
die() { echo "停止：$*"; exit 1; }
cleanup() { umount $SRC $DST 2>/dev/null || true; }
trap cleanup EXIT

echo "== 1/6 检查"
[[ $EUID -eq 0 ]] || die "要用 sudo 运行"
[[ $(findmnt -no SOURCE /) == /dev/mmcblk1p1 ]] || die "现在不是从 TF 卡启动的"
[[ $(lsblk -dno SERIAL $DISK | tr -d ' ') == "$SERIAL" ]] || die "固态序列号不对"
! grep -q "^$DISK" /proc/mounts || die "固态正在被使用"
[[ $(blockdev --getsize64 $SPI) -eq 16777216 ]] || die "SPI Flash 大小不对"
[[ $(stat -c %s "$LOADER") -eq 4194304 ]] || die "引导程序文件大小不对"
OLD=$(findmnt -no UUID /)
echo "固态：$(lsblk -dno MODEL,SIZE $DISK)"
SMART=$(smartctl -H -A $DISK || true)
grep -E "overall-health|Percentage Used|Media and Data|Critical Warning" <<<"$SMART" || true
if ! grep -q "overall-health.*PASSED" <<<"$SMART"; then
    [[ ${1:-} == --allow-unhealthy ]] || die "固态健康检查没通过。确定要用，就在命令最后加 --allow-unhealthy"
fi

echo "== 2/6 清空固态，新建一个 ext4 分区"
wipefs -aq ${DISK}p* $DISK || true
wipefs -aq $DISK
echo "start=61440, type=83" | sfdisk -q --label dos $DISK
partprobe $DISK; udevadm settle
OPTS=$(dumpe2fs -h /dev/mmcblk1p1 2>/dev/null | grep "Filesystem features")
FEAT=""
for f in 64bit metadata_csum; do grep -qw $f <<<"$OPTS" || FEAT="$FEAT,^$f"; done
mkfs.ext4 -qF -L opi_ssd ${FEAT:+-O ${FEAT#,}} $PART
NEW=$(blkid -s UUID -o value $PART)
[[ -n $NEW && $NEW != "$OLD" ]] || die "新分区的 UUID 不对"

echo "== 3/6 复制系统（约 6 GB，要几分钟）"
mkdir -p $SRC $DST
mount --bind / $SRC
mount $PART $DST
rsync -aAXHx --info=progress2 --no-inc-recursive --exclude=/tmp/* --exclude=/mnt/* $SRC/ $DST/ || { rc=$?; [[ $rc -eq 24 ]] || die "复制出错，rsync 返回 $rc"; }  # 24：复制时有临时文件消失，正常
echo

echo "== 4/6 把新系统里的磁盘编号改成固态的"
sed -i "s/$OLD/$NEW/g" $DST/etc/fstab $DST/boot/orangepiEnv.txt
grep -q "UUID=$NEW / " $DST/etc/fstab || die "fstab 没改成功"
grep -q "^rootdev=UUID=$NEW" $DST/boot/orangepiEnv.txt || die "orangepiEnv.txt 没改成功"
for f in Image uInitrd boot.scr dtb/rockchip/rk3588-orangepi-5-max.dtb; do
    cmp /boot/$f $DST/boot/$f || die "启动文件 $f 复制后不一致"
done
sync

echo "== 5/6 写引导程序到 SPI Flash（先备份原来的）"
[[ -f $HOME_DIR/spi_backup.img ]] || dd if=$SPI of=$HOME_DIR/spi_backup.img bs=1M status=none
cp -n $HOME_DIR/spi_backup.img $DST$HOME_DIR/
dd if="$LOADER" of=$SPI bs=64K conv=notrunc,fsync status=none
sync; blockdev --flushbufs $SPI; echo 3 > /proc/sys/vm/drop_caches
cmp -n 4194304 "$LOADER" $SPI || die "SPI Flash 读回来和文件不一致，不要关机"

echo "== 6/6 检查文件系统"
chown orangepi: $HOME_DIR/spi_backup.img $HOME_DIR/install_nvme.log
df -h $DST | tail -1
umount $DST
e2fsck -fn $PART
echo "全部完成。旧 UUID $OLD，新 UUID $NEW"
