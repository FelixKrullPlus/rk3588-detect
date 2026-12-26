"""只下载 KITTI raw 一段录像里的前视彩色图（image_02），不下整个压缩包。

默认走系统线路；环境变量 DIRECT=1 时绑定物理网卡直连（2026-12-26 实测只有 13 KB/s，太慢）。

用法：python kitti_clip.py 2011_09_30_drive_0027 开始帧 帧数 [输出文件夹]    不给输出文件夹就只算大小
"""

import io
import os
import re
import subprocess
import sys
import time
import zipfile
import zlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HOST = "s3.eu-central-1.amazonaws.com"
drive, start, count = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
URL = f"https://{HOST}/avg-kitti/raw_data/{drive}/{drive}_sync.zip"
BASE = ["curl", "-sSf", "--retry", "4", "-m", "180"]
if os.environ.get("DIRECT"):
    devices = subprocess.check_output(["nmcli", "-t", "-f", "DEVICE,TYPE,STATE", "device"], text=True)
    nic = next(x.split(":")[0] for x in devices.splitlines() if x.endswith("wifi:connected"))
    dns = subprocess.check_output(
        ["curl", "-s", "-m", "10", "--interface", nic, "--resolve", "dns.alidns.com:443:223.5.5.5",
         f"https://dns.alidns.com/resolve?name={HOST}&type=A"], text=True)  # fmt: skip
    ip = re.findall(r'"data":"([\d.]+)"', dns)[0]
    BASE += ["--noproxy", "*", "--interface", nic, "--resolve", f"{HOST}:443:{ip}"]


def fetch(a, b):
    """下载 [a, b) 这一段字节。"""
    data = subprocess.run([*BASE, "-r", f"{a}-{b - 1}", URL], capture_output=True, check=True).stdout
    if len(data) != b - a:
        raise RuntimeError(f"少了 {b - a - len(data)} 字节")
    return data


head = subprocess.check_output([*BASE, "-I", URL], text=True)
size = int(next(x.split(":")[1] for x in head.splitlines() if x.lower().startswith("content-length")))


class Remote(io.RawIOBase):
    """让 zipfile 以为这是本地文件，读到哪里才下载哪里。只用来读目录。"""

    pos = 0

    def seekable(self):
        return True

    def readable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, off, whence=0):
        self.pos = {0: 0, 1: self.pos, 2: size}[whence] + off
        return self.pos

    def read(self, n=-1):
        n = size - self.pos if n < 0 else min(n, size - self.pos)
        data = fetch(self.pos, self.pos + n) if n else b""
        self.pos += n
        return data


infos = sorted((i for i in zipfile.ZipFile(Remote()).infolist() if "/image_02/data/" in i.filename and i.filename.endswith(".png")), key=lambda i: i.filename)
todo = infos[start : start + count]
print(f"前视图共 {len(infos)} 帧，取 {len(todo)} 帧，{sum(i.compress_size for i in todo) / 1e6:.0f} MB", flush=True)
if len(sys.argv) < 5:
    sys.exit()
out = Path(sys.argv[4])
out.mkdir(parents=True, exist_ok=True)


def get(i):
    path = out / Path(i.filename).name
    if path.exists() and path.stat().st_size == i.file_size:
        return 0
    raw = fetch(i.header_offset, min(size, i.header_offset + i.compress_size + 1024))
    skip = 30 + int.from_bytes(raw[26:28], "little") + int.from_bytes(raw[28:30], "little")  # 本地文件头的长度
    body = raw[skip : skip + i.compress_size]
    body = body if i.compress_type == 0 else zlib.decompress(body, -15)
    if zlib.crc32(body) != i.CRC:
        raise RuntimeError(f"校验不对：{i.filename}")
    path.write_bytes(body)
    return len(raw)


t = time.time()
with ThreadPoolExecutor(8) as pool:
    got = sum(pool.map(get, todo))
print(f"完成，{got / 1e6:.0f} MB，用时 {time.time() - t:.0f} 秒，校验全部通过")
