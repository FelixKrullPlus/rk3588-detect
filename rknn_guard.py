"""转换时检查宽度有没有超限：超限时 rknn.build() 也返回 0，模型照样导出，但在板子上会算错或卡住。

两种情况都来自同一个缺陷：沿批维度的 Split、Concat，转换工具没有把太宽的张量切成小块。
- 宽度大于 8192：13 位的寄存器放不下，编译器报 REGTASK → fail_on_regtask()
- 宽度 8177–8192：放得下，所以不报错，但宽 8192 的模型在板子上会卡住 → check_width()
"""

import contextlib
import os
import sys
import tempfile

import numpy as np

MAX_WIDTH = 8176  # 编译器自己切块时，每块最多这么宽


@contextlib.contextmanager
def fail_on_regtask():
    """with 里面如果出现 REGTASK 报错，就抛异常，不让错的模型导出。

    报错是底层 C++ 库直接写到终端的，Python 的 sys.stdout 抓不到，所以要在文件描述符这一层接住。
    """
    sys.stdout.flush()
    sys.stderr.flush()
    saved = os.dup(1), os.dup(2)
    with tempfile.TemporaryFile() as log:
        os.dup2(log.fileno(), 1)
        os.dup2(log.fileno(), 2)
        try:
            yield
        finally:
            sys.stdout.flush()
            sys.stderr.flush()
            os.dup2(saved[0], 1)
            os.dup2(saved[1], 2)
            os.close(saved[0])
            os.close(saved[1])
            log.seek(0)
            text = log.read().decode(errors="replace")
            sys.stdout.write(text)
            sys.stdout.flush()
    bad = [line for line in text.splitlines() if "REGTASK" in line]
    if bad:
        raise RuntimeError(
            f"编译器报了 {len(bad)} 条 REGTASK（寄存器放不下），这个模型在板子上会算错。第一条：\n{bad[0]}"
        )


def check_width(path):
    """读 .rknn 里的寄存器指令，有任务宽于 8176 就删掉模型并抛异常。

    每条指令 64 位：高 16 位是模块（0x1001 = DPU），中间 32 位是值，低 16 位是地址（0x4030 = 宽度 − 1）。
    格式没有官方文档，是对照 Linux 内核的 drivers/accel/rocket 查出来的。
    """
    with open(path, "rb") as f:
        data = f.read()
    widest = 0
    for start in range(8):  # 不确定指令从哪个字节对齐，8 种都试
        words = np.frombuffer(data, "<u8", (len(data) - start) // 8, start)
        hit = words[((words >> np.uint64(48)) == 0x1001) & ((words & np.uint64(0xFFFF)) == 0x4030)]
        if len(hit):
            widest = max(widest, int(((hit >> np.uint64(16)) & np.uint64(0xFFFFFFFF)).max()) + 1)
    if widest == 0:
        raise RuntimeError(f"{path} 里没找到宽度指令，文件格式可能变了，这项检查失效")
    if widest > MAX_WIDTH:
        os.remove(path)
        raise RuntimeError(f"有任务宽 {widest}，超过 {MAX_WIDTH}，在板子上可能卡住；已删除 {path}")
