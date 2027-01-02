"""转换时盯住编译器的报错：rknn.build() 遇到宽度超限也返回 0，模型照样导出，但在板子上会算错。

没有 REGTASK 不等于一定正确：宽度正好 8192 时编译不报错，板子上却会卡住。转换后仍然要在板子上和 ONNX 对答案。
"""

import contextlib
import os
import sys
import tempfile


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
