"""把 DFL 留在 NPU 上的转换：先用 fix_dfl_shape.py 改形状，再转成 RKNN。用 rknn 环境运行。

用法：python convert_npu_dfl.py 模型.onnx 输出.rknn fp|i8|mix
fp：全部 FP16。i8：全部 INT8。mix：网络用 INT8，DFL 和后面的坐标计算用 FP16。
"""

import os
import re
import sys
import tempfile
from pathlib import Path

import onnx
from rknn.api import RKNN

from fix_dfl_shape import HEAD, fix
from rknn_guard import check_width, fail_on_regtask

DATASET = Path("data/calib/dataset.txt")
OUTPUTS = ["boxes", HEAD + "Sigmoid_output_0"]  # 框和分数分开：范围差太多，INT8 不能共用一个 scale


def check(code, what):
    if code != 0:
        raise SystemExit(f"{what} 失败")


def new_rknn():
    rknn = RKNN(verbose=False)
    rknn.config(mean_values=[[0] * 3], std_values=[[255] * 3], target_platform="rk3588")
    return rknn


if __name__ == "__main__":
    src, dst, mode = sys.argv[1:4]
    if mode not in ("fp", "i8", "mix"):
        raise SystemExit(__doc__)
    dst = Path(dst).resolve()
    with tempfile.TemporaryDirectory() as tmp:  # 混合量化会在当前目录留下中间文件
        fixed = f"{tmp}/fixed.onnx"
        onnx.save(fix(onnx.load(src))[0], fixed)
        root = DATASET.parent.resolve()
        images = [root / Path(line).name for line in DATASET.read_text().split()] if mode != "fp" else []
        Path(tmp, "dataset.txt").write_text("\n".join(map(str, images)))
        os.chdir(tmp)

        rknn = new_rknn()
        check(rknn.load_onnx(fixed, outputs=OUTPUTS), "读模型")
        with fail_on_regtask():
            if mode != "mix":
                check(rknn.build(do_quantization=mode == "i8", dataset="dataset.txt"), "转换")
            else:
                check(rknn.hybrid_quantization_step1(dataset="dataset.txt"), "混合量化第 1 步")
                cfg = Path("fixed.quantization.cfg")
                text = cfg.read_text()
                # 第 2 个冒号后面列出了每个张量；挑出 DFL 之后、会算的那些，改成 FP16。常量不能列进去。
                const = {i.name for i in onnx.load(fixed).graph.initializer}
                tail = [n for n in re.findall(r"^    (fix/\S+|boxes):$", text, re.M)
                        if n not in const and not re.search(r"_dup\d+$|_i\d+$", n)]
                text, count = re.subn(r"custom_quantize_layers: *\{\}", "custom_quantize_layers:\n"
                                      + "\n".join(f"    {n}: float16" for n in tail), text)
                assert count == 1 and "boxes" in tail, "配置文件的格式变了"
                cfg.write_text(text)
                rknn.release()
                rknn = new_rknn()
                check(rknn.hybrid_quantization_step2("fixed.model", "fixed.data", str(cfg)), "混合量化第 2 步")
        check(rknn.export_rknn(str(dst)), "导出")
        check_width(dst)
        rknn.release()
    print(f"转好了：{dst}")
