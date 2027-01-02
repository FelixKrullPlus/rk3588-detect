"""电脑上运行（rknn 环境）：重现“板上的框全错”的转换，只看编译器报了什么，不导出模型。

用法：python repro_dfl/convert_cases.py [模型.onnx]
"""

import os
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
HEAD = "/model.22/"
CASES = [  # 名字，是否先改形状，输出（None = 完整模型）
    ("完整模型", False, None),
    ("剪到 DFL 卷积", False, [HEAD + "dfl/conv/Conv_output_0"]),
    ("剪到 Add_1（只用一半，没有 Split）", False, [HEAD + "Add_1_output_0"]),
    ("剪到 Add_2（多了 Split）", False, [HEAD + "Add_2_output_0"]),
    ("剪到 Concat_2（再多一个 Concat）", False, [HEAD + "Concat_2_output_0"]),
    ("改形状后的完整模型", True, ["output0"]),
]


def build(path, outputs):
    from rknn.api import RKNN

    for rules in ([], ["seperate_conv_rs_split"]):  # 默认设置会崩溃时，关掉出错的那条规则再试
        rknn = RKNN(verbose=False)
        rknn.config(mean_values=[[0] * 3], std_values=[[255] * 3], target_platform="rk3588", disable_rules=rules)
        assert rknn.load_onnx(path, outputs=outputs) == 0
        try:
            if rknn.build(do_quantization=False) == 0:
                return
        except Exception:
            pass
        print("@@CRASH")
    raise SystemExit("两种设置都转换失败")


if __name__ == "__main__":
    if len(sys.argv) == 4 and sys.argv[1] == "--one":
        build(sys.argv[2], sys.argv[3].split(",") if sys.argv[3] else None)
        raise SystemExit
    import onnx

    from fix_dfl_shape import fix

    src = str(Path(sys.argv[1] if len(sys.argv) > 1 else ROOT / "models/wildlife.onnx").resolve())
    with tempfile.TemporaryDirectory() as tmp:
        fixed = f"{tmp}/fixed.onnx"
        onnx.save(fix(onnx.load(src))[0], fixed)
        jobs = []
        for i, (name, use_fixed, outputs) in enumerate(CASES):  # 每个转换开一个进程，同时跑
            cwd = Path(tmp, str(i))
            cwd.mkdir()
            cmd = [sys.executable, __file__, "--one", fixed if use_fixed else src, ",".join(outputs or [])]
            env = {**os.environ, "OMP_NUM_THREADS": "2"}
            jobs.append((name, subprocess.Popen(cmd, cwd=cwd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)))
        for name, job in jobs:
            text = job.communicate()[0].decode(errors="replace")
            state = "失败" if job.returncode else "成功"
            print(f"{name}：转换{state}，默认设置崩溃 {text.count('@@CRASH')} 次，REGTASK {text.count('REGTASK')} 条")
