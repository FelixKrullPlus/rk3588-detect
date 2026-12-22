"""电脑上运行（rknn 环境）：逐层比较 INT8 和浮点的输出，找出误差大的层。

用法：python analyze_layers.py 图片（已做好 letterbox） 输出文件夹
"""

import sys

from rknn.api import RKNN

from convert import DATASET_PATH, OUTPUTS

if __name__ == "__main__":
    rknn = RKNN()
    rknn.config(mean_values=[[0, 0, 0]], std_values=[[255, 255, 255]], target_platform="rk3588")
    if rknn.load_onnx("models/kitti.onnx", outputs=OUTPUTS) != 0:
        raise SystemExit("读模型失败")
    if rknn.build(do_quantization=True, dataset=DATASET_PATH) != 0:
        raise SystemExit("转换失败")
    # target=None：用电脑模拟器算，不连板子。结果写到 输出文件夹/error_analysis.txt。
    if rknn.accuracy_analysis(inputs=[sys.argv[1]], output_dir=sys.argv[2], target=None) != 0:
        raise SystemExit("分析失败")
    rknn.release()
