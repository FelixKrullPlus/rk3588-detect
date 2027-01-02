import sys
from rknn.api import RKNN

from rknn_guard import check_width, fail_on_regtask

DATASET_PATH = 'data/calib/dataset.txt'    # INT8 校准图列表，由 make_calib.py 生成；FP16 时不用
DEFAULT_RKNN_PATH = 'models/wildlife_fp16.rknn'
DEFAULT_QUANT = False                      # False = FP16（float_dtype 默认就是 float16）
# 在 DFL 之前把模型剪断，DFL 在 CPU 上补算。原样留在 NPU 上，坐标会全错：DFL 后面的 Split、Concat 宽 8400，
# 转换工具没有切块。改形状后可以留在 NPU 上（convert_npu_dfl.py），但比在 CPU 上算慢，所以仍然剪断。
OUTPUTS = [
    '/model.22/Concat_output_0',   # (1, 64, 8400)：4 条边 × 16 个分数，还没做 softmax
    '/model.22/Sigmoid_output_0',  # (1, 类别数, 8400)：每类的分数，0–1
]

def parse_arg():
    if len(sys.argv) < 3:
        print("Usage: python3 {} onnx_model_path [platform] [dtype(optional)] [output_rknn_path(optional)]".format(sys.argv[0]));
        print("       platform choose from [rk3562, rk3566, rk3568, rk3576, rk3588, rv1103, rv1106, rv1126b, rv1109, rv1126, rk1808]")
        print("       dtype choose from [i8, fp] for [rk3562, rk3566, rk3568, rk3576, rk3588, rv1126b]")
        print("       dtype choose from [u8, fp] for [rv1109, rv1126, rk1808]")
        print("       dtype choose from [i8] for [rv1103, rv1106]")
        exit(1)

    model_path = sys.argv[1]
    platform = sys.argv[2]

    do_quant = DEFAULT_QUANT
    if len(sys.argv) > 3:
        model_type = sys.argv[3]
        if model_type not in ['i8', 'u8', 'fp']:
            print("ERROR: Invalid model type: {}".format(model_type))
            exit(1)
        elif model_type in ['i8', 'u8']:
            do_quant = True
        else:
            do_quant = False

    if len(sys.argv) > 4:
        output_path = sys.argv[4]
    else:
        output_path = DEFAULT_RKNN_PATH

    return model_path, platform, do_quant, output_path

if __name__ == '__main__':
    model_path, platform, do_quant, output_path = parse_arg()

    # Create RKNN object
    rknn = RKNN(verbose=False)

    # Pre-process config
    print('--> Config model')
    # NPU 在第一层之前对每个像素算 (x - 0) / 255，所以板上代码直接交 0–255 的整数，自己不要再除
    rknn.config(mean_values=[[0, 0, 0]], std_values=[
                    [255, 255, 255]], target_platform=platform)
    print('done')

    # Load model
    print('--> Loading model')
    ret = rknn.load_onnx(model=model_path, outputs=OUTPUTS)
    if ret != 0:
        print('Load model failed!')
        exit(ret)
    print('done')

    # Build model
    print('--> Building model')
    with fail_on_regtask():  # 宽度超限时 build 也返回 0，要自己检查
        ret = rknn.build(do_quantization=do_quant, dataset=DATASET_PATH)
    if ret != 0:
        print('Build model failed!')
        exit(ret)
    print('done')

    # Export rknn model
    print('--> Export rknn model')
    ret = rknn.export_rknn(output_path)
    if ret != 0:
        print('Export rknn model failed!')
        exit(ret)
    check_width(output_path)
    print('done')

    # Release
    rknn.release()
