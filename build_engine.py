"""电脑上运行（trt 环境）：ONNX → TensorRT FP16 引擎，给 C++ 的 TensorRT 后端用。

用法：python build_engine.py models/kitti.onnx models/kitti_fp16.engine
"""

import sys

import tensorrt as trt

onnx, out = sys.argv[1:3]
logger = trt.Logger(trt.Logger.WARNING)
builder = trt.Builder(logger)
network = builder.create_network()
parser = trt.OnnxParser(network, logger)
with open(onnx, "rb") as f:
    if not parser.parse(f.read()):
        raise SystemExit("\n".join(str(parser.get_error(i)) for i in range(parser.num_errors)))
config = builder.create_builder_config()
config.set_flag(trt.BuilderFlag.FP16)
engine = builder.build_serialized_network(network, config)
if engine is None:
    raise SystemExit("构建失败")
with open(out, "wb") as f:
    f.write(engine)
print("存到", out)
