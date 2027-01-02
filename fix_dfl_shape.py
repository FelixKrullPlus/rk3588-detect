"""改写 YOLOv8 的 ONNX，让 DFL 留在 NPU 上也能算对。只改形状，权重和计算都不变。

原因：导出的模型把 8400 个格子排成一行，4 条边又被编译器放到“批”那一维，形状是 (4, 1, 1, 8400)。
NPU 一次最多处理 8176 宽，转换工具会把太宽的计算切成小块，但沿这一维的 Split、Concat 没有切，
8400 存进 13 位的寄存器变成 208，每行只搬了前 208 列。
办法：把一行 8400 折成 105 行 × 80 列，宽度只有 80。

用法：python fix_dfl_shape.py models/kitti.onnx models/kitti_npu_dfl.onnx
新模型有两个输出：output0 和原来一样，用来对答案；boxes 是 (1, 4, 8400) 的框，上板时和类别分数分开输出。
"""

import sys

import numpy as np
import onnx
from onnx import helper, numpy_helper

HEAD = "/model.22/"  # YOLOv8n 的检测头
MAX_SIDE = 8176  # 编译器自己切块时，每块最多这么宽


def constants(graph):
    """{名字: 数值}，包括 initializer 和 Constant 节点。"""
    values = {i.name: numpy_helper.to_array(i) for i in graph.initializer}
    for node in graph.node:
        if node.op_type == "Constant":
            values[node.output[0]] = numpy_helper.to_array(node.attribute[0].t)
    return values


def fold(total):
    """把 total 个格子折成 (行, 列)，列尽量接近 80。"""
    for width in (80, 100, 64, 60, 40, 20):
        if total % width == 0 and total // width <= MAX_SIDE:
            return total // width, width
    raise SystemExit(f"{total} 个格子折不成合适的形状")


def fix(model):
    graph = model.graph
    nodes = {n.name: n for n in graph.node}
    values = constants(graph)
    centers = values[nodes[HEAD + "Sub"].input[0]]  # (1, 2, 8400) 格子中心
    strides = values[nodes[HEAD + "Mul_2"].input[1]]  # (1, 8400) 每格多少像素
    total = centers.shape[-1]
    h, w = fold(total)
    classes = graph.output[0].type.tensor_type.shape.dim[1].dim_value - 4

    # 删掉 DFL 的 Reshape 之后的节点，只留类别分数的 Sigmoid。
    start = [n.name for n in graph.node].index(HEAD + "dfl/Reshape")
    keep = [n for i, n in enumerate(graph.node) if i < start or n.name == HEAD + "Sigmoid"]
    del graph.node[:]
    graph.node.extend(keep)

    def const(name, value):
        graph.initializer.append(numpy_helper.from_array(np.asarray(value), "fix/" + name))
        return "fix/" + name

    def add(op, inputs, output, **attrs):
        graph.node.append(helper.make_node(op, inputs, [output], name="fix/" + output.split("/")[-1] + "_op", **attrs))
        return output

    # 16 个分数 → 1 个距离。4 条边当成 4 张图，每张 105 × 80。
    shape = const("shape_edges", np.int64([4, 16, h, w]))
    x = add("Reshape", [HEAD + "Concat_output_0", shape], "fix/edges")
    x = add("Softmax", [x], "fix/prob", axis=1)
    x = add("Conv", [x, "model.22.dfl.conv.weight"], "fix/dist_4", kernel_shape=[1, 1])
    dist = add("Reshape", [x, const("shape_dist", np.int64([1, 4, h, w]))], "fix/dist")
    # 距离 → 左上角、右下角 → 中心和宽高 → 乘每格的像素数
    graph.node.append(helper.make_node("Split", [dist, const("two_two", np.int64([2, 2]))],
                                       ["fix/left_top", "fix/right_bottom"], name="fix/split_op", axis=1))
    center = const("centers", centers.reshape(1, 2, h, w))
    p1 = add("Sub", [center, "fix/left_top"], "fix/p1")
    p2 = add("Add", [center, "fix/right_bottom"], "fix/p2")
    mid = add("Div", [add("Add", [p1, p2], "fix/sum"), const("two", np.float32(2))], "fix/mid")
    size = add("Sub", [p2, p1], "fix/size")
    cells = add("Concat", [mid, size], "fix/cells", axis=1)
    boxes = add("Mul", [cells, const("strides", strides.reshape(1, 1, h, w))], "fix/boxes_4d")
    add("Reshape", [boxes, const("shape_boxes", np.int64([1, 4, total]))], "boxes")
    # 和原来一样的输出，也在 105 × 80 上拼好再展开。
    scores = add("Reshape", [HEAD + "Sigmoid_output_0", const("shape_scores", np.int64([1, classes, h, w]))], "fix/scores")
    both = add("Concat", [boxes, scores], "fix/both", axis=1)
    add("Reshape", [both, const("shape_out", np.int64([1, 4 + classes, total]))], "output0")
    graph.output.append(helper.make_tensor_value_info("boxes", onnx.TensorProto.FLOAT, [1, 4, total]))

    used = {name for n in graph.node for name in n.input}
    unused = [i for i in graph.initializer if i.name not in used]
    for i in unused:
        graph.initializer.remove(i)
    model = onnx.shape_inference.infer_shapes(model)
    onnx.checker.check_model(model)
    return model, (h, w)


if __name__ == "__main__":
    if len(sys.argv) != 3:
        raise SystemExit(__doc__)
    fixed, (h, w) = fix(onnx.load(sys.argv[1]))
    onnx.save(fixed, sys.argv[2])
    print(f"{sys.argv[2]}：{h * w} 个格子折成 {h} × {w}")
