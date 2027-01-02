"""电脑上运行（只要 numpy）：照编译器写下的搬运任务推算板子会得到什么，再和板子的真实输出比。

用法：python repro_dfl/simulate.py

.rknn 里的寄存器指令写着：Split 和 Concat 的搬运任务宽度是 208（8400 存进 13 位后的结果）。
每个任务一次搬 2 行或 4 行。写的时候每行间隔 8400，是对的；读的时候每行间隔是 208，
所以从第 2 行起，读到的是第 1 行第 208、416、624 列开始的数。没写到的地方留着内存里的旧数据。
"""

from pathlib import Path

import numpy as np

W = 8400
ROW = W * 16  # 一行占的字节数：每个位置 8 个 FP16
z = np.load(Path(__file__).with_name("board_output.npz"))
grids = [(8, 80), (16, 40), (32, 20)]
centers = np.float16(np.concatenate([np.stack([np.tile(np.arange(n), n), np.repeat(np.arange(n), n)]) + 0.5 for _, n in grids], 1))
strides = np.float16(np.concatenate([np.full(n * n, s) for s, n in grids]))

# 张量在 NPU 内存里的起始地址，来自编译日志。地址有重叠，所以旧数据会留到后面。
CUT = dict(prob=0x20D00, dist=0x127500, lt=0x20D00, rb=0x62700, p1=0xA4100, p2=0x20D00, mid=0xE5B00, size=0x62700, cat=0x127500)
FULL = dict(logit=0x0, sigmoid=0x20D00, score=0x62700, prob=0xE5B00, dist=0x1EC300, lt=0x0, rb=0xE5B00, p1=0x127500,
            p2=0x0, mid=0x168F00, size=0xE5B00, cat=0x1AA900, box=0xE5B00, out=0x168F00)


def simulate(at, split_width=208, concat_width=208):
    memory = np.zeros(0x400000 // 16, np.float16)  # 每个位置只记 8 个数里的第 1 个，够用了

    def put(name, rows):
        for i, row in enumerate(rows):
            start = (at[name] + i * ROW) // 16
            memory[start : start + W] = row

    def get(name, rows):
        start = at[name] // 16
        return memory[start : start + rows * W].reshape(rows, W).copy()

    def copy(src, dst, rows, width):
        for i in range(rows):
            a, b = src // 16 + i * width, dst // 16 + i * W  # 读的间隔是 width，写的间隔是 8400
            memory[b : b + width] = memory[a : a + width].copy()

    if "score" in at:
        put("logit", z["onnx_logits"][:1])
        put("sigmoid", z["onnx_scores"][:1])
        put("score", z["onnx_scores"])
    put("prob", z["onnx_prob_0_8"])  # 4 条边 × 第 0、8 个概率
    put("dist", z["onnx_dist"])
    copy(at["dist"], at["lt"], 2, split_width)  # Split：左、上
    copy(at["dist"] + 2 * ROW, at["rb"], 2, split_width)  # Split：右、下
    p1, p2 = centers - get("lt", 2), centers + get("rb", 2)
    put("p1", p1)
    put("p2", p2)
    put("mid", (p1 + p2) / np.float16(2))
    put("size", p2 - p1)
    copy(at["mid"], at["cat"], 2, concat_width)  # Concat：中心
    copy(at["size"], at["cat"] + 2 * ROW, 2, concat_width)  # Concat：宽高
    boxes = get("cat", 4) * strides
    if "out" not in at:
        return boxes
    put("box", boxes)
    copy(at["box"], at["out"], 4, concat_width)  # 最后一次 Concat：框
    copy(at["score"], at["out"] + 4 * ROW, 4, concat_width)  # 最后一次 Concat：类别分数
    return get("out", 8)


def report(title, got, board):
    print(title)
    for r, (a, b) in enumerate(zip(np.float32(got), np.float32(board))):
        limit = 0.3 if np.abs(b).max() > 20 else 0.02  # 整行都是小数时，允许的误差也要小
        ok = np.abs(a - b) <= np.maximum(0.02 * np.abs(b), limit)
        print(f"  第 {r} 行  0–207 列吻合 {ok[:208].mean() * 100:5.1f}%  208 列以后吻合 {ok[208:].mean() * 100:5.1f}%")


if __name__ == "__main__":
    report("完整模型（4 行框 + 4 行类别分数）", simulate(FULL), z["full"])
    report("剪到坐标算完", simulate(CUT), z["cut_boxes"])
    report("对照：假设 Split 没有错，只有 Concat 错", simulate(CUT, split_width=W), z["cut_boxes"])
    report("对照：假设 Concat 没有错，只有 Split 错", simulate(CUT, concat_width=W), z["cut_boxes"])
