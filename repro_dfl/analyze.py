"""电脑上运行（只要 numpy）：看板子算错的数到底是什么。数据是 2027-01-02 在板子上存下来的，不用再上板。

用法：python repro_dfl/analyze.py
"""

from pathlib import Path

import numpy as np

z = np.load(Path(__file__).with_name("board_output.npz"))
strides = np.repeat([8, 16, 32], [6400, 1600, 400])
dist = z["onnx_dist"]  # (4, 8400)：DFL 的正确结果，4 条边的距离，单位是格


def same(a, b, limit):
    return f"{np.mean(np.abs(a - b) < limit) * 100:.1f}%"


print("一、剪到坐标算完为止的模型：第 0 行是中心 x，第 2 行是宽（已经除以 stride）")
board, right = z["cut_boxes"] / strides, z["onnx_boxes"] / strides
for row in (0, 2):
    print(f"  第 {row} 行  0–207 列和正确的框吻合 {same(board[row, :208], right[row, :208], 0.06)}"
          f"；208 列以后和正确的框吻合 {same(board[row, 208:], right[row, 208:], 0.06)}"
          f"，和 DFL 的距离吻合 {same(board[row, 208:], dist[row, 208:], 0.06)}")
print("二、完整模型：第 4–7 行应该是 4 个类别的分数")
for k in range(4):
    row = z["full"][4 + k]
    print(f"  类别 {k}  最大值 {row.max():.2f}（正确 {z['onnx_scores'][k].max():.3f}）"
          f"；208 列以后和第 {k} 条边的距离吻合 {same(row[208:], dist[k, 208:], 0.06)}")
print(f"三、208 从哪来：寄存器存的是宽度 − 1 = 8399，只留低 13 位是 {8399 & 0x1FFF}，所以 NPU 以为宽度是 {(8399 & 0x1FFF) + 1}")
