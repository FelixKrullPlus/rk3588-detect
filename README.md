# rk3588-detect

YOLOv8n（KITTI，8 类）在 RK3588 NPU 上的实时检测：训练 → ONNX → INT8 → 板端 C++ 流水线。

## 架构
```
采集线程 ─► 队列(2) ─► 推理线程 × N（每个线程 1 个 NPU 核）─► 队列(2) ─► 主线程：按帧号排序、画框、存视频
                         letterbox → Backend::run → 挑框 + NMS
```
`Backend` 是统一接口，前后处理和流水线不关心下面是哪种硬件：

| | TensorRT（电脑） | RKNN（板子） |
|---|---|---|
| 输入 | NCHW，RGB，自己除 255 | NHWC，RGB 整数，模型里除 255 |
| DFL | 在模型里 | 在 CPU 上补算（`cpp/dfl.h`） |

## 结果
KITTI 验证集 1496 张。网络耗时是 Python 接口、1 个 NPU 核的中位数。

| 模型 | mAP50 | mAP50-95 | 网络耗时 |
|---|---|---|---|
| ONNX FP32 | 0.850 | 0.598 | — |
| RKNN FP16 | 0.853 | 0.600 | 43.5 ms |
| RKNN INT8 | 0.850 | 0.589 | 18.1 ms |

板端 C++ 流水线的帧率和延迟：**还没测**。

C++（TensorRT FP16）和 Python（ONNX FP32）对比：8045 个框对上 8023 个。两边前处理逐像素相同。没对上的逐个检查了 7 个，都来自 FP16 的微小误差碰上 NMS 的临界情况（两个框分数几乎相同，或 IoU 正好在 0.5 附近）。

C++（RKNN，板子）和 Python（RKNN，板子）对比：
- 输入相同时，两边后端的分数完全一致，坐标最多差 0.0001 像素。
- 各自做前处理时，因为 OpenCV 版本不同，缩放后有 5.3% 的像素差 1。最终框的 mAP50-95：INT8 为 0.551 和 0.552，FP16 都是 0.565（置信度门槛 0.25，不能和上表比较）。

## 我的判断
- **DFL 移出 NPU**：同一个模型在电脑模拟器上正确，在板子上坐标最多错 632 像素。逐段剪断后定位到 DFL，改到 CPU 上算。
- **框和分数拆成两个输出**：框的范围是 0–640，INT8 每格约 2.5；分数最大才 1，合在一起全部变成 0。
- **测速前先固定频率**：内存和 CPU 自动降频时，同一个模型从 41.5 ms 变成 92.2 ms。

## 运行
电脑：
```bash
python build_engine.py models/kitti.onnx models/kitti_fp16.engine   # trt 环境，要几分钟
python make_video.py output/kitti_val.avi                           # 测试视频
cmake -S cpp -B cpp/build && cmake --build cpp/build -j
cpp/build/realtime models/kitti_fp16.engine output/kitti_val.avi --workers=2 --save=output/out.avi
```
板子：先在电脑上运行 `tools/deploy.sh`，再在板子上运行 `tools/board_bench.sh`。摄像头把视频路径换成编号，例如 `0`。

测试：`cpp/build/test_pipeline`；`python cpp/tests/test_dfl.py cpp/build/dfl_check`

KITTI 数据集许可证 CC BY-NC-SA 3.0，不可商用。
