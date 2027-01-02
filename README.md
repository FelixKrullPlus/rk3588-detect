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

**板端 C++ 流水线**（INT8，1242×375 的视频，只用 4 个大核，频率固定，每组 7 秒）：

| 做的事 | 单线程 | 流水线，1 个 NPU 核 | 流水线，3 个 NPU 核 |
|---|---|---|---|
| 只检测 | 47.7 FPS，延迟 18 ms | 55.8 FPS，69 ms | **157.4 FPS，35 ms** |
| 检测 + 画框 + 存 MJPG 视频 | 22.1 FPS，42 ms | 41.2 FPS，166 ms | 41.0 FPS，216 ms |

- 3 个核是 1 个核的 2.8 倍。每帧推理仍要 17–18 ms，提高的是同时处理的帧数。
- 存视频时瓶颈变成单线程的视频编码（约 24 ms 一帧），加 NPU 核没有用。
- 读视频文件时，流水线的延迟包含在队列里排队的时间，所以比单线程高。实时场景看下面的摄像头结果。
- 不限定大核时，3 个核只有 136.9 FPS：前处理被调度到小核，从 1.0 ms 变成 3.7 ms。

**接摄像头**（海康 2K USB，INT8，MJPG，每组 10 秒，丢帧 0）：

| 分辨率 | 模式 | 帧率 | 延迟中位数 / P95 | 另外：收到画面 + 解码 |
|---|---|---|---|---|
| 1280×720 | 单线程 | 25.0 FPS | 17.6 / 17.7 ms | 36.7 ms |
| 1280×720 | 流水线，3 个 NPU 核 | 24.9 FPS | 17.7 / 18.2 ms | 36.6 ms |
| 1920×1080 | 流水线，3 个 NPU 核 | 24.9 FPS | 17.7 / 18.5 ms | 48.0 ms |

- 帧率由摄像头决定：它标称支持 30 FPS，但不经过本程序直接测，640×360、1280×720、1920×1080 请求 30 时稳定后都是约 25，偶尔更低（约 22），原因没有查清；1280×720 下盖住镜头、对着灯也都是约 25，没有看到和亮暗有关。所以程序默认请求 25。
- 延迟从解码完成算到检测结束，不含曝光和屏幕显示。队列里没有积压，所以和单线程一样是约 18 ms。

![演示画面](results/demo_0027_frame110.jpg)

演示视频用 KITTI raw 的 `2011_09_30_drive_0027`，连续 200 帧，这段录像不在训练集里。

**连续运行 30 分钟**（INT8，3 个 NPU 核，只检测）：284859 帧，每分钟的帧率在 157.4–159.2 FPS 之间，温度 65–70°C，没有降频，没有丢帧。内存从 127 MB 涨到 145 MB，约每帧 66 字节，其中 32 字节是程序自己存的耗时统计，其余没有逐项查明。记录：`results/stability_i8_3core_30min.log`。

C++（TensorRT FP16）和 Python（ONNX FP32）对比：8045 个框对上 8023 个。两边前处理逐像素相同。没对上的逐个检查了 7 个，都来自 FP16 的微小误差碰上 NMS 的临界情况（两个框分数几乎相同，或 IoU 正好在 0.5 附近）。

C++（RKNN，板子）和 Python（RKNN，板子）对比：
- 输入相同时，两边后端的分数完全一致，坐标最多差 0.0001 像素。
- 各自做前处理时，因为 OpenCV 版本不同，缩放后有 5.3% 的像素差 1。最终框的 mAP50-95：INT8 为 0.551 和 0.552，FP16 都是 0.565（置信度门槛 0.25，不能和上表比较）。

**按类别设置信度门槛**：漏掉行人比误报更危险，所以行人用 0.20，其他类别 0.25（`cpp/detector.h` 的 `CONF_THRESHOLDS`）。板端 INT8，1496 张验证图，同类且 IoU ≥ 0.5 算找对：

| 行人门槛 | 找对（共 921） | 误报 | 召回率 | 精确率 |
|---|---|---|---|---|
| 0.25 | 636 | 129 | 0.691 | 0.831 |
| **0.20** | 647 | 188 | 0.702 | 0.775 |
| 0.15 | 666 | 282 | 0.723 | 0.703 |

- 0.20 是在漏检和误报之间的取舍，不是最优点；换场景要重新测。
- 门槛要用最终部署的模型调：从 0.25 降到 0.20，每多找到 1 个行人，FP16 多 3.2 个误报，INT8 多 5.4 个。
- 上面 C++ 和 Python 的对比，两边都用 0.25。

## 我的判断
- **DFL 放在 CPU 上算**：原样转换的模型在电脑模拟器上正确，在板子上坐标最多错 632 像素。DFL 本身没有算错，错的是它后面的拆分和拼接：张量宽 8400，转换工具没有切块，放不进 NPU 的 13 位宽度寄存器，每行只搬了前 208 列。改形状后 DFL 可以留在 NPU 上，但不如放在 CPU 上快，所以仍然剪断。过程和数据见 [`repro_dfl/`](repro_dfl/README.md)。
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
板子：先在电脑上运行 `tools/deploy.sh`，再在板子上运行 `tools/board_bench.sh`。摄像头把视频路径换成编号，例如 `0`，可以加 `--width --height --fps`。

演示视频：
```bash
python tools/kitti_clip.py 2011_09_30_drive_0027 0 200 data/kitti_raw/drive_0027
python make_video.py output/drive_0027.avi 200 data/kitti_raw/drive_0027 10
# 传到板子后：
taskset -c 4-7 cpp/build/realtime models/kitti_i8.rknn output/drive_0027.avi --workers=3 --save=output/demo_0027.avi
```

测试：`cpp/build/test_pipeline`；`cpp/build/test_threshold`；`python cpp/tests/test_dfl.py cpp/build/dfl_check`

画面来自 KITTI 数据集（Geiger 等，KIT），许可证 CC BY-NC-SA 3.0，不可商用；演示画面加了检测框，按同一许可证发布。
