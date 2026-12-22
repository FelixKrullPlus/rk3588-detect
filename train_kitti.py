"""在 KITTI（8 类街景目标）上微调 YOLOv8n，再导出 ONNX。电脑上用 dl 环境运行。"""

import argparse
import shutil
from pathlib import Path

from ultralytics import YOLO

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--name", default="kitti")
    args = parser.parse_args()

    model = YOLO("yolov8n.pt")  # 从 COCO 预训练权重开始微调
    model.train(
        data="kitti.yaml",
        epochs=args.epochs,
        imgsz=640,
        batch=16,
        seed=0,
        project=str(Path("runs").resolve()),  # 结果存到 runs/<name>/
        name=args.name,
        exist_ok=True,
    )

    # 用验证集上最好的那一轮导出，不用最后一轮。
    best = YOLO(f"runs/{args.name}/weights/best.pt")
    onnx_path = best.export(format="onnx", imgsz=640)
    shutil.copy(onnx_path, f"models/{args.name}.onnx")
    print(f"导出到：models/{args.name}.onnx")
