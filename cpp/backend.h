// 推理后端的统一接口。检测程序只认识 Backend，不知道下面是显卡还是 NPU。
#pragma once

#include <memory>
#include <opencv2/opencv.hpp>
#include <string>
#include <vector>

class Backend {
  public:
    // 虚析构：通过基类指针 delete 时，先调用子类的析构函数，否则子类的资源会泄漏。
    virtual ~Backend() = default;

    // 输入：letterbox 后的 640×640 图，BGR，0–255。
    // 输出：(4 + 类别数) × 8400 个数，前 4 行是中心 x、中心 y、宽、高，后面是各类分数。
    // = 0 表示纯虚函数：基类不实现，每个后端必须自己实现。
    virtual std::vector<float> run(const cv::Mat &img) = 0;
};

// 按编译平台创建后端：电脑上是 TensorRT，板子上是 RKNN。
// worker 是第几个推理线程，RKNN 用它决定跑在哪个 NPU 核上。
std::unique_ptr<Backend> make_backend(const std::string &model, int num_classes, int worker);
