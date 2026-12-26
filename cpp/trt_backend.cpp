// TensorRT 后端（电脑）。模型自己不除 255，要 NCHW 的 RGB 小数。
#include "backend.h"

#include <NvInfer.h>
#include <cuda_runtime_api.h>

#include <fstream>
#include <iostream>
#include <iterator>
#include <stdexcept>

namespace {

class Logger : public nvinfer1::ILogger {
    void log(Severity severity, const char *msg) noexcept override {
        if (severity <= Severity::kWARNING) {
            std::cerr << msg << "\n";
        }
    }
};

// 所有后端共用一个 runtime：每个线程各建一个的话，TensorRT 会警告 logger 重复。
// 函数里的 static 变量只初始化一次，C++11 起保证线程安全。
nvinfer1::IRuntime &shared_runtime() {
    static Logger logger;
    static std::unique_ptr<nvinfer1::IRuntime> runtime(nvinfer1::createInferRuntime(logger));
    return *runtime;
}

void check(cudaError_t error) {
    if (error != cudaSuccess) {
        throw std::runtime_error(std::string("CUDA：") + cudaGetErrorString(error));
    }
}

// 一块显存，析构时自动释放（RAII）。
class GpuBuffer {
  public:
    explicit GpuBuffer(size_t bytes) { check(cudaMalloc(&ptr_, bytes)); }
    ~GpuBuffer() { cudaFree(ptr_); }
    GpuBuffer(const GpuBuffer &) = delete;
    GpuBuffer &operator=(const GpuBuffer &) = delete;
    void *get() const { return ptr_; }

  private:
    void *ptr_ = nullptr;
};

class TrtBackend : public Backend {
  public:
    TrtBackend(const std::string &path, int num_classes)
        : output_size_((4 + num_classes) * 8400), input_gpu_(INPUT_SIZE * sizeof(float)),
          output_gpu_(output_size_ * sizeof(float)) {
        std::ifstream file(path, std::ios::binary);
        std::vector<char> data{std::istreambuf_iterator<char>(file),
                               std::istreambuf_iterator<char>()};
        if (data.empty()) {
            throw std::runtime_error("读不到引擎文件：" + path);
        }
        engine_.reset(shared_runtime().deserializeCudaEngine(data.data(), data.size()));
        if (!engine_) {
            throw std::runtime_error("还原引擎失败：" + path);
        }
        context_.reset(engine_->createExecutionContext());
        // 类别数写错时，输出大小对不上，要在这里拦住，否则会越界。
        nvinfer1::Dims dims = context_->getTensorShape("output0");
        if (dims.nbDims != 3 || dims.d[1] * dims.d[2] != static_cast<int64_t>(output_size_)) {
            throw std::runtime_error("模型输出的大小和类别数对不上");
        }
        context_->setTensorAddress("images", input_gpu_.get());
        context_->setTensorAddress("output0", output_gpu_.get());
        check(cudaStreamCreate(&stream_));
    }
    ~TrtBackend() override { cudaStreamDestroy(stream_); }

    std::vector<float> run(const cv::Mat &img) override {
        std::vector<float> input = to_input(img);
        std::vector<float> output(output_size_);
        check(cudaMemcpy(input_gpu_.get(), input.data(), INPUT_SIZE * sizeof(float),
                         cudaMemcpyHostToDevice));
        if (!context_->enqueueV3(stream_)) {
            throw std::runtime_error("执行失败");
        }
        check(cudaStreamSynchronize(stream_)); // 等显卡算完
        check(cudaMemcpy(output.data(), output_gpu_.get(), output_size_ * sizeof(float),
                         cudaMemcpyDeviceToHost));
        return output;
    }

  private:
    static constexpr size_t INPUT_SIZE = 3 * 640 * 640;

    // HWC 的 BGR 整数 → CHW 的 RGB 小数。
    static std::vector<float> to_input(const cv::Mat &img) {
        if (img.rows != 640 || img.cols != 640 || img.type() != CV_8UC3) {
            throw std::runtime_error("输入必须是 640×640 的 BGR 图");
        }
        std::vector<float> out(INPUT_SIZE);
        const size_t plane = 640 * 640;
        for (int row = 0; row < 640; row++) {
            const uchar *p = img.ptr<uchar>(row);
            for (int col = 0; col < 640; col++, p += 3) {
                size_t i = row * 640 + col;
                out[i] = p[2] / 255.0f;
                out[plane + i] = p[1] / 255.0f;
                out[2 * plane + i] = p[0] / 255.0f;
            }
        }
        return out;
    }

    // 析构顺序和声明相反：context 要在 engine 之前释放。
    size_t output_size_;
    std::unique_ptr<nvinfer1::ICudaEngine> engine_;
    std::unique_ptr<nvinfer1::IExecutionContext> context_;
    GpuBuffer input_gpu_;
    GpuBuffer output_gpu_;
    cudaStream_t stream_ = nullptr;
};

} // namespace

std::unique_ptr<Backend> make_backend(const std::string &model, int num_classes, int) {
    return std::make_unique<TrtBackend>(model, num_classes);
}
