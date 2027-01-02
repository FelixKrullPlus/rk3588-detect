// RKNN 后端（RK3588 的 NPU）。模型自己除 255，要 NHWC 的 RGB 整数。
// 模型的第一个输出是 64 × 8400 的分数时，DFL 在 CPU 上补算；是 4 × 8400 时，DFL 已经在 NPU 上算完。
#include "backend.h"
#include "dfl.h"

#include <cstring>
#include <fstream>
#include <iterator>
#include <rknn_api.h>
#include <stdexcept>

namespace {

void check(int code, const char *what) {
    if (code != RKNN_SUCC) {
        throw std::runtime_error(std::string(what) + " 失败，错误码 " + std::to_string(code));
    }
}

class RknnBackend : public Backend {
  public:
    RknnBackend(const std::string &path, int num_classes, int worker) : num_classes_(num_classes) {
        std::ifstream file(path, std::ios::binary);
        std::vector<char> data{std::istreambuf_iterator<char>(file),
                               std::istreambuf_iterator<char>()};
        if (data.empty()) {
            throw std::runtime_error("读不到模型：" + path);
        }
        check(rknn_init(&ctx_, data.data(), data.size(), 0, nullptr), "rknn_init");
        try {
            const rknn_core_mask cores[] = {RKNN_NPU_CORE_0, RKNN_NPU_CORE_1, RKNN_NPU_CORE_2};
            check(rknn_set_core_mask(ctx_, cores[worker % 3]), "rknn_set_core_mask");
            rknn_input_output_num num{};
            check(rknn_query(ctx_, RKNN_QUERY_IN_OUT_NUM, &num, sizeof(num)), "rknn_query");
            if (num.n_input != 1 || num.n_output != 2) {
                throw std::runtime_error("模型应该有 1 个输入、2 个输出（框的分数、类别分数）");
            }
            uint32_t elems[2];
            for (uint32_t i = 0; i < 2; i++) {
                rknn_tensor_attr attr{};
                attr.index = i;
                check(rknn_query(ctx_, RKNN_QUERY_OUTPUT_ATTR, &attr, sizeof(attr)), "rknn_query");
                elems[i] = attr.n_elems;
            }
            decoded_ = elems[0] == 4 * 8400;
            if ((!decoded_ && elems[0] != 64 * 8400) ||
                elems[1] != static_cast<uint32_t>(num_classes) * 8400) {
                throw std::runtime_error("模型输出的大小和类别数对不上");
            }
        } catch (...) {
            rknn_destroy(ctx_); // 构造函数抛异常时析构函数不会运行，要自己释放
            throw;
        }
    }
    ~RknnBackend() override { rknn_destroy(ctx_); }
    RknnBackend(const RknnBackend &) = delete;
    RknnBackend &operator=(const RknnBackend &) = delete;

    std::vector<float> run(const cv::Mat &img) override {
        if (img.rows != 640 || img.cols != 640 || img.type() != CV_8UC3) {
            throw std::runtime_error("输入必须是 640×640 的 BGR 图");
        }
        cv::Mat rgb;
        cv::cvtColor(img, rgb, cv::COLOR_BGR2RGB);

        rknn_input input{};
        input.index = 0;
        input.buf = rgb.data;
        input.size = 640 * 640 * 3;
        input.type = RKNN_TENSOR_UINT8;
        input.fmt = RKNN_TENSOR_NHWC;
        check(rknn_inputs_set(ctx_, 1, &input), "rknn_inputs_set");
        check(rknn_run(ctx_, nullptr), "rknn_run");

        rknn_output outputs[2]{};
        for (uint32_t i = 0; i < 2; i++) {
            outputs[i].index = i;
            outputs[i].want_float = 1; // 让运行库把 INT8 / FP16 转成 float
        }
        check(rknn_outputs_get(ctx_, 2, outputs, nullptr), "rknn_outputs_get");
        const float *boxes = static_cast<const float *>(outputs[0].buf);
        const float *scores = static_cast<const float *>(outputs[1].buf);
        std::vector<float> result((4 + num_classes_) * 8400);
        if (decoded_) {
            std::memcpy(result.data(), boxes, 4 * 8400 * sizeof(float));
        } else {
            decode_dfl(boxes, scores, num_classes_, 0.05f, result.data());
        }
        std::memcpy(result.data() + 4 * 8400, scores, num_classes_ * 8400 * sizeof(float));
        check(rknn_outputs_release(ctx_, 2, outputs), "rknn_outputs_release");
        return result;
    }

  private:
    int num_classes_;
    bool decoded_ = false; // 第一个输出已经是框的坐标，不用再算 DFL
    rknn_context ctx_ = 0;
};

} // namespace

std::unique_ptr<Backend> make_backend(const std::string &model, int num_classes, int worker) {
    return std::make_unique<RknnBackend>(model, num_classes, worker);
}
