// 用假后端测流水线：不丢、不乱序、框和画面对得上、出错能退出、能中途停、能丢帧。
#include "../pipeline.h"

#include <chrono>
#include <iostream>
#include <random>

#define CHECK(x)                                                                                   \
    if (!(x)) {                                                                                    \
        std::cerr << "没通过：" #x "，第 " << __LINE__ << " 行\n";                                 \
        std::exit(1);                                                                              \
    }

// 随机睡一会儿，让多个线程完成的顺序打乱；把画面的灰度写进置信度，用来核对。
class FakeBackend : public Backend {
  public:
    FakeBackend(int max_ms, int fail_at = -1) : max_ms_(max_ms), fail_at_(fail_at) {}
    std::vector<float> run(const cv::Mat &img) override {
        std::this_thread::sleep_for(std::chrono::milliseconds(rng_() % (max_ms_ + 1)));
        if (count_++ == fail_at_) {
            throw std::runtime_error("假的错误");
        }
        std::vector<float> out((4 + NAMES.size()) * 8400);
        out[0] = out[8400] = 320;
        out[2 * 8400] = out[3 * 8400] = 100;
        out[4 * 8400] = 0.3f + img.at<cv::Vec3b>(320, 320)[0] / 1000.0f;
        return out;
    }

  private:
    int max_ms_, fail_at_, count_ = 0;
    std::mt19937 rng_{std::random_device{}()};
};

static Source counter(int total, int sleep_ms = 0) {
    return [=, n = 0](cv::Mat &img) mutable {
        if (n == total) {
            return false;
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(sleep_ms));
        img = cv::Mat(64, 64, CV_8UC3, cv::Scalar::all(n++ % 200));
        return true;
    };
}

static Backends fakes(int n, int max_ms, int fail_at = -1) {
    Backends b;
    for (int i = 0; i < n; i++) {
        b.push_back(std::make_unique<FakeBackend>(max_ms, i == 0 ? fail_at : -1));
    }
    return b;
}

int main() {
    for (int workers : {1, 3}) { // 1. 顺序、数量、框和画面的对应
        Backends b = fakes(workers, 4);
        int next = 0;
        int dropped = run_pipeline(counter(300), b, [&](Result &r) {
            CHECK(r.frame.id == next++);
            CHECK(r.boxes.size() == 1);
            int gray = r.frame.img.at<cv::Vec3b>(0, 0)[0];
            CHECK(gray == r.frame.id % 200);
            CHECK(std::abs(r.boxes[0].conf - (0.3f + gray / 1000.0f)) < 1e-4);
            return true;
        });
        CHECK(next == 300 && dropped == 0);
    }
    { // 2. 一个推理线程抛异常：整条流水线退出，异常传回主线程
        Backends b = fakes(3, 2, 20);
        bool caught = false;
        try {
            run_pipeline(counter(100000), b, [](Result &) { return true; });
        } catch (const std::runtime_error &) {
            caught = true;
        }
        CHECK(caught);
    }
    { // 3. 中途停止：之后不再收到结果
        Backends b = fakes(3, 2);
        int seen = 0;
        run_pipeline(counter(100000), b, [&](Result &) { return ++seen < 50; });
        CHECK(seen == 50);
    }
    { // 4. 丢帧：推理慢于采集时要丢，编号仍连续，总数对得上
        Backends b = fakes(1, 10);
        int next = 0;
        PipelineOptions opt;
        opt.drop = true;
        int dropped = run_pipeline(counter(300, 1), b, [&](Result &r) {
            CHECK(r.frame.id == next++);
            return true;
        }, opt);
        CHECK(dropped > 0 && next + dropped == 300);
    }
    { // 5. 空视频
        Backends b = fakes(3, 1);
        CHECK(run_pipeline(counter(0), b, [](Result &) { return true; }) == 0);
    }
    std::cout << "流水线测试全部通过\n";
}
