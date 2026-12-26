// 实时检测。例子见 README。
#include "pipeline.h"

#include <iostream>
#include <numeric>

static double median(std::vector<double> v, double q = 0.5) {
    if (v.empty()) {
        return 0;
    }
    std::sort(v.begin(), v.end());
    return v[std::min(v.size() - 1, static_cast<size_t>(q * v.size()))];
}

int main(int argc, char *argv[]) try {
    cv::CommandLineParser args(
        argc, argv,
        "{help h  |   | 显示帮助}"
        "{@model  |   | 模型：电脑上是 .engine，板子上是 .rknn}"
        "{@source |   | 视频文件，或摄像头编号（如 0）}"
        "{workers | 1 | 推理线程数；板子上最多 3 个，各用 1 个 NPU 核}"
        "{single  |   | 不用多线程，作为对照}"
        "{drop    |   | 跟不上时丢帧；摄像头默认打开}"
        "{seconds | 0 | 最多跑几秒，0 = 不限}"
        "{loop    |   | 视频放完从头再来，长时间测试用}"
        "{report  | 0 | 每隔几秒打印一次这段时间的帧率，看长时间运行会不会变慢}"
        "{width   | 1280 | 摄像头画面的宽}"
        "{height  | 720 | 摄像头画面的高}"
        "{fps     | 25 | 向摄像头请求的帧率。光线暗时请求 30，海康 2K 实际只送来约 22}"
        "{save    |   | 把画好框的视频存到这里（.avi）}"
        "{show    |   | 开窗口显示，按 q 退出}");
    if (args.has("help") || !args.has("@model") || !args.has("@source")) {
        args.printMessage();
        return 1;
    }
    const std::string model = args.get<std::string>("@model");
    const std::string name = args.get<std::string>("@source");
    const bool camera = !name.empty() && name.find_first_not_of("0123456789") == std::string::npos;
    const bool single = args.has("single"), show = args.has("show"), loop = args.has("loop");
    const int workers = single ? 1 : args.get<int>("workers");
    const double seconds = args.get<double>("seconds"), report = args.get<double>("report");
    const std::string save = args.get<std::string>("save");
    if (!args.check() || workers < 1) {
        args.printErrors();
        std::cerr << "参数不对\n";
        return 1;
    }

    cv::VideoCapture cap;
    if (camera) {
        cap.open(std::stoi(name), cv::CAP_V4L2);
        // MJPG：摄像头先压缩再传。USB 2.0 带宽有限，不压缩的话高分辨率到不了 30 FPS。
        cap.set(cv::CAP_PROP_FOURCC, cv::VideoWriter::fourcc('M', 'J', 'P', 'G'));
        cap.set(cv::CAP_PROP_FRAME_WIDTH, args.get<int>("width"));
        cap.set(cv::CAP_PROP_FRAME_HEIGHT, args.get<int>("height"));
        cap.set(cv::CAP_PROP_FPS, args.get<int>("fps"));
    } else {
        cap.open(name);
    }
    if (!cap.isOpened()) {
        throw std::runtime_error("打不开：" + name);
    }
    double fps_in = cap.get(cv::CAP_PROP_FPS);
    if (camera) { // 设置不一定生效，打印实际值
        std::cout << cv::format("摄像头：%.0f×%.0f，%.0f FPS\n", cap.get(cv::CAP_PROP_FRAME_WIDTH),
                                cap.get(cv::CAP_PROP_FRAME_HEIGHT), fps_in);
    }

    // 先把所有后端准备好并预热，再开始计时。
    Backends backends;
    for (int i = 0; i < workers; i++) {
        backends.push_back(make_backend(model, NAMES.size(), i));
        for (int k = 0; k < 10; k++) {
            backends.back()->run(cv::Mat(640, 640, CV_8UC3, cv::Scalar(114, 114, 114)));
        }
    }

    const double freq = cv::getTickFrequency();
    std::vector<double> pre, net, post, latency;
    std::vector<double> arrive; // 摄像头：驱动开始收到一帧 → 解码完成，只有采集线程写
    cv::VideoWriter writer;
    if (camera) { // 摄像头从启动到送出第一帧约 0.6 秒，先读掉一帧，不算进帧率
        cv::Mat first;
        cap.read(first);
    }
    int64_t begin = cv::getTickCount();
    int64_t last_report = begin;
    size_t last_count = 0;

    Source source = [&](cv::Mat &img) {
        if (cap.read(img)) {
            if (camera) { // V4L2 的时间戳和 getTickCount 用的是同一个时钟（CLOCK_MONOTONIC）
                arrive.push_back(cv::getTickCount() * 1000 / freq - cap.get(cv::CAP_PROP_POS_MSEC));
            }
            return true;
        }
        return loop && !camera && cap.set(cv::CAP_PROP_POS_FRAMES, 0) && cap.read(img);
    };
    Sink sink = [&](Result &r) {
        if (!save.empty() || show) {
            draw(r.frame.img, r.boxes);
        }
        if (!save.empty()) {
            if (!writer.isOpened() &&
                !writer.open(save, cv::VideoWriter::fourcc('M', 'J', 'P', 'G'),
                             fps_in > 0 ? fps_in : 30, r.frame.img.size())) {
                throw std::runtime_error("不能写视频：" + save);
            }
            writer.write(r.frame.img);
        }
        bool go_on = true;
        if (show) {
            cv::imshow("detect", r.frame.img);
            go_on = cv::waitKey(1) != 'q';
        }
        int64_t now = cv::getTickCount();
        pre.push_back(r.time.pre);
        net.push_back(r.time.net);
        post.push_back(r.time.post);
        latency.push_back((now - r.frame.captured) * 1000 / freq);
        double passed = (now - last_report) / freq;
        if (report > 0 && passed >= report) {
            std::cout << cv::format("%6.0f 秒  %.1f FPS", (now - begin) / freq,
                                    (latency.size() - last_count) / passed)
                      << std::endl;
            last_report = now;
            last_count = latency.size();
        }
        return go_on && (seconds <= 0 || (now - begin) / freq < seconds);
    };

    int dropped = 0;
    if (single) {
        for (int id = 0;; id++) {
            Result r;
            if (!source(r.frame.img)) {
                break;
            }
            r.frame.id = id;
            r.frame.captured = cv::getTickCount();
            r.boxes = detect(*backends[0], r.frame.img, &r.time);
            if (!sink(r)) {
                break;
            }
        }
    } else {
        PipelineOptions opt;
        opt.drop = camera || args.has("drop");
        dropped = run_pipeline(source, backends, sink, opt);
    }
    double total = (cv::getTickCount() - begin) / freq;

    std::cout << (single ? "单线程" : "流水线，推理线程 " + std::to_string(workers) + " 个") << "\n"
              << cv::format("帧数 %zu，丢帧 %d，用时 %.1f 秒，%.1f FPS\n", latency.size(), dropped,
                            total, latency.size() / total)
              << cv::format("中位数：前处理 %.1f ms，推理 %.1f ms，后处理 %.1f ms\n", median(pre),
                            median(net), median(post))
              << cv::format("端到端延迟：中位数 %.1f ms，P95 %.1f ms\n", median(latency),
                            median(latency, 0.95));
    if (camera) {
        std::cout << cv::format("另外，收到画面 + 解码：中位数 %.1f ms，P95 %.1f ms（不含在上面的延迟里）\n",
                                median(arrive), median(arrive, 0.95));
    }
    return 0;
} catch (const std::exception &e) {
    std::cerr << "出错：" << e.what() << "\n";
    return 1;
}
