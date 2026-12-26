// 三段流水线：采集线程 → 队列 → N 个推理线程 → 队列 → 主线程（画框、显示、存视频）。
#pragma once

#include "detector.h"
#include "safe_queue.h"

#include <atomic>
#include <exception>
#include <functional>
#include <map>
#include <mutex>
#include <thread>

struct Frame {
    int id = 0;            // 第几帧，从 0 开始连续编号
    cv::Mat img;
    int64_t captured = 0;  // 采集完成的时刻，用来算端到端延迟
};

struct Result {
    Frame frame;
    std::vector<Box> boxes;
    Timing time;
};

struct PipelineOptions {
    size_t queue_size = 2; // 队列越长，画面越旧（延迟越大），所以只留很短
    bool drop = false;     // true：推理跟不上时丢掉新来的帧（摄像头）；false：等（视频文件）
};

using Backends = std::vector<std::unique_ptr<Backend>>;
using Source = std::function<bool(cv::Mat &)>; // 读一帧，没有了返回 false
using Sink = std::function<bool(Result &)>;    // 处理一帧结果，返回 false 表示要停止

// 运行到视频结束或 sink 要求停止。返回丢掉的帧数。任何线程里的异常都会在这里重新抛出。
inline int run_pipeline(const Source &source, Backends &backends, const Sink &sink,
                        const PipelineOptions &opt = {}) {
    SafeQueue<Frame> frames(opt.queue_size);
    SafeQueue<Result> results(opt.queue_size);
    std::atomic<bool> stop{false};
    std::atomic<int> dropped{0};
    std::atomic<int> running{static_cast<int>(backends.size())};
    std::exception_ptr error; // 第一个出错线程的异常
    std::mutex error_mutex;

    // 停下所有人：关掉两个队列，在等的线程会被叫醒并退出。
    auto shutdown = [&] {
        stop = true;
        frames.close();
        results.close();
    };
    // 线程里的异常不会自己传到主线程，没接住程序会直接崩溃。所以先存下来。
    auto guard = [&](const std::function<void()> &work) {
        try {
            work();
        } catch (...) {
            {
                std::lock_guard<std::mutex> lock(error_mutex);
                if (!error) {
                    error = std::current_exception();
                }
            }
            shutdown();
        }
    };

    std::vector<std::thread> threads;
    threads.emplace_back([&] { // 采集
        guard([&] {
            int id = 0;
            while (!stop) {
                Frame f; // 每帧新建，否则后面的帧会覆盖还没处理完的画面
                if (!source(f.img)) {
                    break;
                }
                // 只有这一个线程往里放，所以看到有空位后，不会被别人抢先占掉。
                if (opt.drop && frames.size() >= opt.queue_size) {
                    dropped++;
                    continue; // 不占编号，编号保持连续
                }
                f.id = id++;
                f.captured = cv::getTickCount();
                if (!frames.push(f)) {
                    break;
                }
            }
        });
        frames.close(); // 告诉推理线程：不会再有新的帧
    });
    for (auto &backend : backends) { // 推理：每个线程用自己的后端
        threads.emplace_back([&, b = backend.get()] {
            guard([&] {
                Frame f;
                while (frames.pop(&f)) {
                    Result r;
                    r.frame = f;
                    r.boxes = detect(*b, f.img, &r.time);
                    if (!results.push(r)) {
                        break;
                    }
                }
            });
            if (--running == 0) {
                results.close(); // 最后一个推理线程负责关
            }
        });
    }

    // 主线程：多个推理线程完成的先后不固定，按编号排好再交出去。
    guard([&] {
        std::map<int, Result> waiting; // 提前到的结果先放这里
        int next = 0;
        Result r;
        while (results.pop(&r)) {
            waiting[r.frame.id] = r;
            for (auto it = waiting.find(next); it != waiting.end(); it = waiting.find(++next)) {
                if (!stop && !sink(it->second)) {
                    shutdown();
                }
                waiting.erase(it);
            }
        }
    });
    for (std::thread &t : threads) {
        t.join();
    }
    if (error) {
        std::rethrow_exception(error);
    }
    return dropped;
}
