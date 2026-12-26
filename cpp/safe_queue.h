#pragma once
#include <condition_variable>
#include <mutex>
#include <queue>

// 线程安全队列：T 是占位的类型名，用的时候再填，例如 SafeQueue<int>
template <typename T>
class SafeQueue {
public:
    // capacity：最多放几个
    explicit SafeQueue(size_t capacity) : capacity_(capacity) {}

    // 放一个进去。放进去了返回 true
    bool push(T x) {
        std::unique_lock<std::mutex> lock(m_);

        // 等到 q_ 里有空位，或者已关闭
        not_full_.wait(lock,[this]{return q_.size() < capacity_|| closed_; });

        // 关闭之后不再放数据
        if (closed_) {
            return false;
        }

        q_.push(x);
        not_empty_.notify_one();
        return true;
    }

    // 取一个出来，写进 out 指向的变量。没有数据就等
    bool pop(T *out) {
        std::unique_lock<std::mutex> lock(m_);

        // 等到 q_ 里有数据，或者已关闭
        not_empty_.wait(lock,[this] {return !q_.empty() || closed_;});

        // 醒来后队列还是空的，说明关闭了
        if (q_.empty()) {
            return false;
        }

        *out = q_.front();
        q_.pop();

        // 取走了一个，叫醒一个等空位的线程
        not_full_.notify_one();

        return true;
    }

    // 关闭：以后不再放数据，叫醒所有在等的线程
    void close() {
        std::unique_lock<std::mutex> lock(m_);

        closed_ = true;
        not_empty_.notify_all();
        not_full_.notify_all();
    }

    // 现在有几个
    size_t size() {
        std::lock_guard<std::mutex> lock(m_);
        return q_.size();
    }

private:
    std::queue<T> q_;                    // 存数据
    std::mutex m_;                       // 保护下面和上面的所有成员
    std::condition_variable not_empty_;  // pop 在这里等：等“有数据”
    std::condition_variable not_full_;   // push 在这里等：等“有空位”
    size_t capacity_;                    // 上限
    bool closed_ = false;                // 关闭了没有
};
