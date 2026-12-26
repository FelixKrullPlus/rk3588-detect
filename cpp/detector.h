// 检测：letterbox → 后端推理 → 挑框 → 还原坐标 → 每类做 NMS。
#pragma once

#include "backend.h"
#include "letterbox.h"

#include <algorithm>
#include <cmath>
#include <vector>

inline const std::vector<std::string> NAMES = {"car",     "van",  "truck", "pedestrian",
                                               "person_sitting", "cyclist", "tram", "misc"};

struct Box { // 原图上的框：左上角、右下角
    int cls;
    float conf;
    float x1, y1, x2, y2;
};

struct Timing { // 每一段的毫秒数
    double pre = 0, net = 0, post = 0;
};

inline float iou(const Box &a, const Box &b) {
    float w = std::min(a.x2, b.x2) - std::max(a.x1, b.x1);
    float h = std::min(a.y2, b.y2) - std::max(a.y1, b.y1);
    if (w <= 0 || h <= 0) {
        return 0.0f;
    }
    float inter = w * h;
    float area_a = (a.x2 - a.x1) * (a.y2 - a.y1);
    float area_b = (b.x2 - b.x1) * (b.y2 - b.y1);
    return inter / (area_a + area_b - inter);
}

// 按分数从高到低，逐个留下和已留下的同类框都不太重叠的框。
inline std::vector<Box> nms(std::vector<Box> boxes, float threshold) {
    std::stable_sort(boxes.begin(), boxes.end(),
                     [](const Box &a, const Box &b) { return a.conf > b.conf; });
    std::vector<Box> keep;
    for (const Box &b : boxes) {
        bool overlap = std::any_of(keep.begin(), keep.end(), [&](const Box &k) {
            return k.cls == b.cls && iou(k, b) > threshold;
        });
        if (!overlap) {
            keep.push_back(b);
        }
    }
    return keep;
}

inline std::vector<Box> postprocess(const std::vector<float> &out, const LetterboxResult &lb,
                                    int width, int height, float conf_threshold = 0.25f,
                                    float iou_threshold = 0.5f) {
    const int total = 8400;
    const int num_classes = static_cast<int>(out.size()) / total - 4;
    // 缩放后的宽高取过整，用取整后的大小算实际倍数。
    const double sx = std::lrint(width * lb.scale) / static_cast<double>(width);
    const double sy = std::lrint(height * lb.scale) / static_cast<double>(height);
    std::vector<Box> boxes;
    for (int i = 0; i < total; i++) {
        float conf = 0;
        int cls = 0;
        for (int k = 0; k < num_classes; k++) {
            float score = out[(4 + k) * total + i];
            if (score > conf) {
                conf = score;
                cls = k;
            }
        }
        if (conf <= conf_threshold) {
            continue;
        }
        double cx = out[i], cy = out[total + i], w = out[2 * total + i], h = out[3 * total + i];
        // 中心往两边各走一半 → 减灰边 → 除以倍数 → 裁到图片范围内。
        auto fix = [](double v, int pad, double scale, int limit) {
            return static_cast<float>(std::clamp((v - pad) / scale, 0.0, 1.0 * limit));
        };
        boxes.push_back({cls, conf, fix(cx - w / 2, lb.left, sx, width),
                         fix(cy - h / 2, lb.top, sy, height), fix(cx + w / 2, lb.left, sx, width),
                         fix(cy + h / 2, lb.top, sy, height)});
    }
    return nms(std::move(boxes), iou_threshold);
}

inline std::vector<Box> detect(Backend &backend, const cv::Mat &img, Timing *t = nullptr) {
    int64_t t0 = cv::getTickCount();
    LetterboxResult lb = letterbox(img, 640);
    int64_t t1 = cv::getTickCount();
    std::vector<float> out = backend.run(lb.img);
    int64_t t2 = cv::getTickCount();
    std::vector<Box> boxes = postprocess(out, lb, img.cols, img.rows);
    if (t) {
        const double ms = 1000.0 / cv::getTickFrequency();
        *t = {(t1 - t0) * ms, (t2 - t1) * ms, (cv::getTickCount() - t2) * ms};
    }
    return boxes;
}

inline void draw(cv::Mat &img, const std::vector<Box> &boxes) {
    for (const Box &b : boxes) {
        cv::rectangle(img, cv::Point(b.x1, b.y1), cv::Point(b.x2, b.y2), {0, 255, 0}, 2);
        cv::putText(img, NAMES[b.cls] + cv::format(" %.2f", b.conf),
                    cv::Point(b.x1, std::max(12.0f, b.y1 - 4)), cv::FONT_HERSHEY_SIMPLEX, 0.5,
                    {0, 255, 0}, 1);
    }
}
