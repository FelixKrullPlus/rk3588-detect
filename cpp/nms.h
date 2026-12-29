// 一个框，以及按类别做的 NMS。
#pragma once

#include <algorithm>
#include <vector>

struct Box { // 原图上的框：左上角、右下角
    int cls;
    float conf;
    float x1, y1, x2, y2;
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
