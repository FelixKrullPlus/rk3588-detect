// DFL 解码：和 rknn_session.py 的 decode_dfl 一样。在 CPU 上算比留在 NPU 上快，原因见 README。
#pragma once

#include <algorithm>
#include <cmath>
#include <vector>

// edges：64 × 8400 的分数（4 条边 × 16 个距离）。
// scores：类别数 × 8400。只有最高分超过 min_score 的格子才解码，其余的框留 0，
//         反正后处理也会丢掉它们。min_score 必须不大于后处理的置信度门槛。
// out：至少 4 × 8400，写入中心 x、中心 y、宽、高，单位是像素。
inline void decode_dfl(const float *edges, const float *scores, int num_classes, float min_score,
                       float *out) {
    const int total = 8400;
    std::fill(out, out + 4 * total, 0.0f);
    int i = 0; // 第几个格子，顺序和模型输出一致
    for (int stride : {8, 16, 32}) {
        int n = 640 / stride;
        for (int y = 0; y < n; y++) {
            for (int x = 0; x < n; x++, i++) {
                float best = 0;
                for (int k = 0; k < num_classes; k++) {
                    best = std::max(best, scores[k * total + i]);
                }
                if (best <= min_score) {
                    continue;
                }
                float dist[4]; // 左、上、右、下，单位是格
                for (int side = 0; side < 4; side++) {
                    // softmax：先减最大值，避免 exp 的结果太大。
                    float top = edges[side * 16 * total + i];
                    for (int b = 1; b < 16; b++) {
                        top = std::max(top, edges[(side * 16 + b) * total + i]);
                    }
                    float sum = 0, weighted = 0;
                    for (int b = 0; b < 16; b++) {
                        float p = std::exp(edges[(side * 16 + b) * total + i] - top);
                        sum += p;
                        weighted += p * b;
                    }
                    dist[side] = weighted / sum; // 期望：概率 × 距离再相加
                }
                float x1 = x + 0.5f - dist[0], y1 = y + 0.5f - dist[1];
                float x2 = x + 0.5f + dist[2], y2 = y + 0.5f + dist[3];
                out[i] = (x1 + x2) / 2 * stride;
                out[total + i] = (y1 + y2) / 2 * stride;
                out[2 * total + i] = (x2 - x1) * stride;
                out[3 * total + i] = (y2 - y1) * stride;
            }
        }
    }
}
