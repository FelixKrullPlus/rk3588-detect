// 每个类别用自己的分数门槛：行人 0.20，其他 0.25。不需要模型，自己造网络输出。
#include "../detector.h"

#include <iostream>

// 造一份 12 × 8400 的输出，只有一个候选框有分数，返回留下几个框。
static size_t kept(int cls, float score) {
    std::vector<float> out(12 * 8400, 0.0f);
    out[0] = out[8400] = 320;            // 中心在 (320, 320)
    out[2 * 8400] = out[3 * 8400] = 100; // 宽高 100
    out[(4 + cls) * 8400] = score;
    LetterboxResult lb{cv::Mat(), 1.0, 0, 0}; // 原图就是 640×640，不用还原
    return postprocess(out, lb, 640, 640).size();
}

static int failed = 0;
static void check(const char *what, size_t got, size_t want) {
    std::cout << (got == want ? "通过  " : "没过  ") << what << "：应该留下 " << want << " 个，实际 "
              << got << " 个\n";
    failed += got != want;
}

int main() {
    const int car = 0, pedestrian = 3, misc = 7;
    check("行人 0.21", kept(pedestrian, 0.21f), 1);
    check("行人 0.19", kept(pedestrian, 0.19f), 0);
    check("汽车 0.20", kept(car, 0.20f), 0);
    check("汽车 0.30", kept(car, 0.30f), 1);
    check("misc 0.20", kept(misc, 0.20f), 0);
    check("misc 0.30", kept(misc, 0.30f), 1);
    std::cout << (failed ? "还有没过的\n" : "全部通过\n");
    return failed != 0;
}
