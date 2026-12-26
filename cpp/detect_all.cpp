// 检测一个文件夹里的全部图片，把框写成文本，给 compare_cpp.py 对答案。
// 用法：detect_all 模型 图片文件夹 输出.txt
#include "detector.h"

#include <fstream>
#include <iomanip>
#include <iostream>

int main(int argc, char *argv[]) try {
    if (argc != 4) {
        std::cerr << "用法：" << argv[0] << " 模型 图片文件夹 输出.txt\n";
        return 1;
    }
    std::unique_ptr<Backend> backend = make_backend(argv[1], NAMES.size(), 0);
    std::vector<cv::String> files;
    cv::glob(std::string(argv[2]) + "/*.png", files);
    std::ofstream out(argv[3]);
    out << std::setprecision(9);
    int total = 0;
    for (const cv::String &path : files) {
        cv::Mat img = cv::imread(path);
        if (img.empty()) {
            throw std::runtime_error("读不到图片：" + path);
        }
        for (const Box &b : detect(*backend, img)) {
            out << path.substr(path.find_last_of('/') + 1) << "\t" << b.cls << "\t" << b.conf
                << "\t" << b.x1 << "\t" << b.y1 << "\t" << b.x2 << "\t" << b.y2 << "\n";
            total++;
        }
    }
    std::cout << "图片 " << files.size() << " 张，框 " << total << " 个\n";
    return files.empty() || !out ? 1 : 0;
} catch (const std::exception &e) {
    std::cerr << "出错：" << e.what() << "\n";
    return 1;
}
