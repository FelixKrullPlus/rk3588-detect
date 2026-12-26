// 读 (64 + 8) × 8400 个 float，写出解码后的 4 × 8400，给 test_dfl.py 和 Python 版比较。
#include "../dfl.h"

#include <fstream>

int main(int argc, char *argv[]) {
    std::vector<float> in(72 * 8400), out(4 * 8400);
    std::ifstream f(argc == 3 ? argv[1] : "", std::ios::binary);
    if (!f.read(reinterpret_cast<char *>(in.data()), in.size() * sizeof(float))) {
        return 1;
    }
    decode_dfl(in.data(), in.data() + 64 * 8400, 8, 0.05f, out.data());
    std::ofstream(argv[2], std::ios::binary)
        .write(reinterpret_cast<const char *>(out.data()), out.size() * sizeof(float));
}
