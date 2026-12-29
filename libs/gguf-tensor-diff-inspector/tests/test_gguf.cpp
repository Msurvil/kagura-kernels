#include "support.hpp"

int main() {
    fx::Temp dir;
    const auto bytes = fx::gguf({
        {"z", 0, {2, 3, 4}, fx::repeated(3.f, 24)},
        {"a", 30, {2}, fx::repeated(-1.f, 2, true)}
    }, 128, true);
    ggdiff::Archive file(fx::write(dir.file("renamed.bin"), bytes));
    CHECK(file.format() == ggdiff::Format::GGUF);
    CHECK(file.tensors().size() == 2);
    const auto& a = file.tensors()[0];
    const auto& z = file.tensors()[1];
    CHECK(a.name == "a" && a.dtype == "BF16" && a.bytes == 4);
    CHECK(z.name == "z" && z.dtype == "F32" && z.elements == 24);
    CHECK(z.shape == std::vector<fx::u64>({2, 3, 4}));
    CHECK(z.offset % 128 == 0 && a.offset == z.offset + 128);
    CHECK(a.offset + a.bytes == bytes.size());
    CHECK(ggdiff::compare(file, file).tensors[0].metrics->rmse == 0);

    auto broken = bytes;
    broken[4] = 2;
    CHECK(fx::invalid(broken));
    broken = bytes;
    broken[32 + 6] = 13;
    CHECK(fx::invalid(broken));
    CHECK(fx::invalid(fx::gguf({}, 24, true)));
    CHECK(fx::invalid(fx::gguf({{"t", 8, {32, 2}, fx::Bytes(68)}})));
    CHECK(fx::invalid(fx::gguf({{"t", 0, {0}, {}}})));
    CHECK(fx::invalid(fx::gguf({{"t", 0, {1, 1, 1, 1, 1}, fx::Bytes(4)}})));
    CHECK(fx::invalid(fx::gguf({{"t", 999, {1}, fx::Bytes(4)}})));
    CHECK(fx::invalid(fx::gguf({{"t", 1, {1}, {0, 0}}, {"t", 1, {1}, {0, 0}}})));
}
