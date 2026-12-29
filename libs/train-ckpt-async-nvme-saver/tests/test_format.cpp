#include "support.hpp"

using namespace test;

static void put(std::span<std::byte> bytes, std::size_t offset, std::uint64_t value, int width) {
    for (int i = 0; i < width; ++i) {
        bytes[offset++] = static_cast<std::byte>(value & 255);
        value >>= 8;
    }
}

static void refresh(std::span<std::byte> bytes) {
    put(bytes, 48, crc32c(bytes.subspan(64, 512)), 4);
    put(bytes, 60, crc32c(bytes.first(60)), 4);
}

int main() {
    TempDir dir;
    const std::array data{std::byte{0x11}, std::byte{0x80}, std::byte{0xff}};
    const std::uint64_t dim = 3;
    const TensorView tensors[] = {
        {"x", DType::u8, {&dim, 1}, data},
        {"y", DType::i8, {}, {data.data(), 1}}
    };
    AsyncCheckpointSaver saver({dir.path, 4, 2});
    CHECK(saver.submit_snapshot({27, 11, -0.25}, tensors) == SubmitResult::accepted);
    saver.close();

    // Construct the expected file independently, including all alignment gaps.
    std::vector<std::byte> expected(704);
    for (int i = 0; i < 4; ++i) expected[i] = static_cast<std::byte>("CKP1"[i]);
    put(expected, 4, 1, 2);
    put(expected, 6, 256, 2);
    put(expected, 8, 27, 8);
    put(expected, 16, 11, 8);
    put(expected, 24, 0xbfd0000000000000ull, 8);
    put(expected, 32, 2, 4);
    put(expected, 40, expected.size(), 8);
    for (int i = 0; i < 2; ++i) {
        const auto record = 64 + 256 * i;
        const auto offset = 576 + 64 * i;
        put(expected, record, offset, 8);
        put(expected, record + 8, tensors[i].bytes.size(), 8);
        put(expected, record + 16, crc32c(tensors[i].bytes), 4);
        put(expected, record + 20, 1, 2);
        put(expected, record + 22, i+1, 1);
        put(expected, record + 88, 'x'+i, 1);
        std::ranges::copy(tensors[i].bytes, expected.begin() + offset);
    }
    put(expected, 64 + 23, 1, 1);
    put(expected, 64 + 24, 3, 8);
    refresh(expected);
    const auto file = dir.path / "step_0027.ckpt";
    CHECK(read(file) == expected);

    // CRC-valid but structurally unsound descriptors must still be rejected.
    auto reject_edit = [&](int offset, std::uint64_t value, int width) {
        auto changed = expected;
        put(changed, offset, value, width);
        refresh(changed);
        write(file, changed);
        rejects([&] { CheckpointLoader::load(file); });
    };
    reject_edit(32, 0xffffffffu, 4);
    reject_edit(36, 1, 1);
    reject_edit(40, 703, 8);
    reject_edit(64, 577, 8);
    reject_edit(320, 576, 8);
    reject_edit(64 + 8, UINT64_MAX, 8);
    reject_edit(64 + 20, 129, 2);
    reject_edit(64 + 22, 255, 1);
    reject_edit(64 + 23, 9, 1);
    reject_edit(64 + 24, UINT64_MAX, 8);
    reject_edit(64 + 32, 1, 1);
    reject_edit(320 + 88, 'x', 1);
    reject_edit(320 + 88, 0, 1);
    reject_edit(320 + 250, 1, 1);
    reject_edit(640, 0, 1);
}
