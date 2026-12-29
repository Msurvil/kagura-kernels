#include "fixture.hpp"

#include <algorithm>
#include <fstream>

using namespace ortho_lora;

namespace {
void equal(const Adapter& a, const Adapter& b) {
    CHECK(a.architecture == b.architecture && a.alpha == b.alpha && a.layers.size() == b.layers.size());
    for (std::size_t i = 0; i < a.layers.size(); ++i) {
        const auto& x = a.layers[i];
        const auto& y = b.layers[i];
        CHECK(x.name == y.name && x.shape == y.shape);
        CHECK(test::identical(x.a, y.a));
        CHECK(test::identical(x.b, y.b));
        CHECK(x.a_type == y.a_type && x.b_type == y.b_type);
    }
}
} // namespace

int main() {
    auto sample = test::example();
    const auto bytes = test::fixture();
    const auto encoded = encode_gguf(sample);
    CHECK(encoded.bytes == bytes);
    CHECK(encoded.report.bytes == bytes.size());
    for (const auto& error : encoded.report.tensors)
        CHECK(error.changed == 0 && error.max_abs == 0 && error.rmse == 0);
    equal(decode_gguf(bytes), sample);

    // Descriptors can precede their partners in either order.
    auto swapped = bytes;
    std::swap_ranges(swapped.begin() + 211, swapped.begin() + 277, swapped.begin() + 277);
    equal(decode_gguf(swapped), sample);

    // Remove the optional alignment key and adjust the padding.
    auto minimal = bytes;
    minimal.erase(minimal.begin() + 178, minimal.begin() + 211);
    minimal.insert(minimal.begin() + 310, std::byte{0});
    minimal[16] = std::byte{4};
    equal(decode_gguf(minimal), sample);

    // Substitute an extension key containing an array of two uint32s.
    auto extended = bytes;
    const unsigned char extension[33]{1,0,0,0,0,0,0,0, 'x', 9,0,0,0, 4,0,0,0,
                                      2,0,0,0,0,0,0,0, 1,0,0,0, 2,0,0,0};
    std::memcpy(extended.data() + 178, extension, sizeof(extension));
    equal(decode_gguf(extended), sample);

    sample.layers[0].a_type = Precision::fp16;
    sample.layers[0].b_type = Precision::bf16;
    sample.layers.push_back({"output.weight", {2, 3, 1}, {-0.f, 3.f}, {-1.f, 2.f, 0.1f}});
    for (auto alignment : {8u, 32u, 64u, 256u}) {
        const ExportOptions options{{}, alignment};
        const auto mixed = encode_gguf(sample, options);
        CHECK(mixed.bytes.size() % alignment == 0);
        const auto roundtrip = decode_gguf(mixed.bytes);
        equal(roundtrip, sample);
        CHECK(encode_gguf(roundtrip, options).bytes == mixed.bytes);
    }

    const std::filesystem::path path = "test_gguf_roundtrip.gguf";
    const auto report = write_gguf(path, sample);
    CHECK(report.bytes == std::filesystem::file_size(path));
    equal(read_gguf(path), sample);
    std::filesystem::resize_file(path, report.bytes - 1);
    REJECT(read_gguf(path));
    CHECK(std::filesystem::remove(path));
    bool failed = false;
    try { (void)read_gguf(path); }
    catch (const std::runtime_error&) { failed = true; }
    CHECK(failed);
}
