#include "test_support.hpp"

#include <limits>
#include <stdexcept>

using namespace ngram;

int main() {
    const SeparateScaleLayout layout(1367, 96);
    check(layout.row_bytes(Tensor::codes) == 96);
    check(layout.row_bytes(Tensor::scales) == 3);
    check(layout.payload_bytes(Tensor::codes) == 131232);
    check(layout.file_bytes(Tensor::codes) == 33 * 4096);
    check(layout.file_bytes(Tensor::scales) == 8192);
    const auto codes = layout.slice(Tensor::codes, 42);
    check(codes.bytes == ByteRange{4032, 96});
    check(codes.window == ByteRange{0, 8192});
    check(codes.slice_offset() == 4032);
    const auto scales = layout.slice(Tensor::scales, 1365);
    check(scales.bytes == ByteRange{4095, 3});
    check(scales.window == ByteRange{0, 8192});
    check(scales.slice_offset() == 4095);
    check(layout.slice(Tensor::scales, 1366).slice_offset() == 2);
    check(layout.slice(Tensor::codes, 0).window == ByteRange{0, 4096});

    const SeparateScaleLayout exact(32, 4096);
    check(exact.file_bytes(Tensor::scales) == 4096);
    check(exact.slice(Tensor::codes, 31).window == ByteRange{31 * 4096, 4096});
    const SeparateScaleLayout wide(2, 8224);
    check(wide.slice(Tensor::codes, 1).window == ByteRange{8192, 12288});
    check(wide.slice(Tensor::codes, 1).slice_offset() == 32);

    expect_error<std::out_of_range>([&] { layout.slice(Tensor::codes, 1367); });
    expect_error<std::out_of_range>([&] { layout.slice(Tensor::scales, UINT64_MAX); });
    expect_error<std::invalid_argument>([] { SeparateScaleLayout(0, 32); });
    expect_error<std::invalid_argument>([] { SeparateScaleLayout(1, 0); });
    expect_error<std::invalid_argument>([] { SeparateScaleLayout(1, 33); });
    constexpr auto limit = std::uint64_t{1} << 63;
    const SeparateScaleLayout largest((limit - 4096) / 32, 32);
    const auto last = largest.slice(Tensor::codes, largest.rows() - 1);
    check(last.bytes.end() == limit - 4096 && last.window.end() == last.bytes.end());
    expect_error<std::overflow_error>([&] { SeparateScaleLayout(largest.rows() + 1, 32); });
    expect_error<std::overflow_error>([] { SeparateScaleLayout(UINT64_MAX, 4096); });
    expect_error<std::overflow_error>([] { SeparateScaleLayout(1, UINT64_MAX - 31); });
}
