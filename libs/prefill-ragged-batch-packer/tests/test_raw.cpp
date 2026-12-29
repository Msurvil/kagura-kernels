#include "check.hpp"

#include <vector>

namespace test {

template<class T>
void round_trip(std::size_t width, ragged::backend mode) {
    using ragged::status;
    constexpr std::array<ragged::index, 6> lengths{1, 0, 5, 2, 0, 3};
    constexpr std::size_t max_len = 5;
    std::array<ragged::index, 7> cu{};
    CHECK(ragged::build_offsets(lengths, cu) == status::ok);

    const auto padded_size = lengths.size() * max_len * width;
    const auto live_size = cu.back() * width;
    const T guard = static_cast<T>(0xa5);
    std::vector<T> input(padded_size + 1);
    std::vector<T> storage(live_size + 2, guard);
    std::vector<T> restored(padded_size, guard);
    auto padded = std::span(input).subspan(1);
    auto packed = std::span(storage).subspan(1, live_size);
    for (std::size_t i = 0; i < padded.size(); ++i) {
        padded[i] = static_cast<T>(i * 313 + i / 17);
    }
    CHECK(ragged::pack_padded<T, T>(cu, width, max_len, padded, packed, {mode}) == status::ok);
    CHECK(storage.front() == guard && storage.back() == guard);
    CHECK(ragged::unpack_padded<T, T>(cu, width, max_len, packed, restored, {mode}) == status::ok);

    std::size_t cursor = 0;
    for (std::size_t b = 0; b < lengths.size(); ++b) {
        for (std::size_t j = 0; j < max_len * width; ++j) {
            const auto i = b * max_len * width + j;
            if (j < lengths[b] * width) {
                CHECK(packed[cursor++] == padded[i]);
                CHECK(restored[i] == padded[i]);
            } else {
                CHECK(restored[i] == guard);
            }
        }
    }
    CHECK(cursor == live_size);
}

template<class T>
void all_codes(ragged::backend mode) {
    constexpr std::size_t count = std::size_t{1} << (8 * sizeof(T));
    std::vector<T> src(count), packed(count), dst(count);
    for (std::size_t i = 0; i < count; ++i) src[i] = static_cast<T>(i);
    constexpr std::array<ragged::index, 2> cu{0, 1};
    CHECK(ragged::pack_padded<T, T>(cu, count, 1, src, packed, {mode}) == ragged::status::ok);
    CHECK(ragged::unpack_padded<T, T>(cu, count, 1, packed, dst, {mode}) == ragged::status::ok);
    CHECK(src == packed && src == dst);
}

} // namespace test

int main() {
    for (auto mode : test::engines()) {
        for (std::size_t width = 1; width <= 67; ++width) {
            test::round_trip<ragged::bf16>(width, mode);
            test::round_trip<ragged::fp8_e4m3>(width, mode);
            test::round_trip<float>(width, mode);
        }
        test::all_codes<ragged::bf16>(mode);
        test::all_codes<ragged::fp8_e4m3>(mode);
    }
}
