#include "support.hpp"

#include <array>
#include <bit>
#include <cstring>

namespace {

// Include signed zero, subnormals, infinities and different NaN payloads.
constexpr std::array<std::uint16_t, 10> half{
    0, 0x8000, 1, 0x7c00, 0xfc00, 0x7e12, 0x7c01, 0xffff, 0x03ff, 0x3c00};
constexpr std::array<std::uint16_t, 10> brain{
    0, 0x8000, 1, 0x7f80, 0xff80, 0x7fc2, 0x7f81, 0xffff, 0x007f, 0x3f80};
constexpr std::array<std::uint32_t, 10> single{
    0, std::bit_cast<std::uint32_t>(-0.0f), 1, 0x7f800000, 0xff800000,
    0x7fc03567, 0x7f800001, 0xffffffff, 0x007fffff, 0x3f800000};

template<class Word>
void exercise(test::format type, std::size_t dim, const std::array<Word, 10>& bits) {
    using namespace test;
    ring r(5, dim, type, 5);
    const auto bytes = dim * sizeof(Word);
    CHECK(r.row_bytes() == bytes);
    history draft;
    std::vector<std::byte> unaligned(bytes + 1);
    CHECK(r.begin_draft() == status::ok);
    for (std::size_t i = 0; i < 5; ++i) {
        draft.emplace_back(bytes, i);
        auto& t = draft.back();
        for (std::size_t j = 0; j < dim; ++j) {
            std::memcpy(t.key.data() + j * sizeof(Word), &bits[(i + j) % bits.size()],
                        sizeof(Word));
        }
        std::memcpy(unaligned.data() + 1, t.key.data(), bytes);
        CHECK(r.append({std::span(unaligned).subspan(1), t.value}) == status::ok);
        test::check_row(r.row(i), t.view());
    }
    constexpr std::array<std::size_t, 4> path{1, 0, 4, 2};
    CHECK(r.compact_accepted_branch(path) == status::ok);
    for (std::size_t i = 0; i < path.size(); ++i) {
        test::check_row(r.row(i), draft[path[i]].view());
        CHECK(r.pos_of_slot(i) == i);
    }
    CHECK(!r.pos_of_slot(4));
}

} // namespace

int main() {
    for (const std::size_t dim : {1U, 7U, 8U, 9U, 15U, 16U, 17U, 31U, 32U, 33U,
                                  63U, 64U, 65U, 512U, 1024U, 2048U}) {
        ::exercise(test::format::fp16, dim, half);
        ::exercise(test::format::bf16, dim, brain);
        ::exercise(test::format::fp32, dim, single);
    }
    std::printf("row copier = %s\n", draft_kv::avx2_enabled() ? "AVX2" : "memcpy");
}
