#include "support.hpp"

#include <algorithm>

int main() {
    constexpr std::array<unsigned char, 6> raw{1, 2, 3, 4, 5, 6};
    constexpr std::array<unsigned char, 72> golden{
        87,80,75,49,64,0,0,0, 3,0,0,0,0,0,0,0,
        2,0,0,0,0,0,0,0, 1,0,0,0,2,0,0,0,
        0,0,0,0,0,0,0,0, 4,0,0,0,0,0,0,0,
        8,0,0,0,0,0,0,0, 255,110,112,137,120,102,93,198,
        1,3,2,4,5,0,6,0
    };
    constexpr wpk::Shape s{3, 2, 1, 2};
    std::array<std::byte, golden.size()> packed{};
    CHECK(wpk::pack(s, std::as_bytes(std::span{raw}), packed) == wpk::Status::ok);
    const auto expected = std::as_bytes(std::span{golden});
    CHECK(std::equal(expected.begin(), expected.end(), packed.begin()));
    std::array<unsigned char, raw.size()> decoded{};
    CHECK(wpk::unpack(expected, std::as_writable_bytes(std::span{decoded})) == wpk::Status::ok);
    CHECK(decoded == raw);

    constexpr char digits[] = "123456789";
    for (auto backend : {wpk::Backend::portable, wpk::Backend::automatic}) {
        CHECK(wpk::crc32c({}, backend) == 0);
        CHECK(wpk::crc32c(std::as_bytes(std::span{digits, 9}), backend) == 0xe3069283u);
    }
}
