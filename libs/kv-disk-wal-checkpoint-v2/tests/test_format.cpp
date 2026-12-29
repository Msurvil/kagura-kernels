#include "support.hpp"
#include "kvwal/hash.hpp"

using namespace test;

int main() {
    constexpr char digits[] = "123456789";
    CHECK(crc32c(std::as_bytes(std::span{digits}.first<9>())) == 0xe3069283U);
    CHECK(crc32c({}) == 0U);
    const Frame link{Op::LinkPrefix, 0x0102030405060708ULL, 0x1122334455667788ULL, 0x10203040U};
    constexpr unsigned char expected[] = {
        0x57,0x41,0x4c,0x32, 2,0,0,0, 8,7,6,5,4,3,2,1,
        0x88,0x77,0x66,0x55,0x44,0x33,0x22,0x11, 0x40,0x30,0x20,0x10, 0x3f,0x40,0x77,0x43
    };
    auto bytes = encode(link);
    CHECK(std::equal(bytes.begin(), bytes.end(), std::as_bytes(std::span{expected}).begin()));
    Frame f{};
    CHECK(decode(bytes, f) && f == link);
    for (auto& b : bytes) {
        for (unsigned i = 0; i < 8; ++i) {
            b ^= static_cast<std::byte>(1U << i);
            CHECK(!decode(bytes, f));
            b ^= static_cast<std::byte>(1U << i);
        }
    }
    for (auto op : {Op::AllocPage, Op::LinkPrefix, Op::CommitCheckpoint, Op::EvictPage}) {
        const Frame edge{op, UINT64_MAX, UINT64_MAX, UINT32_MAX};
        CHECK(decode(encode(edge), f) && f == edge);
    }
    CHECK(!decode(encode({Op::AllocPage, 0, 0, 0}), f));
    CHECK(!decode(encode({static_cast<Op>(5), 1, 0, 0}), f));
}
