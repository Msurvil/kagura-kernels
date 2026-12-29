#include "check.hpp"

namespace test {

constexpr bool golden() {
    xmm_lut::PackedBlock<2048> w{};
    xmm_lut::Keys keys{};
    keys[0] = 2047;
    keys[1] = 1;
    keys[2] = 4;
    keys[31] = 1024;
    return xmm_lut::pack(keys, w) && w.bytes[0] == 255 && w.bytes[1] == 15 &&
           w.bytes[2] == 0 && w.bytes[3] == 1 && w.bytes[43] == 128 && w.key(31) == 1024;
}

template<std::size_t N>
void round_trip() {
    xmm_lut::PackedBlock<N> w{};
    xmm_lut::Keys keys{};
    for (unsigned i = 0; i < N; ++i) {
        for (unsigned j = 0; j < keys.size(); ++j)
            keys[j] = static_cast<std::uint16_t>((i + j * 103) % N);
        CHECK(xmm_lut::pack(keys, w));
        for (unsigned j = 0; j < keys.size(); ++j) {
            CHECK(w.key(j) == keys[j]);
            for (unsigned b = 0; b < w.bits; ++b) {
                const auto bit = j * w.bits + b;
                CHECK(((w.bytes[bit / 8] >> (bit % 8)) & 1) == ((keys[j] >> b) & 1));
            }
        }
    }
    const auto before = w.bytes;
    keys.back() = N;
    CHECK(!xmm_lut::pack(keys, w));
    CHECK(w.bytes == before);
    keys.front() = 65535;
    CHECK(!xmm_lut::pack(keys, w));
    CHECK(w.bytes == before);
}

} // namespace test

int main() {
    static_assert(test::golden());
    test::round_trip<256>();
    test::round_trip<2048>();
}
