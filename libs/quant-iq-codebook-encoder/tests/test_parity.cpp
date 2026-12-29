#include "support.hpp"

namespace test {

template<class Block>
void compare_backends() {
    test::random_stream stream;
    for (unsigned i = 0; i < 96; ++i) {
        auto x = stream.signal();
        if (i == 0) {
            x.fill(-1);
        }
        test::samples weights;
        for (float& w : weights) {
            w = i % 2 ? float(stream.next() % 256) : 1.0f;
        }
        const unsigned passes = 1 + i % 4;
        Block reference, other;
        CHECK(iq::encode(x, reference, weights, {passes, iq::backend::scalar}));
        CHECK(iq::encode(x, other, weights, {passes}));
        CHECK(reference.bytes == other.bytes);
        if (i % 2 == 0) {
            CHECK(iq::encode(x, other, {}, {passes}));
            CHECK(reference.bytes == other.bytes);
        }
        if (iq::avx2_available()) {
            CHECK(iq::encode(x, other, weights, {passes, iq::backend::avx2}));
            CHECK(reference.bytes == other.bytes);
        } else {
            CHECK(!iq::encode(x, other, weights, {passes, iq::backend::avx2}));
        }
        for (auto& w : weights) {
            w *= 8;
        }
        CHECK(iq::encode(x, other, weights, {passes}));
        CHECK(reference.bytes == other.bytes);
    }
}

} // namespace test

int main() {
    test::compare_backends<iq::block15>();
    test::compare_backends<iq::block20>();
}
