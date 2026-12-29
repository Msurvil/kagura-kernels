#include "test.hpp"

int main() {
    std::array<float, 32> x{};
    for (const auto mode : test::modes) {
        for (const int bits : test::bits) {
            const bool symmetric = mode == qmse::Mode::symmetric;
            const int top = (1 << (bits - int(symmetric))) - 1;
            const int lower = symmetric ? -top : 0;
            x[0] = symmetric ? float(lower) : -1.0f;
            x[1] = symmetric ? float(top) : float(top - 1);
            qmse::Options options;
            options.mode = mode;
            options.bits = bits;
            const auto score = qmse::evaluate(x, 1.0, options);
            CHECK(score.status == qmse::Status::ok);
            const auto& q = score.point.quantizer;
            CHECK(q.scale == 1.0);
            CHECK(q.code_min == lower && q.code_max == top);
            CHECK(q.clip_lo == x[0] && q.clip_hi == x[1]);
            CHECK(q.offset == (symmetric ? 0.0 : -1.0));
            CHECK(q.encode(-1000.0f) == lower && q.encode(1000.0f) == top);
            CHECK(q.decode(lower - 1) == x[0] && q.decode(top + 1) == x[1]);
            for (int k = lower; k <= top; ++k) {
                const auto center = float(k + q.offset);
                CHECK(q.decode(k) == center);
                CHECK(q.encode(center) == k);
                if (k < top) {
                    CHECK(q.encode(center + 0.5f) == (k % 2 == 0 ? k : k + 1));
                    CHECK(q.encode(center + 0.49f) == k);
                    CHECK(q.encode(center + 0.51f) == k + 1);
                }
            }
            const auto half = qmse::evaluate(x, 0.5, options).point.quantizer;
            CHECK(half.clip_lo == q.clip_lo * 0.5);
            CHECK(half.clip_hi == q.clip_hi * 0.5);
            CHECK(half.scale == 0.5);
        }
    }

    qmse::Options options;
    options.mode = qmse::Mode::asymmetric;
    for (float sign : {-1.0f, 1.0f}) {
        x.fill(2.0f * sign);
        x[0] = 8.0f * sign;
        const auto q = qmse::evaluate(x, 0.5, options).point.quantizer;
        CHECK(q.clip_lo == (sign < 0.0f ? -5.0 : 2.0));
        CHECK(q.clip_hi == (sign < 0.0f ? -2.0 : 5.0));
        CHECK(q.decode(q.encode(x[0])) == 5.0 * sign);
        CHECK(q.decode(q.encode(x[1])) == 2.0 * sign);
    }
}
