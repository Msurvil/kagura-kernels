#include "check.hpp"

#include <cmath>
#include <limits>

using namespace token_pack;

// Scalar attention with bounded scores and a separate value per token.
template<class Allows>
static double attention(std::span<const std::int32_t> ids, std::size_t q, Allows allows) {
    double sum = 0;
    double weights = 0;
    for (std::size_t k = 0; k < ids.size(); ++k) {
        if (!allows(k)) continue;
        const double weight = std::exp(std::sin(0.3 * ids[q]) * std::cos(0.2 * ids[k]));
        sum += weight * ids[k];
        weights += weight;
    }
    CHECK(weights > 0);
    return sum / weights;
}

static void check_bin(const Packer& p, std::size_t b, const test::Dataset& data) {
    Tensors out;
    p.emit_bin(b, data.examples, out, 9999);
    const auto size = out.input_ids.size();
    std::size_t offset = 0;
    for (auto part : p.bin(b)) {
        const auto original = data.examples[part.source_index].input_ids.subspan(
            part.source_offset, part.length);
        for (std::size_t j = 0; j < part.length; ++j) {
            const auto q = offset + j;
            const bool supervised = j + 1 < part.length &&
                data.examples[part.source_index].loss_mask[part.source_offset + j + 1] == 1;
            CHECK(out.next_token_loss_enabled(q) == supervised);
            for (std::size_t k = 0; k < size; ++k) {
                const bool inside = k >= offset && k < offset + part.length;
                CHECK(out.attention_allowed(q, k, false) == inside);
                CHECK(out.attention_allowed(q, k) == (inside && k <= q));
            }
            for (bool causal : {false, true}) {
                const auto expected = attention(original, j, [&](auto k) { return !causal || k <= j; });
                const auto actual = attention(out.input_ids, q, [&](auto k) {
                    return out.attention_allowed(q, k, causal);
                });
                CHECK(std::abs(actual - expected) < 1e-12);
            }
        }
        offset += part.length;
    }
    for (auto q = offset; q < size; ++q) {
        for (std::size_t k = 0; k < size; ++k) {
            CHECK(!out.attention_allowed(q, k, false));
            CHECK(!out.attention_allowed(k, q, false));
        }
    }
    CHECK(!out.attention_allowed(size, 0));
    CHECK(!out.attention_allowed(0, std::numeric_limits<std::size_t>::max(), false));
}

int main() {
    test::Dataset data({3, 14, 5, 1, 6, 87, 1, 1, 10, 7});
    data.masks[0] = 1;
    data.masks[3] = 1;
    for (auto algorithm : test::algorithms) {
        Packer p;
        p.pack(data.examples, {41, algorithm, Oversize::split_stride, 6});
        for (std::size_t b = 0; b < p.bin_count(); ++b) check_bin(p, b, data);
    }
    // Probe both sides of a boundary at each production context length.
    for (auto length : test::contexts) {
        test::Dataset pair({length - 2, 1});
        pair.masks.back() = 1;
        Packer p;
        Tensors t;
        p.pack(pair.examples, {length});
        p.emit_bin(0, pair.examples, t);
        CHECK(t.attention_allowed(length - 3, 0));
        CHECK(!t.attention_allowed(length - 2, length - 3));
        CHECK(!t.attention_allowed(length - 2, 0));
        CHECK(t.attention_allowed(length - 2, length - 2));
        CHECK(!t.attention_allowed(length - 1, length - 1));
        CHECK(t.loss_mask[length - 2] == 1);
        CHECK(!t.next_token_loss_enabled(length - 3));
        CHECK(!t.next_token_loss_enabled(length - 2));
        CHECK(!t.next_token_loss_enabled(length - 1));
        CHECK(!t.next_token_loss_enabled(std::numeric_limits<std::size_t>::max()));
    }
}
