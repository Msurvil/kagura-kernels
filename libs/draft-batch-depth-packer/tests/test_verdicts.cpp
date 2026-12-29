#include "check.hpp"

int main() {
    using namespace draft_batch;
    const std::array<Token, 8> tokens{21, 22, 23, 24, 25, 26, 27, 28};
    const std::array<Token, 2> neighbor{5, 6};
    std::array requests{
        Request{100, 7, neighbor, true, 4},
        Request{200, 9, {}, true, 20},
        Request{300, 6, neighbor, true, 3}
    };
    VerificationBatch batch;
    std::array<Verdict, 4> out{};
    out[3].seq_id = 999;
    for (std::size_t k = 0; k <= max_depth; ++k) {
        requests[1].draft_tokens = std::span{tokens}.first(k);
        CHECK(batch.pack(requests) == Status::ok);
        // Exhaust all flag patterns, including the mandatory slot and holes.
        for (unsigned mask = 0; mask < (1U << (k + 1)); ++mask) {
            std::array<std::uint8_t, 16> flags{};
            flags[1] = 0;
            flags[2] = 1;
            flags[5 + k] = 255;
            flags[6 + k] = 1;
            for (std::size_t j = 0; j <= k; ++j) {
                flags[3 + j] = static_cast<std::uint8_t>((mask >> j) & 1U);
            }
            CHECK(batch.unpack_verdicts(std::span{flags}.first(batch.size()), out) == Status::ok);
            CHECK(test::same_verdict(out[0], Verdict{100, 8, 2, 1, {4}}));
            CHECK(test::same_verdict(out[2], Verdict{300, 9, 0, 3, {3, 5, 6}}));
            CHECK(out[3].seq_id == 999);
            const auto& v = out[1];
            std::size_t n = 1;
            while (n <= k && (mask & (1U << n)) != 0) {
                ++n;
            }
            CHECK(v.seq_id == 200);
            CHECK(v.committed_count == n);
            CHECK(v.next_pos == 9 + n);
            CHECK(v.kv_rollback_len == 1 + k - n);
            for (std::size_t j = 0; j < v.committed_tokens.size(); ++j) {
                CHECK(v.committed_tokens[j] == (j < n ? 20 + static_cast<Token>(j) : 0));
            }
        }
    }
}
