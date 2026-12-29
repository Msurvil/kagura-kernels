// SPDX-License-Identifier: MIT
#include "cases.hpp"
#include <spec_verify/philox.hpp>

#include <bit>
#include <string_view>

namespace {

using namespace cases;

void test_philox() {
    constexpr auto zero = philox({}, 0);
    static_assert(zero.x == 0x6627e8d5 && zero.y == 0xe169c58d &&
                  zero.z == 0xbc57ac4c && zero.w == 0x9b00dbd8);
    constexpr auto ones = philox({~0u, ~0u, ~0u, ~0u}, ~std::uint64_t{0});
    static_assert(ones.x == 0x408f276d && ones.y == 0x41c83b0e &&
                  ones.z == 0xa20bc7c6 && ones.w == 0x6d5451fd);
    for (unsigned i = 0; i < 1000; ++i) {
        const double u = uniform(3, i, 5, Draw::accept);
        CHECK(0 < u && u < 1);
        CHECK(u != uniform(3, i, 5, Draw::bonus));
        CHECK(u != uniform(3, i + (1ull << 32), 5, Draw::accept));
        CHECK(u != uniform(3, i, 4, Draw::accept));
        CHECK(u != uniform(3 + (1ull << 32), i, 5, Draw::accept));
    }
}

void test_metadata() {
    Data d(2, 1, 1);
    const Batch base = d.batch();
    CHECK(valid(base));
    d.results[0] = {1, 2, 3};
    auto bad = [&](auto modify) {
        auto b = base;
        modify(b);
        CHECK(!valid(b) && !verify(b));
        CHECK(d.results[0] == Result{1, 2, 3});
    };
    bad([](Batch& b) { b.steps = 0; });
    bad([](Batch& b) { b.steps = 9; });
    bad([](Batch& b) { b.batch_size = -1; });
    bad([](Batch& b) { b.vocab_size = 0; });
    bad([](Batch& b) { b.target = nullptr; });
    bad([](Batch& b) { b.draft = nullptr; });
    bad([](Batch& b) { b.proposals = nullptr; });
    bad([](Batch& b) { b.results = nullptr; });
    bad([](Batch& b) { b.sequence_base = ~std::uint64_t{0}; });
    bad([](Batch& b) { b.mode = static_cast<Mode>(3); });
    bad([](Batch& b) { b.format = static_cast<Format>(3); });
    bad([](Batch& b) { b.vocab_size = b.batch_size = 0x7fffffff; });
}

void test_greedy() {
    for (int m = 1; m <= 8; ++m) {
        for (int v : {1, 2, 31, 32, 33, 257, 4099}) {
            for (auto format : {Format::logits, Format::probabilities}) {
                Data d(17, m, v);
                fill_parity(d, Mode::greedy, format);
                CHECK(verify(d.batch(Mode::greedy, format)));
                for (int i = 0; i < d.size; ++i) {
                    for (int j = 0; j <= m; ++j) {
                        const auto row = d.p(i, j);
                        const auto token = int(std::max_element(row, row + v) - row);
                        if (j == m || d.proposals[i * m + j] != token) {
                            CHECK(d.results[i] == Result{j, token, (1ull << m) - (1ull << j)});
                            break;
                        }
                    }
                }
            }
        }
    }
}

void test_rollback() {
    for (int m = 1; m <= 8; ++m) {
        Data d(m + 1, m, 2);
        for (int i = 0; i <= m; ++i) {
            for (int j = 0; j < m; ++j) {
                d.q(i, j)[0] = 1;
                d.p(i, j)[j == i] = 1;
            }
            d.p(i, m)[1] = 1;
        }
        for (auto mode : {Mode::sample, Mode::greedy}) {
            auto b = d.batch(mode);
            CHECK(verify(b));
            for (int i = 0; i <= m; ++i)
                CHECK(d.results[i] == Result{i, 1, (1ull << m) - (1ull << i)});
            b.slots = d.slots.data();
            CHECK(verify(b));
            for (int i = 0; i <= m; ++i) {
                std::uint64_t mask = 0;
                for (int j = i; j < m; ++j) mask |= 1ull << d.slots[i * m + j];
                CHECK(d.results[i] == Result{i, 1, mask});
            }
        }
    }
}

void test_rejection() {
    // Only token 2 has positive residual, although 1 also has target mass.
    Data d(1, 1, 3);
    d.draft = {4, 4, 0};
    d.target = {0, 1, 3, 1, 0, 0};
    CHECK(verify(d.batch()));
    CHECK(d.results[0] == Result{0, 2, 1});

    // At x=0, P/Q = 1/2. Pin both the acceptance and residual CDF boundaries.
    d.draft = {8, 0, 0};
    d.target = {2, 1, 1, 0, 0, 1};
    auto b = d.batch();
    for (std::uint64_t i = 0; i < 500; ++i) {
        b.sequence_base = i;
        CHECK(verify(b));
        const bool accept = uniform(b.seed, i, 0, Draw::accept) < 0.5;
        const int token = uniform(b.seed, i, 0, Draw::bonus) < 0.5 ? 1 : 2;
        CHECK(d.results[0] == (accept ? Result{1, 2, 0} : Result{0, token, 1}));
    }
}

void test_bonus() {
    Data d(1, 5, 4);
    for (int j = 0; j < 5; ++j) {
        d.q(0, j)[j % 4] = 3;
        d.p(0, j)[j % 4] = 17;
        d.proposals[j] = j % 4;
    }
    d.p(0, 5)[1] = 1;
    d.p(0, 5)[3] = 3;
    auto b = d.batch();
    for (unsigned seq = 0; seq < 500; ++seq) {
        b.sequence_base = seq;
        CHECK(verify(b));
        const double u = uniform(b.seed, seq, 5, Draw::bonus);
        CHECK(d.results[0] == Result{5, u < 0.25 ? 1 : 3, 0});
    }
}

void test_logits() {
    Data d(1, 1, 3);
    constexpr float large = std::numeric_limits<float>::max();
    constexpr float tiny = std::bit_cast<float>(std::uint32_t{1});
    d.draft = {large, -large, masked};
    d.target = {-large, large, masked, 1, 1, 1};
    CHECK(verify(d.batch(Mode::sample, Format::logits)));
    CHECK(d.results[0] == Result{0, 1, 1});

    d.draft = {tiny, 0, 0};
    d.target = {0, 0, tiny, large, large, large};
    CHECK(verify(d.batch()));
    CHECK(d.results[0] == Result{0, 2, 1});
    d.draft = {large, large, 0};
    d.target = {large, large, 0, 0, 0, tiny};
    CHECK(verify(d.batch()));
    CHECK(d.results[0] == Result{1, 2, 0});

    for (int m : {1, 5, 8}) {
        Data d1(43, m, 37);
        fill_parity(d1, Mode::sample, Format::probabilities);
        CHECK(verify(d1.batch()));
        const auto want = d1.results;
        fill_parity(d1, Mode::sample, Format::logits);
        CHECK(verify(d1.batch(Mode::sample, Format::logits)));
        CHECK(d1.results == want);
        // Constant offsets leave the softmax unchanged.
        for (float& x : d1.target) x += 1000;
        for (float& x : d1.draft) x -= 1000;
        CHECK(verify(d1.batch(Mode::sample, Format::logits)));
        CHECK(d1.results == want);
    }
}

void test_invalid_rows() {
    Data d(10, 2, 2);
    std::fill(d.target.begin(), d.target.end(), 1.0f);
    std::fill(d.draft.begin(), d.draft.end(), 1.0f);
    auto b = d.batch();
    b.slots = d.slots.data();
    d.proposals[0] = -1;
    d.proposals[2] = 2;
    d.p(2, 0)[0] = std::numeric_limits<float>::quiet_NaN();
    d.q(3, 0)[0] = 0;
    d.p(4, 2)[0] = d.p(4, 2)[1] = 0;
    d.q(5, 0)[1] = -1;
    d.slots[12] = 64;
    d.slots[14] = d.slots[15];
    d.q(8, 0)[1] = std::numeric_limits<float>::infinity();
    CHECK(verify(b));
    for (int i = 0; i < 9; ++i) CHECK(d.results[i] == invalid_result);
    CHECK(d.results[9].accepted_count == 2);
    for (auto mode : {Mode::greedy, Mode::sample}) {
        Data a(1, 2, 2);
        a.target = {0, masked, masked, masked, masked, masked};
        CHECK(verify(a.batch(mode, Format::logits)));
        CHECK(a.results[0] == invalid_result);
        a.target[0] = masked;
        a.target[1] = 0;
        a.proposals[1] = -1; // Everything past the rejection is irrelevant.
        CHECK(verify(a.batch(mode, Format::logits)));
        CHECK(a.results[0] == Result{0, 1, 3});
    }
}

void test_batches() {
    for (int m = 1; m <= 8; ++m) {
        Data d(37, m, 97);
        fill_parity(d, Mode::sample, Format::logits);
        auto b = d.batch(Mode::sample, Format::logits);
        b.slots = d.slots.data();
        CHECK(verify(b));
        for (int i = 0; i < d.size; ++i) {
            Result one{};
            auto split = b;
            split.batch_size = 1;
            split.target = d.p(i, 0);
            split.draft = d.q(i, 0);
            split.proposals += i * m;
            split.results = &one;
            split.slots += i * m;
            split.sequence_base += i;
            CHECK(verify(split));
            CHECK(one == d.results[i]);
            CHECK(one.accepted_count == i % (m + 1));
        }
    }
}

void test_streams() {
    for (int m : {1, 5, 8}) {
        Data d(4096, m, 3);
        std::vector<std::uint64_t> ids(d.size);
        for (int i = 0; i < d.size; ++i) {
            ids[i] = (std::uint64_t(i) << 32) + 19;
            for (int j = 0; j < m; ++j) {
                d.q(i, j)[0] = 1;
                d.p(i, j)[0] = 6;
                d.p(i, j)[1] = d.p(i, j)[2] = 1;
            }
            d.p(i, m)[0] = 1;
        }
        auto b = d.batch();
        b.sequence_ids = ids.data();
        CHECK(verify(b));
        for (int i = 0; i < d.size; ++i) {
            int j = 0;
            while (j < m && uniform(b.seed, ids[i], j, Draw::accept) < 0.75) ++j;
            const int bonus = j == m ? 0 : 1 + (uniform(b.seed, ids[i], j, Draw::bonus) >= 0.5);
            CHECK(d.results[i] == Result{j, bonus, (1ull << m) - (1ull << j)});
        }
    }
}

void test_chi_square() {
    Data d(trials, 1, categories);
    for (auto format : {Format::probabilities, Format::logits}) {
        generate_trials(d, format);
        CHECK(verify(d.batch(Mode::sample, format)));
        check_trials(d);
    }
}

} // namespace

int main(int argc, char** argv) {
    if (argc != 2) return 2;
    const std::string_view name(argv[1]);
    if (name == "philox") test_philox();
    else if (name == "metadata") test_metadata();
    else if (name == "greedy") test_greedy();
    else if (name == "rollback") test_rollback();
    else if (name == "rejection") test_rejection();
    else if (name == "bonus") test_bonus();
    else if (name == "logits") test_logits();
    else if (name == "invalid_rows") test_invalid_rows();
    else if (name == "batches") test_batches();
    else if (name == "streams") test_streams();
    else if (name == "chi_square") test_chi_square();
    else return 2;
}
