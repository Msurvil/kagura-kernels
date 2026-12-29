#include "test_support.hpp"

#include <bit>
#include <limits>
#include <stdexcept>

using namespace test;

template<class Error>
void expect_error(Config c) {
    try {
        Manager mgr(c);
        CHECK(false);
    } catch (const Error&) {
    }
}

int main() {
    constexpr auto limit = (std::numeric_limits<std::size_t>::max)();
    for (auto field : {&Config::sequence_count, &Config::max_sequence_length, &Config::page_size,
                       &Config::total_pages, &Config::window_size, &Config::latent_bytes,
                       &Config::window_bytes}) {
        auto invalid = config();
        invalid.*field = 0;
        expect_error<std::invalid_argument>(invalid);
    }
    expect_error<std::invalid_argument>({1, 8, 1, 8, 1, 8, 1, 1});
    expect_error<std::invalid_argument>({1, limit, 1, 1, 1, limit, 1, 1});
    expect_error<std::length_error>({2, limit, 1, 1, 1, 1, 1, 1}); // Table.
    expect_error<std::length_error>({1, 1, limit, 2, 1, 0, 1, 1}); // Page pool.
    expect_error<std::length_error>({1, 1, 1, 1, limit, 0, 1, 2}); // Ring.
    expect_error<std::length_error>({1, limit, 2, 1, 1, limit - 1, 1, 2}); // Undo.

    auto c = config(8, 9, 1);
    c.max_sequence_length = 4;
    c.max_draft_count = 3;
    Manager mgr(c);
    CHECK(!mgr.cursor(limit));
    CHECK(!mgr.page_id(limit, 0));
    CHECK(!mgr.page_id(0, limit));
    CHECK(mgr.page_refcount(limit) == 0);
    CHECK(mgr.latent_at(limit, 0).empty() && mgr.window_at(limit, 0).empty());
    CHECK(mgr.begin_spec_verify(limit, 0).status() == Status::invalid_sequence);
    CHECK(mgr.begin_spec_verify(0, limit).status() == Status::invalid_draft_count);
    CHECK(mgr.begin_spec_verify(0, 4).status() == Status::invalid_draft_count);
    CHECK(mgr.clear(limit) == Status::invalid_sequence);
    CHECK(mgr.fork_sequence(0, limit) == Status::invalid_sequence);
    CHECK(mgr.fork_sequence(0, 0) == Status::invalid_sequence);
    CHECK(mgr.append(limit, {}) == Status::invalid_sequence);
    CHECK(mgr.append(0, {}) == Status::invalid_token_size);

    const auto data = row(0);
    auto tx = mgr.begin_spec_verify(0, 3);
    CHECK(tx.append_tentative({data.view().latent, {}}) == Status::invalid_token_size);
    CHECK(tx.append_tentative({data.view().window, data.view().window}) == Status::invalid_token_size);
    CHECK(tx.commit_accepted(limit) == Status::invalid_accept_count);
    check_range(mgr, 0, 0, 0);
    check_pool(mgr, 0, 1);
    tentative_range(tx, 0, 4);
    CHECK(tx.commit_accepted(2) == Status::ok);
    CHECK(mgr.begin_spec_verify(0, 1).status() == Status::sequence_full);
    CHECK(mgr.fork_sequence(1, 0) == Status::destination_not_empty);
    auto last = mgr.begin_spec_verify(0, 0);
    tentative_range(last, 3, 1);
    CHECK(last.commit_accepted(0) == Status::ok);
    CHECK(mgr.append(0, data.view()) == Status::sequence_full);
    CHECK(mgr.begin_spec_verify(0, 0).status() == Status::sequence_full);
    CHECK(mgr.latent_at(0, limit).empty() && mgr.window_at(0, limit).empty());
    check_range(mgr, 0, 0, 4);
    check_pool(mgr, 1);

    // Include signed zeros, subnormal, infinities, and distinct NaN payloads as raw bits.
    constexpr std::array<std::uint32_t, 8> bits{
        0u, 0x80000000u, 1u, 0x7f800000u, 0xff800000u, 0x7fc00001u, 0x7fc00002u, 0x7fa12345u};
    constexpr auto payload = std::bit_cast<std::array<std::byte, sizeof(bits)>>(bits);
    constexpr std::array<std::byte, sizeof(bits)> zeros{};
    Manager exact({1, 4, 1, 4, 2, 2, payload.size(), payload.size()});
    CHECK(exact.append(0, {payload, payload}) == Status::ok);
    auto batch = exact.begin_spec_verify(0, 2);
    CHECK(batch.append_tentative({payload, payload}) == Status::ok);
    CHECK(batch.append_tentative({zeros, zeros}) == Status::ok);
    CHECK(batch.append_tentative({zeros, zeros}) == Status::ok);
    CHECK(batch.commit_accepted(0) == Status::ok);
    for (std::size_t i = 0; i < 2; ++i) {
        CHECK(same(exact.latent_at(0, i), payload));
        CHECK(same(exact.window_at(0, i), payload));
    }
    check_pool(exact, 2);
}
