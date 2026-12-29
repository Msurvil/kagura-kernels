#include "test_support.hpp"

using namespace test;

namespace {

void compare(Manager& spec, Manager& clean) {
    const auto cur = clean.cursor(0).value();
    CHECK(spec.cursor(0) == cur);
    check_pool(spec, cur.page_cursor);
    check_pool(clean, cur.page_cursor);
    for (std::size_t page = 0; page < cur.page_cursor; ++page) {
        CHECK(spec.page_id(0, page) == clean.page_id(0, page));
    }
    for (std::size_t i = 0; i < cur.seq_len; ++i) {
        CHECK(same(spec.latent_at(0, i), clean.latent_at(0, i)));
    }
    for (std::size_t i = 0; i < cur.ring_count; ++i) {
        CHECK(same(spec.window_at(0, i), clean.window_at(0, i)));
    }
}

} // namespace

int main() {
    constexpr std::size_t context = 32768;
    constexpr std::size_t prefix = context - 17;
    constexpr std::size_t limit = context + 128;
    constexpr Config c{1, limit, 16, limit / 16, 256, 31, 512, 256};
    Manager spec(c);
    Manager clean(c);
    std::array<std::byte, c.latent_bytes> latent{};
    std::array<std::byte, c.window_bytes> window{};
    const TokenView token{latent, window};
    for (std::size_t i = 0; i < prefix; ++i) {
        latent.fill(static_cast<std::byte>(i & 255u));
        window.fill(static_cast<std::byte>((i + 1) & 255u));
        CHECK(spec.append(0, token) == Status::ok);
        CHECK(clean.append(0, token) == Status::ok);
    }

    // Cross the 32K page and ring boundary, then reuse rejected slots with new data.
    constexpr std::array<std::size_t, 8> counts{2, 0, 7, 16, 31, 9, 11, 20};
    std::size_t serial = prefix;
    for (const auto accepted : counts) {
        auto tx = spec.begin_spec_verify(0, c.max_draft_count);
        CHECK(tx);
        for (std::size_t i = 0; i <= c.max_draft_count; ++i, ++serial) {
            latent.fill(static_cast<std::byte>(serial & 255u));
            window.fill(static_cast<std::byte>((serial + 1) & 255u));
            CHECK(tx.append_tentative(token) == Status::ok);
            if (i <= accepted) CHECK(clean.append(0, token) == Status::ok);
        }
        CHECK(tx.commit_accepted(accepted) == Status::ok);
        compare(spec, clean);
    }
    CHECK(spec.cursor(0)->seq_len > context);
}
