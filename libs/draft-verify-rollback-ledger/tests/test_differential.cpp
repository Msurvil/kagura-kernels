#include "support.hpp"

#include <algorithm>
#include <random>
#include <vector>

namespace {

constexpr std::size_t rounds = 20'000;
constexpr std::size_t max_steps = 16;
constexpr std::size_t page_size = 128;
constexpr std::size_t pages = rounds * max_steps / page_size;
constexpr std::size_t window = 7;
constexpr std::size_t experts = 23;
constexpr std::size_t max_route = 5;
constexpr std::uint32_t seed = 0x5eed'7421;
using State = test::Buffers<pages, window, experts>;

struct Token {
    dvr::KvHandle kv{};
    std::array<dvr::ExpertId, max_route> route{};
    std::size_t count{};

    std::span<const dvr::ExpertId> ids() const {
        return std::span{route}.first(count);
    }
};

// Only verified tokens enter this history. There is no undo or circular storage.
struct Oracle {
    std::vector<dvr::KvHandle> history;
    std::array<dvr::ExpertStats, experts> stats{};
    std::uint64_t touches{};

    void accept(const Token& token) {
        history.push_back(token.kv);
        for (const auto expert : token.ids()) {
            ++touches;
            stats[expert].last_used = touches;
            ++stats[expert].frequency;
        }
    }

    void compare(const State& actual, const dvr::SpecTransactionLedger& ledger) const {
        const auto view = ledger.state();
        test::check_idle(ledger);
        test::check_state(ledger, page_size, pages);
        CHECK(view.target.seq_len == history.size());
        CHECK(view.cache.touch_count == touches);
        CHECK(view.draft.window.size() == window);
        CHECK(view.cache.experts.size() == experts);
        CHECK(view.draft.window.data() == actual.window.data());
        CHECK(view.cache.experts.data() == actual.experts.data());

        State expected{};
        const std::size_t allocated = (history.size() + page_size - 1) / page_size;
        for (std::size_t i = 0; i < pages; ++i) {
            expected.table[i] = i < allocated ? pages - i - 1 : dvr::no_page;
            expected.free[i] = i < pages - allocated ? i : dvr::no_page;
        }
        const auto retained = (std::min)(history.size(), window);
        for (auto i = history.size() - retained; i < history.size(); ++i) {
            expected.window[i % window] = history[i];
        }
        expected.experts = stats;
        actual.check_bytes(expected);
    }
};

} // namespace

int main() {
    using dvr::Status;
    std::mt19937 generator(seed);
    State buffers;
    std::array<dvr::UndoEntry, max_steps * (3 + max_route)> log{};
    dvr::SpecTransactionLedger ledger(buffers.storage(log), page_size);
    std::array<Token, max_steps> tokens{};
    Oracle oracle;
    std::size_t aborts = 0;
    std::size_t partial = 0;
    std::size_t rejected = 0;
    std::size_t full = 0;

    for (std::size_t round = 0; round < rounds; ++round) {
        const std::size_t k = generator() % (max_steps + 1);
        CHECK(ledger.begin_round(round) == Status::ok);
        for (auto& token : std::span{tokens}.first(k)) {
            token.kv = static_cast<std::uint64_t>(generator()) << 32;
            token.kv |= generator();
            token.count = generator() % (max_route + 1);
            for (auto& id : std::span{token.route}.first(token.count)) {
                id = generator() % experts;
            }
            CHECK(ledger.append_step(token.kv, token.ids()) == Status::ok);
        }
        CHECK(ledger.step_count() == k);
        const std::size_t accepted = generator() % (k + 1);
        if (generator() % 5 == 0) {
            ledger.abort_all();
            ++aborts;
        } else {
            CHECK(ledger.commit(accepted) == Status::ok);
            for (const auto& token : std::span{tokens}.first(accepted)) {
                oracle.accept(token);
            }
            if (accepted == 0) {
                ++rejected;
            } else if (accepted == k) {
                ++full;
            } else {
                ++partial;
            }
        }
        oracle.compare(buffers, ledger);
    }
    CHECK(aborts > 0 && partial > 0 && rejected > 0 && full > 0);
    std::printf("%zu rounds matched, %zu aborts, %zu partial, %zu zero, %zu full, "
                "%zu tokens, %llu touches\n",
                rounds, aborts, partial, rejected, full, oracle.history.size(),
                static_cast<unsigned long long>(oracle.touches));
}
