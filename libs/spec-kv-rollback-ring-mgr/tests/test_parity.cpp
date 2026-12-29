#include "test_support.hpp"

#include <random>
#include <vector>

using namespace test;

namespace {

struct Payload {
    std::array<std::byte, 13> latent;
    std::array<std::byte, 23> window;
};

constexpr std::size_t sequences = 3;
constexpr std::size_t capacity = 257;
constexpr std::size_t max_drafts = 31;
using Reference = std::array<std::vector<Payload>, sequences>;

void compare(Manager& mgr, const Reference& ref) {
    const auto w = mgr.config().window_size;
    const auto p = mgr.config().page_size;
    std::size_t pages = 0;
    for (std::size_t id = 0; id < ref.size(); ++id) {
        const auto& rows = ref[id];
        const auto len = rows.size();
        const auto count = (std::min)(w, len);
        const auto mapped = (len + p - 1) / p;
        pages += mapped;
        CHECK(mgr.cursor(id) == Cursor{len, len % w, count, mapped});
        for (std::size_t i = 0; i < len; ++i) {
            CHECK(same(mgr.latent_at(id, i), rows[i].latent));
        }
        for (std::size_t i = 0; i < count; ++i) {
            CHECK(same(mgr.window_at(id, i), rows[len - count + i].window));
        }
        CHECK(mgr.latent_at(id, len).empty());
        CHECK(mgr.window_at(id, count).empty());
        CHECK(!mgr.page_id(id, mapped));
    }
    check_pool(mgr, pages);
}

void run(std::size_t page, std::size_t window, std::uint32_t seed) {
    const auto pool = sequences * ((capacity + page - 1) / page);
    Manager mgr({sequences, capacity, page, pool, window, max_drafts,
                 sizeof(Payload::latent), sizeof(Payload::window)});
    Reference ref;
    std::mt19937 rng(seed);
    std::array<Payload, max_drafts + 1> batch;
    std::array<bool, max_drafts + 1> seen{};
    for (std::size_t step = 0; step < 4096; ++step) {
        const auto id = rng() % sequences;
        const auto drafts = rng() % (max_drafts + 1);
        const auto accepted = rng() % (drafts + 1);
        seen[accepted] = true;
        auto& rows = ref[id];
        if (rows.size() + drafts + 1 > capacity) {
            CHECK(mgr.clear(id) == Status::ok);
            rows.clear();
            compare(mgr, ref);
        }
        auto tx = mgr.begin_spec_verify(id, drafts);
        CHECK(tx);
        for (std::size_t i = 0; i <= drafts; ++i) {
            auto& payload = batch[i];
            for (auto& b : payload.latent) b = static_cast<std::byte>(rng() & 255u);
            for (auto& b : payload.window) b = static_cast<std::byte>(rng() & 255u);
            CHECK(tx.append_tentative({payload.latent, payload.window}) == Status::ok);
        }
        CHECK(tx.commit_accepted(accepted) == Status::ok);
        // The reference has no undo mechanism. Only retained rows are ever appended.
        for (std::size_t i = 0; i <= accepted; ++i) rows.push_back(batch[i]);
        compare(mgr, ref);

        if (step % 8 == 0 && rows.size() < capacity) {
            const auto extra = (std::min)(capacity - rows.size(), drafts + 1);
            auto partial = mgr.begin_spec_verify(id, extra - 1);
            CHECK(partial);
            const auto written = rng() % (extra + 1);
            for (std::size_t i = 0; i < written; ++i) {
                CHECK(partial.append_tentative({batch[i].latent, batch[i].window}) == Status::ok);
            }
            CHECK(partial.abort() == Status::ok);
            compare(mgr, ref);
        }
    }
    for (bool hit : seen) CHECK(hit);
    for (std::size_t id = 0; id < sequences; ++id) CHECK(mgr.clear(id) == Status::ok);
    check_pool(mgr, 0);
}

} // namespace

int main() {
    run(1, 1, 143);
    run(3, 5, 2101);
    run(7, 2, 7159);
    run(16, 31, 402);
    run(65, 63, 9018);
}
