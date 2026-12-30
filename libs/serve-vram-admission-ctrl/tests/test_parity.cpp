#include "check.hpp"

#include <algorithm>
#include <cstddef>
#include <random>
#include <vector>

using namespace admission;

namespace test {

// Slow oracle: retain all live requests in arrival order and scan every
// waiter. Use a numerator in thousandths of a token with short time steps.
struct Entry {
    Request req;
    Millis arrival;
    Ticket ticket;
    bool active;
};

struct Model {
    Config c;
    std::vector<Entry> entries{};
    Millis now = 0;
    std::uint64_t credit = std::uint64_t{c.burst_tokens} * 1000;
    std::uint32_t used = 0;
    std::uint32_t active = 0;

    std::size_t winner() const {
        std::size_t best = entries.size();
        int best_rank = 3;
        for (std::size_t i = 0; i < entries.size(); ++i) {
            const auto& e = entries[i];
            const int age = static_cast<int>((now - e.arrival) / c.aging_interval_ms);
            const int rank = (std::max)(0, static_cast<int>(e.req.priority) - age);
            if (!e.active && rank < best_rank) {
                best = i;
                best_rank = rank;
            }
        }
        return best;
    }

    void run() {
        while (active < c.max_concurrency) {
            const auto index = winner();
            if (index == entries.size()) {
                break;
            }
            auto& e = entries[index];
            const auto size = e.req.input_pages + e.req.reserved_output_pages;
            const auto charge = e.req.token_cost * 1000;
            if (used + size > c.max_kv_pages || credit < charge) {
                break;
            }
            ++active;
            used += size;
            e.active = true;
            credit -= charge;
        }
    }

    void compare(const Controller& ctrl) const {
        const auto s = ctrl.snapshot();
        CHECK(s.available_millitokens == credit);
        CHECK(s.active_reqs == active && s.queued == entries.size() - active);
        CHECK(s.active_pages + s.reserved_output_pages == used);
        CHECK(s.peak_kv_pages <= c.max_kv_pages && s.paused == 0);
        std::uint32_t resident = 0;
        for (const auto& e : entries) {
            const View v = ctrl.inspect(e.ticket);
            CHECK(v.state == (e.active ? State::Active : State::Queued));
            CHECK(v.priority == e.req.priority && v.pages == e.req.input_pages);
            CHECK(v.reserved_output_pages == e.req.reserved_output_pages);
            if (e.active) {
                resident += v.pages;
            }
        }
        CHECK(s.active_pages == resident);
    }
};

} // namespace test

int main() {
    auto c = test::config();
    c.high_watermark = c.max_kv_pages;
    c.tokens_per_second = 271;
    c.burst_tokens = 9;
    c.max_queue_depth = 9;
    c.aging_interval_ms = 17;
    Controller ctrl(c);
    test::Model model{c};
    std::minstd_rand rng(1729);
    const auto draw = [&rng](std::uint32_t cap) {
        return static_cast<std::uint32_t>(rng() % cap);
    };
    auto& entries = model.entries;
    for (int step = 0; step < 30000; ++step) {
        const auto delta = draw(19);
        model.now += delta;
        model.credit = (std::min)(model.credit + delta * c.tokens_per_second,
                                  std::uint64_t{c.burst_tokens} * 1000);
        ctrl.tick(model.now);
        model.run();
        if (entries.empty() || draw(100) < 51) {
            const Request r{static_cast<Priority>(draw(3)), draw(40) + 1, draw(10), draw(5) + 1};
            const auto d = ctrl.try_admit(r, model.now);
            entries.push_back({r, model.now, d.ticket, false});
            model.run();
            if (entries.size() - model.active > c.max_queue_depth) {
                CHECK(d.outcome == Outcome::RejectedRetryAfter && d.wait_ms > 0);
                entries.pop_back();
            } else {
                CHECK(d.outcome == (entries.back().active ? Outcome::Admitted : Outcome::Queued));
            }
        } else {
            const auto index = draw(static_cast<std::uint32_t>(entries.size()));
            auto& e = entries[index];
            if (e.active && e.req.reserved_output_pages && draw(3) == 0) {
                const auto n = draw(e.req.reserved_output_pages) + 1;
                CHECK(ctrl.grow(e.ticket, n, model.now));
                e.req.input_pages += n;
                e.req.reserved_output_pages -= n;
            } else {
                CHECK(ctrl.release(e.ticket, model.now));
                if (e.active) {
                    --model.active;
                    model.used -= e.req.input_pages + e.req.reserved_output_pages;
                }
                entries.erase(entries.begin() + index);
                model.run();
            }
        }
        model.compare(ctrl);
    }
    CHECK(ctrl.snapshot().admitted > 1000 && ctrl.snapshot().rejected > 1000);
    return 0;
}
