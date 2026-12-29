#include "support.hpp"

#include <thread>

namespace {

struct Gate {
    test_support::Event issuing, allow_issue, in_callback, allow_return;
    std::atomic<int> drained{0};
};

class Delayed final : public safe_io::Backend {
public:
    test_support::Event waiting;
    std::atomic<bool> stopped{false};

    void finish() noexcept {
        request_.buffer.front() = std::byte{42};
        CHECK(deliver(request_.ticket, safe_io::Outcome::success, 1));
    }

private:
    safe_io::Request request_{};
    bool canceled_ = false;

    void start(std::uint32_t) override {}
    std::uint32_t issue(safe_io::Request request) noexcept override {
        request_ = request;
        return 0;
    }
    void cancel(std::uint32_t) noexcept override { canceled_ = true; }
    void begin_drain() noexcept override {
        CHECK(canceled_);
        waiting.signal();
    }
    void stop() noexcept override { stopped.store(true); }
};

void delayed_packet() {
    using namespace safe_io;
    auto owned = std::make_unique<Delayed>();
    auto& backend = *owned;
    auto read = [](void*, const Completion& c) noexcept {
        CHECK(c.outcome == Outcome::success);
        CHECK(c.data.size() == 1 && c.data.front() == std::byte{42});
    };
    SafeIoSlotTable table(1, 1, std::move(owned), read);
    std::thread drain([&] {
        CHECK(table.try_submit(5, 0, 1) == SubmitResult::accepted);
        table.drain_all_before_destroy();
        CHECK(table.inflight() == 0);
    });
    backend.waiting.wait();
    CHECK(!backend.stopped && table.inflight() == 1);
    CHECK(table.inspect(0)->state == State::Quarantined);
    backend.finish();
    drain.join();
    CHECK(backend.stopped);
    test_support::expect_clean(table, 1);
}

} // namespace

int main() {
    using namespace safe_io;
    ::delayed_packet();
    Gate gate;
    auto hook = [](void* ctx, MockBackend&, MockPoint point, Ticket) noexcept {
        auto& g = *static_cast<Gate*>(ctx);
        if (point == MockPoint::issued) {
            g.issuing.signal();
            g.allow_issue.wait();
        }
    };
    auto callback = [](void* ctx, const Completion& c) noexcept {
        auto& g = *static_cast<Gate*>(ctx);
        CHECK(c.outcome == Outcome::aborted);
        g.in_callback.signal();
        g.allow_return.wait();
    };
    SafeIoSlotTable table(1, 1, std::make_unique<MockBackend>(hook, &gate), callback, &gate);
    std::thread issuer([&] { CHECK(table.try_submit(3, 1, 1) == SubmitResult::accepted); });
    gate.issuing.wait();
    const auto drain = [&] {
        table.drain_all_before_destroy();
        CHECK(table.inflight() == 0);
        ++gate.drained;
    };
    std::thread first(drain);
    std::thread second(drain);
    while (table.try_submit(0, 0, 1) == SubmitResult::full) {
        std::this_thread::yield();
    }
    CHECK(gate.drained == 0);
    gate.allow_issue.signal();
    issuer.join();
    gate.in_callback.wait();
    CHECK(table.try_submit(1, 0, 1) == SubmitResult::closed);
    CHECK(table.inflight() == 1 && gate.drained == 0);
    gate.allow_return.signal();
    first.join();
    second.join();
    CHECK(gate.drained == 2);
    test_support::expect_clean(table, 1);

    unsigned callbacks = 0;
    {
        auto count = [](void* ctx, const Completion& c) noexcept {
            CHECK(c.outcome == Outcome::aborted);
            ++*static_cast<unsigned*>(ctx);
        };
        SafeIoSlotTable implicit(32, 4, std::make_unique<MockBackend>(), count, &callbacks);
        for (unsigned i = 0; i < 32; ++i) {
            CHECK(implicit.try_submit(i, 0, 4) == SubmitResult::accepted);
        }
    }
    CHECK(callbacks == 32);
}
