#include "test_support.hpp"
#include "draft_promo/cpu_backend.hpp"

#include <array>
#include <atomic>
#include <thread>

namespace {

struct Gate {
    std::atomic<bool> entered{};
    std::atomic<bool> open{};

    static void hold(void* context, dp::Access) noexcept {
        auto& gate = *static_cast<Gate*>(context);
        gate.entered.store(true);
        while (!gate.open.load()) {
            std::this_thread::yield();
        }
    }

    void await_entry() const {
        while (!entered.load()) {
            std::this_thread::yield();
        }
    }
};

void check_blocked_workers() {
    using dp::Status;
    dp::CpuBackend backend(1);
    Gate transfer, compute;
    dp::PromotionManager manager(backend, {2, 1, 2, 0});
    const auto copy = manager.try_promote(0, 1, {Gate::hold, &transfer});
    CHECK(copy.status == Status::Submitted);
    transfer.await_entry();
    CHECK(!backend.signaled(copy.fence));
    CHECK(manager.try_read(0, 1, test::idle()).status == Status::NotReady);
    CHECK(manager.try_promote(1, 2, test::idle()).status == Status::BackendRejected);
    CHECK(manager.promotions_used(1) == 0);
    transfer.open.store(true);
    CHECK(backend.wait(copy.fence));
    const auto read = manager.try_read(0, 1, {Gate::hold, &compute});
    CHECK(read.status == Status::Submitted);
    compute.await_entry();
    CHECK(manager.try_promote(0, 3, test::idle()).status == Status::Busy);
    CHECK(manager.evict(0, 1) == Status::EvictPending);
    CHECK(manager.try_promote(0, 3, test::idle()).status == Status::Busy);
    // The transfer worker must progress even while compute is held.
    CHECK(backend.wait(manager.try_promote(1, 2, test::idle()).fence));
    CHECK(manager.try_read(1, 2, test::idle()).status == Status::BackendRejected);
    CHECK(manager.inspect(1, 0)->readers == 0);
    CHECK(!backend.signaled(read.fence));
    CHECK(manager.inspect(0, 0)->readers == 1);
    compute.open.store(true);
    CHECK(backend.wait(read.fence));
    CHECK(manager.try_promote(0, 3, test::idle()).status == Status::Submitted);
}

constexpr unsigned layers = 4;
constexpr unsigned epochs = 5000;

struct Probe {
    struct Cell {
        std::atomic<bool> writing{};
        std::atomic<unsigned> readers{};
        std::atomic<unsigned> payload{};
    };
    std::array<Cell, layers> cells{};
    std::atomic<unsigned> hazards{};
    unsigned copies{}; // Each counter is private to one worker until drain.
    unsigned reads{};

    static void copy(void* context, dp::Access a) noexcept {
        auto& probe = *static_cast<Probe*>(context);
        auto& cell = probe.cells[a.layer];
        cell.writing.store(true);
        if (cell.readers.load()) {
            ++probe.hazards;
        }
        cell.payload.store(a.expert);
        if ((a.round & 15) == 0) {
            std::this_thread::yield();
        }
        cell.writing.store(false);
        ++probe.copies;
    }

    static void compute(void* context, dp::Access a) noexcept {
        auto& probe = *static_cast<Probe*>(context);
        auto& cell = probe.cells[a.layer];
        ++cell.readers;
        if (cell.writing.load() || cell.payload.load() != a.expert) {
            ++probe.hazards;
        }
        if ((a.round & 7) == 0) {
            std::this_thread::yield();
        }
        if (cell.payload.load() != a.expert || cell.writing.load()) {
            ++probe.hazards;
        }
        --cell.readers;
        ++probe.reads;
    }
};

void stress_reuse() {
    using dp::Status;
    dp::CpuBackend backend(3);
    Probe probe;
    dp::PromotionManager manager(backend, {layers, 1, 1, 0, 2});
    for (unsigned epoch = 1; epoch <= epochs; ++epoch) {
        CHECK(manager.begin_round(epoch));
        for (unsigned layer = 0; layer < layers; ++layer) {
            const auto expert = epoch * layers + layer;
            for (;;) {
                const auto result = manager.try_promote(layer, expert, {Probe::copy, &probe});
                if (result.status == Status::Submitted) {
                    break;
                }
                CHECK(result.status == Status::BackendRejected || result.status == Status::Busy);
                std::this_thread::yield();
            }
        }
        for (unsigned layer = 0; layer < layers; ++layer) {
            const auto expert = epoch * layers + layer;
            for (unsigned n = 0; n < 2;) {
                const auto result = manager.try_read(layer, expert, {Probe::compute, &probe});
                if (result.status == Status::Submitted) {
                    ++n;
                } else {
                    CHECK(result.status == Status::NotReady || result.status == Status::BackendRejected);
                    std::this_thread::yield();
                }
            }
            const auto status = manager.evict(layer, expert);
            CHECK(status == Status::Evicted || status == Status::EvictPending);
        }
    }
    manager.flush_and_drain();
    CHECK(probe.copies == epochs * layers);
    CHECK(probe.reads == epochs * layers * 2);
    CHECK(probe.hazards.load() == 0);
}

} // namespace

int main() {
    ::check_blocked_workers();
    ::stress_reuse();
}
