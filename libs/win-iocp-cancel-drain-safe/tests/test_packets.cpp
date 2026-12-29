#include "support.hpp"

#include <stdexcept>

namespace {

class Manual final : public safe_io::Backend {
public:
    using Backend::deliver;
    std::uint32_t rejection = 0;
    bool* init_cleanup = nullptr;

private:
    void start(std::uint32_t) override {
        if (init_cleanup) {
            throw std::runtime_error("injected start failure");
        }
    }
    std::uint32_t issue(safe_io::Request) noexcept override { return rejection; }
    void cancel(std::uint32_t) noexcept override {}
    void stop() noexcept override {
        if (init_cleanup) {
            *init_cleanup = true;
        }
    }
};

} // namespace

int main() {
    using namespace safe_io;
    bool cleaned = false;
    try {
        auto partial = std::make_unique<Manual>();
        partial->init_cleanup = &cleaned;
        SafeIoSlotTable t(1, 1, std::move(partial));
        CHECK(false);
    } catch (const std::runtime_error&) {
        CHECK(cleaned);
    }

    auto owned = std::make_unique<Manual>();
    auto& backend = *owned;
    int callbacks = 0;
    const auto handler = [](void* ctx, const Completion& c) noexcept {
        auto& calls = *static_cast<int*>(ctx);
        if (calls == 0) {
            CHECK(c.outcome == Outcome::failed && c.error == 37);
        }
        CHECK(c.data.empty());
        ++calls;
    };
    SafeIoSlotTable table(1, 8, std::move(owned), handler, &callbacks);
    backend.rejection = 37;
    CHECK(table.try_submit(8, 0, 1) == SubmitResult::accepted);
    CHECK(callbacks == 1 && table.inflight() == 0);
    backend.rejection = 0;
    CHECK(table.try_submit(8, 0, 8) == SubmitResult::accepted);
    const auto first = table.inspect(0)->ticket;
    CHECK(backend.deliver(first, Outcome::success));
    CHECK(!backend.deliver(first, Outcome::success));
    CHECK(table.try_submit(8, 0, 8) == SubmitResult::accepted);
    const auto second = table.inspect(0)->ticket;
    CHECK(!backend.deliver(first, Outcome::aborted));
    CHECK(!backend.deliver({1, 8, 0}, Outcome::success));
    CHECK(!backend.deliver({0, 7, second.sequence}, Outcome::aborted));
    CHECK(!backend.deliver({0, 8, UINT32_MAX}, Outcome::success));
    CHECK(table.inflight() == 1 && callbacks == 2);
    CHECK(backend.deliver(second, Outcome::success, 9));
    CHECK(callbacks == 3 && table.inflight() == 0);
    CHECK(table.statistics().invalid_packets == 6);
    CHECK(table.statistics().failed == 2);
    CHECK(table.statistics().succeeded == 1);
    return 0;
}
