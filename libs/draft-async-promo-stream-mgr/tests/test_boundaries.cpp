#include "test_support.hpp"
#include "draft_promo/cpu_backend.hpp"
#include "draft_promo/sim_backend.hpp"

#include <stdexcept>

namespace {

template<class Error, class Function>
void expect_error(Function fn) {
    try {
        fn();
    } catch (const Error&) {
        return;
    }
    CHECK(false);
}

void check_backend(dp::StreamEventBackend& backend) {
    CHECK(!backend.wait({}));
    CHECK(!backend.wait({dp::Stream::Transfer, 1}));
    CHECK(!backend.signaled({}));
    CHECK(!backend.try_submit(dp::Stream::Compute, {}));
    CHECK(backend.completed(dp::Stream::Compute) == 0);
}

} // namespace

int main() {
    using dp::Status;
    ::expect_error<std::invalid_argument>([] { dp::SimBackend backend(0); });
    ::expect_error<std::invalid_argument>([] { dp::CpuBackend backend(0); });
    dp::SimBackend backend(1);
    ::check_backend(backend);
    {
        dp::CpuBackend cpu(1);
        ::check_backend(cpu);
    }
    for (const auto config : {dp::Config{0}, dp::Config{1, 0}, dp::Config{1, 1, 0},
                              dp::Config{1, 1, 1, 0, 0}}) {
        ::expect_error<std::invalid_argument>([&] { dp::PromotionManager m(backend, config); });
    }
    ::expect_error<std::length_error>([&] {
        dp::PromotionManager m(backend, {UINT32_MAX, UINT32_MAX});
    });
    ::expect_error<std::length_error>([&] {
        dp::PromotionManager m(backend, {1, UINT32_MAX, 1, 1, UINT32_MAX});
    });

    dp::PromotionManager manager(backend, {1, 1, 1, UINT64_MAX, 1});
    CHECK(!manager.inspect(0, 1) && !manager.inspect(UINT32_MAX, 0));
    CHECK(!manager.promotions_used(1));
    CHECK(manager.evict(1, 0) == Status::InvalidLayer);
    CHECK(manager.try_promote(1, 0, test::idle()).status == Status::InvalidLayer);
    CHECK(manager.try_read(1, 0, test::idle()).status == Status::InvalidLayer);
    CHECK(manager.try_promote(0, 0, {}).status == Status::InvalidWork);
    CHECK(manager.try_read(0, 0, {}).status == Status::InvalidWork);
    CHECK(manager.promotions_used(0) == 0);
    CHECK(backend.wait(manager.try_promote(0, UINT32_MAX, test::idle(UINT64_MAX)).fence));
    CHECK(backend.now() == UINT64_MAX);
    CHECK(manager.begin_round(UINT64_MAX - 1));
    CHECK(manager.try_promote(0, 0, test::idle()).status == Status::CoolingDown);
    CHECK(manager.begin_round(UINT64_MAX));
    CHECK(!manager.begin_round(0));
    CHECK(manager.try_promote(0, 0, test::idle()).status == Status::BackendRejected);
    CHECK(manager.inspect(0, 0)->expert == UINT32_MAX);
    CHECK(backend.wait(manager.try_read(0, UINT32_MAX, test::idle(0)).fence));
    CHECK(manager.evict(0, UINT32_MAX) == Status::Evicted);
    CHECK(backend.wait(manager.try_promote(0, 0, test::idle(0)).fence));
    CHECK(manager.inspect(0, 0)->expert == 0);
}
