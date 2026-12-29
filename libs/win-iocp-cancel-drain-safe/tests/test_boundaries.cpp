#include "support.hpp"
#include "safe_io/file_backend.hpp"

#include <stdexcept>

namespace {
template<class F>
void expect_invalid(F run) {
    try {
        run();
        CHECK(false);
    } catch (const std::invalid_argument&) {
    }
}
} // namespace

int main() {
    using namespace safe_io;
    ::expect_invalid([] { SafeIoSlotTable t(0, 1, std::make_unique<MockBackend>()); });
    ::expect_invalid([] { SafeIoSlotTable t(1, 0, std::make_unique<MockBackend>()); });
    ::expect_invalid([] { SafeIoSlotTable t(1, 1, nullptr); });
    ::expect_invalid([] { (void)make_file_backend({}, 0); });
    if constexpr (sizeof(std::size_t) > 4) {
        ::expect_invalid([] { SafeIoSlotTable t(SIZE_MAX, 1, std::make_unique<MockBackend>()); });
        ::expect_invalid([] { SafeIoSlotTable t(1, SIZE_MAX, std::make_unique<MockBackend>()); });
    }
    try {
        SafeIoSlotTable t(1, 1, make_file_backend({}));
        CHECK(false);
    } catch (const std::system_error&) {
    }

    auto backend = std::make_unique<MockBackend>();
    auto& mock = *backend;
    SafeIoSlotTable table(1, 8, std::move(backend));
    CHECK(!table.inspect(1) && !table.inspect(SIZE_MAX));
    CHECK(!mock.complete_one(1));
    CHECK(table.try_submit(1, 0, 0) == SubmitResult::invalid);
    CHECK(table.try_submit(1, 0, 9) == SubmitResult::invalid);
    CHECK(table.try_submit(1, 0, SIZE_MAX) == SubmitResult::invalid);
    CHECK(table.try_submit(1, UINT64_MAX, 1) == SubmitResult::invalid);
    CHECK(table.try_submit(1, INT64_MAX, 2) == SubmitResult::invalid);
    test_support::expect_clean(table, 0);
    CHECK(table.try_submit(1, INT64_MAX, 1) == SubmitResult::accepted);
    CHECK(mock.complete_one(0));
    CHECK(table.try_submit(1, INT64_MAX - 7, 8) == SubmitResult::accepted);
    CHECK(mock.complete_one(0));
    test_support::expect_clean(table, 2);
}
