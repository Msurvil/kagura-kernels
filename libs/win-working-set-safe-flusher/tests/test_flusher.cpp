#include "mock.hpp"

#include <stdexcept>

using namespace wsf;

int main() {
    test::Pages pages(4);
    const auto page = pages.page;
    RegionRegistry registry(3);
    const auto file = registry.add(pages[0], 2 * page, RegionClass::ColdMappedFile, 0).value();
    const auto scratch = registry.add(pages[2], page, RegionClass::ScratchArena, 0).value();
    const auto recent = registry.add(pages[3], page, RegionClass::ColdMappedFile, 3).value();
    try {
        TargetedFlusher bad(registry, test::config, {});
        CHECK(false);
    } catch (const std::invalid_argument&) {}
    test::Mock mock;
    TargetedFlusher flusher(registry, test::config, mock.backend());
    CHECK(flusher.poll(0, 2).policy.decision == Decision::StaleEpoch);
    CHECK(flusher.poll(500, 3).attempted == 0);
    CHECK(flusher.prefetch(scratch, 3).status == Status::Rejected);
    const auto low = flusher.poll(150, 4);
    CHECK(low.attempted == 1 && low.file_bytes_processed == 2 * page);
    CHECK(mock.log[0].operation == Operation::CoolFile);
    CHECK(registry.touch(recent, 6));
    CHECK(flusher.poll(150, 7).attempted == 0);
    mock.fail_at = pages[0];
    const auto critical = flusher.poll(50, 8);
    CHECK(critical.attempted == 2 && critical.failed == 1);
    CHECK(critical.file_bytes_processed == 0 && critical.scratch_bytes_discarded == page);
    CHECK(critical.last_error.status == Status::SystemError && critical.last_error.system_error == 42);
    CHECK(mock.log[1].operation == Operation::ReleaseFile);
    CHECK(mock.log[2].operation == Operation::DiscardScratch);
    mock.fail_at = nullptr;
    CHECK(flusher.poll(50, 10).policy.decision == Decision::Cooldown);
    const auto retry = flusher.poll(50, 11);
    CHECK(retry.file_bytes_processed == 3 * page && retry.failed == 0);
    CHECK(retry.scratch_bytes_discarded == 0);
    CHECK(flusher.poll(50, 14).attempted == 0);
    CHECK(flusher.prefetch(file, 13).status == Status::StaleEpoch);
    CHECK(flusher.prefetch(file, 14).ok());
    CHECK(mock.log[5].operation == Operation::PrefetchFile);
    CHECK(mock.log[5].region.last_access == 14);
    CHECK(flusher.poll(50, 17).attempted == 0);
    CHECK(registry.touch(scratch, 17));
    CHECK(flusher.poll(50, 20).file_bytes_processed == 2 * page);
    CHECK(flusher.poll(0, 23).scratch_bytes_discarded == page);
    mock.fail_at = pages[3];
    CHECK(!flusher.prefetch(recent, 24).ok());
    CHECK(registry.get(recent)->last_access == 24);
    CHECK(flusher.poll(0, 26).attempted == 0);
    CHECK(mock.calls == 9);
}
