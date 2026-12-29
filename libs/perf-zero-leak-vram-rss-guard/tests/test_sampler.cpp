#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#else
#include <dirent.h>
#include <fcntl.h>
#include <unistd.h>
#endif

#include "check.hpp"
#include "leak_guard/guard.hpp"

#include <array>
#include <limits>
#include <string>

using namespace leak_guard;

namespace {

std::optional<std::uint64_t> read_counter(void* context) {
    return *static_cast<std::optional<std::uint64_t>*>(context);
}

void check_native_counts(ResourceSampler& native) {
    const auto before = native.sample();
    CHECK(before);
#ifdef _WIN32
    DWORD handles{};
    CHECK(GetProcessHandleCount(GetCurrentProcess(), &handles));
    CHECK(handles == before->fd_count);
    const HANDLE extra = CreateEventW(nullptr, FALSE, FALSE, nullptr);
    CHECK(extra != nullptr);
    const auto during = native.sample();
    CHECK(during && during->fd_count == before->fd_count + 1);
    CHECK(CloseHandle(extra));
#else
    DIR* directory = ::opendir("/proc/self/fd");
    CHECK(directory);
    const auto self = std::to_string(::dirfd(directory));
    std::uint64_t expected{};
    while (const auto* entry = ::readdir(directory)) {
        if (entry->d_name[0] != '.' && self != entry->d_name) {
            ++expected;
        }
    }
    CHECK(::closedir(directory) == 0);
    CHECK(before->fd_count == expected);

    // Exercise multiple directory batches when the descriptor limit allows.
    std::array<int, 256> extra{};
    std::size_t opened = 0;
    for (int& fd : extra) {
        fd = ::open("/dev/null", O_RDONLY);
        if (fd == -1) {
            CHECK(opened >= 2);
            CHECK(::close(extra[--opened]) == 0);
            break;
        }
        ++opened;
    }
    const auto during = native.sample();
    CHECK(during && during->fd_count == before->fd_count + opened);
    while (opened > 0) {
        CHECK(::close(extra[--opened]) == 0);
    }
#endif
    const auto after = native.sample();
    CHECK(after && after->fd_count == before->fd_count);
}

void check_retained_resources() {
    std::optional<std::uint64_t> vram = 0;
    std::optional<std::uint64_t> sockets = 0;
    ResourceSampler native({read_counter, &vram}, {read_counter, &sockets});
    GuardConfig limits{0, 8, true, true};
    // Keep this check independent of page faults in the test runtime.
    limits.max_rss_slope = limits.max_virtual_slope = std::numeric_limits<double>::max();
    limits.max_rss_delta = limits.max_virtual_delta = std::numeric_limits<std::uint64_t>::max();
#ifdef _WIN32
    std::array<HANDLE, 8> held{};
#else
    std::array<int, 8> held{};
#endif
    std::size_t index = 0;
    const auto report = LeakRegressionGuard(limits).run(native, [&] {
        *vram += 65536;
        ++*sockets;
        auto& handle = held.at(index++);
#ifdef _WIN32
        handle = CreateEventW(nullptr, FALSE, FALSE, nullptr);
        CHECK(handle != nullptr);
#else
        handle = ::open("/dev/null", O_RDONLY);
        CHECK(handle >= 0);
#endif
    });
    CHECK(index == held.size());
    for (auto handle : held) {
#ifdef _WIN32
        CHECK(CloseHandle(handle));
#else
        CHECK(::close(handle) == 0);
#endif
    }
    const auto after = native.sample();
    CHECK(report.exit_code() == 1);
    CHECK(report.metric(Metric::fd).slope == 1);
    CHECK(report.metric(Metric::fd).delta_magnitude() == held.size());
    CHECK(report.metric(Metric::vram).slope == 65536);
    CHECK(report.metric(Metric::close_wait).slope == 1);
    CHECK(after && after->fd_count == report.metric(Metric::fd).start);
}

} // namespace

int main() {
    ResourceSampler native;
    const auto plain = native.sample();
    CHECK(plain && plain->rss_bytes > 0 && plain->virtual_bytes > 0);
    CHECK(!plain->vram_bytes && !plain->close_wait_count);
    check_native_counts(native);
    check_retained_resources();

    std::optional<std::uint64_t> vram = 0;
    std::optional<std::uint64_t> sockets = 9;
    ResourceSampler hooked({read_counter, &vram}, {read_counter, &sockets});
    const auto first = hooked.sample();
    CHECK(first && first->vram_bytes == 0 && first->close_wait_count == 9);
    vram = std::numeric_limits<std::uint64_t>::max();
    sockets = 0;
    const auto next = hooked.sample();
    CHECK(next && next->vram_bytes == vram && next->close_wait_count == 0);
    sockets.reset();
    CHECK(!hooked.sample());
    sockets = 1;
    vram.reset();
    CHECK(!hooked.sample());

    const std::array trace{*plain, *first};
    MockSampler mock(trace);
    CHECK(mock.sample()->fd_count == plain->fd_count);
    CHECK(mock.sample()->close_wait_count == 9);
    CHECK(!mock.sample() && mock.consumed() == 2);
    mock.reset();
    CHECK(mock.consumed() == 0 && !mock.sample()->vram_bytes);
}
