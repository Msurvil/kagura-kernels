#include "check.hpp"
#include <nvme/io_priority_throttler.hpp>
#include <nvme/simulated_priority_scheduler.hpp>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#else
#include <unistd.h>
#endif

using namespace nvme;
using enum Priority;

static void platform_hints() {
#ifdef _WIN32
    CHECK(set_file_priority(nullptr, foreground) == HintResult::invalid_handle);
    CHECK(set_file_priority(INVALID_HANDLE_VALUE, background) == HintResult::invalid_handle);
    wchar_t folder[MAX_PATH + 1]{};
    wchar_t path[MAX_PATH + 1]{};
    const auto length = ::GetTempPathW(MAX_PATH + 1, folder);
    CHECK(length > 0 && length <= MAX_PATH);
    CHECK(::GetTempFileNameW(folder, L"iot", 0, path));
    const auto file = ::CreateFileW(path, GENERIC_READ | GENERIC_WRITE, 0, nullptr,
                                    OPEN_EXISTING, FILE_FLAG_DELETE_ON_CLOSE, nullptr);
    CHECK(file != INVALID_HANDLE_VALUE);
    for (const auto priority : {background, foreground}) {
        const auto result = set_file_priority(file, priority);
        CHECK(result == HintResult::applied || result == HintResult::unsupported ||
              result == HintResult::failed);
    }
    CHECK(::CloseHandle(file));
#else
    CHECK(set_file_priority(-1, background) == HintResult::invalid_handle);
    auto* file = std::tmpfile();
    CHECK(file);
    const auto descriptor = ::fileno(file);
    CHECK(set_file_priority(descriptor, background) == HintResult::unsupported);
    CHECK(set_file_priority(descriptor, foreground) == HintResult::unsupported);
    CHECK(std::fclose(file) == 0);
    CHECK(set_file_priority(descriptor, foreground) == HintResult::invalid_handle);
#endif
}

int main() {
    platform_hints();
    SimulatedPriorityScheduler<int, 3, 2> ready;
    CHECK(!ready.pop());
    CHECK(ready.try_push(background, 10));
    CHECK(ready.try_push(background, 11));
    CHECK(ready.try_push(foreground, 1));
    CHECK(ready.try_push(foreground, 2));
    CHECK(ready.try_push(foreground, 3));
    CHECK(!ready.try_push(foreground, 4));
    CHECK(ready.size(foreground) == 3 && ready.size(background) == 2);
    CHECK(ready.pop() == 1);
    CHECK(ready.try_push(foreground, 4));
    CHECK(ready.pop() == 2);
    CHECK(ready.pop() == 10);
    CHECK(ready.pop() == 3);
    CHECK(ready.pop() == 4);
    CHECK(!ready.pop(false));
    CHECK(ready.pop() == 11);
    CHECK(!ready.pop());

    // Uncontested reads do not use the foreground burst allowance.
    for (int i = 0; i < 3; ++i) {
        CHECK(ready.try_push(foreground, 5));
        CHECK(ready.pop() == 5);
    }
    CHECK(ready.try_push(background, 12));
    CHECK(ready.try_push(foreground, 6));
    CHECK(ready.try_push(foreground, 7));
    CHECK(ready.try_push(foreground, 8));
    CHECK(ready.pop() == 6);
    CHECK(ready.pop() == 7);
    CHECK(ready.pop(false) == 8);
    CHECK(ready.pop() == 12);

    IoPriorityThrottler io;
    SimulatedPriorityScheduler<IoPriorityThrottler::Permit, 1> queued;
    CHECK(queued.try_push(background, io.try_acquire(background, 64, 0)));
    auto second = io.try_acquire(background, 64, 0);
    CHECK(!queued.try_push(background, std::move(second)));
    CHECK(second && io.stats().bg_qd == 2);
    queued.pop()->complete(1);
    CHECK(io.stats().bg_qd == 1);
}
