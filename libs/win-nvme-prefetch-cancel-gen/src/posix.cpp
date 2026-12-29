#include "detail.hpp"

#include <algorithm>
#include <cerrno>
#include <fcntl.h>
#include <system_error>
#include <unistd.h>

namespace cancel_gen {

void Prefetcher::Impl::open(const std::filesystem::path& file) {
    fd = ::open(file.c_str(), O_RDONLY | O_CLOEXEC);
    if (fd < 0) throw std::system_error(errno, std::generic_category(), "open prefetch file");
    manual = false;
    dispatcher = std::thread(&Impl::run, this);
    for (auto& reader : readers) reader = std::thread(&Impl::read_jobs, this);
}

Prefetcher::Impl::~Impl() {
    if (fd < 0) return;
    {
        std::lock_guard lock(mutex);
        stopping = true;
    }
    jobs.notify_all();
    wake();
    for (auto& reader : readers) {
        if (reader.joinable()) reader.join();
    }
    if (dispatcher.joinable()) dispatcher.join();
    ::close(fd);
}

void Prefetcher::Impl::wake() noexcept {
    if (pending.exchange(1, std::memory_order_release) == 0) pending.notify_one();
}

void Prefetcher::Impl::cancel_native(Slot&) noexcept {
    // quarantine_slot has published the cancel flag. The reader owns any
    // in-progress pread until it returns and posts the exact byte count.
}

void Prefetcher::Impl::run() {
    for (;;) {
        pending.wait(0, std::memory_order_acquire);
        pending.exchange(0, std::memory_order_acquire);
        std::lock_guard lock(mutex);
        sweep();
        drain(config.capacity);
        if (stopping && !quarantine.head && !active.head) return;
    }
}

void Prefetcher::Impl::read_jobs() {
    static_assert(sizeof(off_t) >= 8);
    constexpr std::uint32_t chunk_size = 64 * 1024;
    for (;;) {
        Slot* slot;
        {
            std::unique_lock lock(mutex);
            jobs.wait(lock, [&] { return stopping || queued.head; });
            if (stopping) return;
            slot = start();
            if (!slot) continue;
        }

        const auto request = slot->result.request;
        std::uint32_t bytes = 0, error = 0;
        while (bytes < request.bytes) {
            if (slot->cancel.load(std::memory_order_acquire) ||
                request.generation != epoch_gen.load(std::memory_order_acquire)) {
                error = ECANCELED;
                break;
            }
            const auto count = std::min(chunk_size, request.bytes - bytes);
            const auto n = ::pread(fd, slot->buffer + bytes, count,
                                   static_cast<off_t>(request.offset + bytes));
            if (n < 0) {
                if (errno == EINTR) continue;
                error = static_cast<std::uint32_t>(errno);
                break;
            }
            if (n == 0) break;
            bytes += static_cast<std::uint32_t>(n);
        }
        {
            std::lock_guard lock(mutex);
            post(*slot, bytes, error, error == ECANCELED);
        }
        wake();
    }
}

} // namespace cancel_gen
