#include "state.hpp"

#include <algorithm>
#include <cerrno>
#include <condition_variable>
#include <fcntl.h>
#include <mutex>
#include <stdexcept>
#include <sys/stat.h>
#include <system_error>
#include <thread>
#include <unistd.h>

namespace expert_io::detail {
namespace {

struct File {
    int fd = -1;
    ~File() { if (fd >= 0) ::close(fd); }
};

class Workers final : public State {
    File file;
    std::mutex mutex;
    std::condition_variable ready;
    std::condition_variable done;
    std::array<std::thread, 8> threads;
    std::array<std::uint32_t, max_chunks> queue{};
    std::uint32_t head{};
    std::uint32_t queued{};
    std::uint32_t remaining{};
    bool stopping{};

    void stop() noexcept {
        {
            std::lock_guard lock(mutex);
            stopping = true;
        }
        ready.notify_all();
        for (auto& thread : threads) {
            if (thread.joinable()) thread.join();
        }
    }

    std::uint32_t dequeue() noexcept {
        const auto index = queue[head];
        head = (head + 1) % max_chunks;
        --queued;
        return index;
    }

    void run() noexcept {
        std::unique_lock lock(mutex);
        for (;;) {
            ready.wait(lock, [this] { return queued || stopping; });
            if (stopping) return;
            auto& chunk = chunks[dequeue()];
            lock.unlock();

            std::uint64_t attempts = 0;
            ssize_t bytes;
            do {
                ++attempts;
                bytes = ::pread(file.fd, destination(chunk), chunk.length,
                                static_cast<off_t>(chunk.offset));
            } while (bytes < 0 && errno == EINTR);
            if (bytes < 0) {
                chunk.status = Status::error;
                chunk.error = static_cast<std::uint32_t>(errno);
            } else if (static_cast<std::uint64_t>(bytes) != chunk.length) {
                chunk.status = Status::short_read;
            }

            lock.lock();
            calls += attempts;
            if (--remaining == 0) done.notify_one();
        }
    }

    void start() noexcept override {
        {
            std::lock_guard lock(mutex);
            for (std::uint32_t i = 0; i < chunk_count; ++i)
                queue[(head + i) % max_chunks] = i;
            queued = remaining = chunk_count;
        }
        ready.notify_all();
    }

    void cancel() noexcept override {
        std::lock_guard lock(mutex);
        // pread already running on another thread must be allowed to finish.
        while (queued) {
            chunks[dequeue()].status = Status::cancelled;
            --remaining;
        }
    }

    void drain() noexcept override {
        std::unique_lock lock(mutex);
        done.wait(lock, [this] { return remaining == 0; });
    }

public:
    Workers(const std::filesystem::path& path, Options config) : State(config) {
        actual = Backend::posix;
        int flags = O_RDONLY | O_CLOEXEC;
#ifdef O_DIRECT
        flags |= O_DIRECT;
#endif
        file.fd = ::open(path.c_str(), flags);
        if (file.fd < 0) throw std::system_error(errno, std::generic_category(), "open");
#ifdef __APPLE__
        if (::fcntl(file.fd, F_NOCACHE, 1) < 0)
            throw std::system_error(errno, std::generic_category(), "F_NOCACHE");
#endif
        struct stat info{};
        if (::fstat(file.fd, &info) != 0)
            throw std::system_error(errno, std::generic_category(), "fstat");
        if (!S_ISREG(info.st_mode)) throw std::invalid_argument("expected a regular file");
        file_size = static_cast<std::uint64_t>(info.st_size);
        const auto count = std::min<std::size_t>(config.queue_depth * config.split_chunks,
                                                 threads.size());
        try {
            for (std::size_t i = 0; i < count; ++i)
                threads[i] = std::thread(&Workers::run, this);
        } catch (...) {
            stop();
            throw;
        }
    }

    ~Workers() override { stop(); }
};

} // namespace

std::unique_ptr<State> open_reader(const std::filesystem::path& path, Options options) {
    return std::make_unique<Workers>(path, options);
}

} // namespace expert_io::detail
