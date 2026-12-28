// SPDX-License-Identifier: MIT
#include "engine.hpp"

#include <cerrno>
#include <condition_variable>
#include <fcntl.h>
#include <mutex>
#include <stdexcept>
#include <thread>
#include <unistd.h>

namespace slab_io::detail {
namespace {

class PreadEngine final : public Engine {
public:
    PreadEngine(int fd, const ReaderOptions& options)
        : fd_(fd), waiting_(task_capacity(options)), done_(task_capacity(options)) {
        workers_.reserve(options.queue_depth);
        try {
            for (std::size_t i = 0; i < options.queue_depth; ++i)
                workers_.emplace_back([this] { run(); });
        } catch (...) {
            shutdown();
            throw;
        }
    }
    ~PreadEngine() override { shutdown(); }
    Backend kind() const noexcept override { return Backend::pread; }

    void submit(std::span<Task* const> tasks) override {
        {
            std::lock_guard lock(mutex_);
            for (auto* task : tasks) waiting_.push(task);
        }
        if (tasks.size() == 1) work_.notify_one();
        else work_.notify_all();
    }

    Task* reap(bool wait) override {
        std::unique_lock lock(mutex_);
        if (wait) ready_.wait(lock, [this] { return done_.size() != 0; });
        return done_.pop();
    }

private:
    void shutdown() {
        {
            std::lock_guard lock(mutex_);
            stopping_ = true;
        }
        work_.notify_all();
        for (auto& worker : workers_) worker.join();
    }

    void run() {
        for (;;) {
            Task* task;
            {
                std::unique_lock lock(mutex_);
                for (;;) {
                    if (stopping_) return;
                    task = waiting_.pop();
                    if (task) break;
                    work_.wait(lock);
                }
            }
            ssize_t n;
            do {
                n = ::pread(fd_, task->buffer, task->padded, static_cast<off_t>(task->offset));
            } while (n < 0 && errno == EINTR);
            if (n < 0) task->error = {errno, std::generic_category()};
            else task->transferred = static_cast<std::size_t>(n);
            {
                std::lock_guard lock(mutex_);
                done_.push(task);
            }
            ready_.notify_one();
        }
    }

    const int fd_;
    std::mutex mutex_;
    std::condition_variable work_, ready_;
    Queue<Task> waiting_, done_;
    std::vector<std::thread> workers_;
    bool stopping_ = false;
};

struct File {
    explicit File(const std::filesystem::path& path, bool direct)
        : fd(::open(path.c_str(), O_RDONLY | O_CLOEXEC | (direct ? O_DIRECT : 0))) {
        if (fd < 0) throw std::system_error(errno, std::generic_category(), "open");
    }
    ~File() { ::close(fd); }
    File(const File&) = delete;
    File& operator=(const File&) = delete;
    int fd;
};

// Declare the file first so it remains open through engine shutdown.
class LinuxEngine final : public Engine {
public:
    LinuxEngine(const std::filesystem::path& path, const ReaderOptions& options)
        : file_(path, options.direct_io) {
        if (options.backend != Backend::automatic && options.backend != Backend::pread &&
            options.backend != Backend::io_uring)
            throw std::invalid_argument("invalid Linux file backend");
        if (options.backend != Backend::pread) {
#ifdef SLAB_HAS_URING
            try {
                engine_ = make_uring(file_.fd, options);
                return;
            } catch (const std::system_error&) {
                if (options.backend == Backend::io_uring) throw;
            }
#else
            if (options.backend == Backend::io_uring)
                throw std::system_error(std::make_error_code(std::errc::not_supported), "io_uring");
#endif
        }
        engine_ = std::make_unique<PreadEngine>(file_.fd, options);
    }

    Backend kind() const noexcept override { return engine_->kind(); }
    void submit(std::span<Task* const> tasks) override { engine_->submit(tasks); }
    Task* reap(bool wait) override { return engine_->reap(wait); }

private:
    File file_;
    std::unique_ptr<Engine> engine_;
};

} // namespace

std::unique_ptr<Engine> make_linux(const std::filesystem::path& path, const ReaderOptions& options) {
    return std::make_unique<LinuxEngine>(path, options);
}

} // namespace slab_io::detail
