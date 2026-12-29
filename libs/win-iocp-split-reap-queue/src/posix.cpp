#include "worker.hpp"

#include <cerrno>
#include <fcntl.h>
#include <unistd.h>

namespace split_reap::detail {
namespace {

struct File {
    explicit File(const std::filesystem::path& path) : fd(::open(path.c_str(), O_RDONLY | O_CLOEXEC)) {
        if (fd < 0) {
            throw std::system_error(errno, std::generic_category(), "open");
        }
    }

    ~File() { ::close(fd); }
    File(const File&) = delete;
    File& operator=(const File&) = delete;

    int fd;
};

struct PosixReader {
    std::shared_ptr<File> file;

    void operator()(Work& work) const noexcept {
        static_assert(sizeof(off_t) >= 8);
        ssize_t bytes;
        do {
            bytes = ::pread(file->fd, work.destination.data(), work.destination.size(),
                            static_cast<off_t>(work.offset));
        } while (bytes < 0 && errno == EINTR);
        if (bytes < 0) {
            work.completion.error = {errno, std::generic_category()};
        } else {
            work.completion.bytes = static_cast<std::size_t>(bytes);
        }
    }
};

} // namespace

FileLanes open_file(const std::filesystem::path& path, QueueDepths depths) {
    using PosixLane = WorkerLane<PosixReader>;
    const PosixReader reader{std::make_shared<File>(path)};
    return {
        std::make_unique<PosixLane>(Lane::Foreground, depths.foreground, reader),
        std::make_unique<PosixLane>(Lane::Background, depths.background, reader)
    };
}

} // namespace split_reap::detail
