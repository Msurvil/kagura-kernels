// SPDX-License-Identifier: MIT
#include "internal.hpp"

#include <algorithm>
#include <cerrno>
#include <fcntl.h>
#include <limits>
#include <unistd.h>

namespace dual_lane::detail {

NativeFile::NativeFile(const std::filesystem::path& path, Lane, std::size_t)
    : fd_(::open(path.c_str(), O_RDONLY | O_CLOEXEC)) {
    if (fd_ < 0) {
        throw std::system_error(errno, std::generic_category(), "open");
    }
}

NativeFile::~NativeFile() { ::close(fd_); }

Completion NativeFile::read(RequestPtr request) const noexcept {
    std::size_t total = 0;
    while (total < request->size && !request->cancelled.load()) {
        const auto count = std::min<std::size_t>(request->size - total,
                                                 std::numeric_limits<ssize_t>::max());
        const auto n = ::pread(fd_, request->storage.get() + total, count,
                               static_cast<off_t>(request->offset + total));
        if (n == 0) {
            break;
        }
        if (n < 0) {
            if (errno == EINTR) {
                continue;
            }
            return {request.get(), 0, {errno, std::generic_category()}};
        }
        total += static_cast<std::size_t>(n);
    }
    return {request.get(), total, {}};
}

// POSIX cannot safely interrupt an arbitrary pread. The lane discards its
// result on return and retains the buffer and reservation until then.
void NativeFile::cancel(Request&) const noexcept {}

} // namespace dual_lane::detail
