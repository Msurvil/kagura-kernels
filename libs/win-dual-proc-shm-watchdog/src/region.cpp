#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#else
#include <cerrno>
#include <csignal>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <unistd.h>
#endif

#include "region.hpp"

#include <new>
#include <stdexcept>
#include <system_error>

namespace shmipc::detail {
namespace {

constexpr auto length = sizeof(SharedLayout);

std::string native_name(std::string_view name) {
    constexpr std::string_view allowed =
        "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-";
    if (name.empty() || name.size() > 128 || name.find_first_not_of(allowed) != name.npos) {
        throw std::invalid_argument("Invalid shared memory name");
    }
#ifdef _WIN32
    std::string result = "Local\\shmipc_";
#else
    std::string result = "/shmipc_";
#endif
    result.append(name);
    return result;
}

} // namespace

void Region::unmap() noexcept {
#ifdef _WIN32
    UnmapViewOfFile(view_);
    CloseHandle(mapping_);
#else
    munmap(view_, length);
#endif
}

#ifdef _WIN32
void* Region::map() {
    static_assert(length <= MAXDWORD);
    SetLastError(ERROR_SUCCESS);
    const HANDLE file = creator_
        ? CreateFileMappingA(INVALID_HANDLE_VALUE, nullptr, PAGE_READWRITE, 0,
                             static_cast<DWORD>(length), name_.c_str())
        : OpenFileMappingA(FILE_MAP_READ | FILE_MAP_WRITE, FALSE, name_.c_str());
    const DWORD error = GetLastError();
    if (!file || (creator_ && error == ERROR_ALREADY_EXISTS)) {
        if (file) {
            CloseHandle(file);
        }
        throw std::system_error(static_cast<int>(error), std::system_category(),
                                "Shared file mapping");
    }
    void* view = MapViewOfFile(file, FILE_MAP_READ | FILE_MAP_WRITE, 0, 0, length);
    if (!view) {
        const DWORD map_error = GetLastError();
        CloseHandle(file);
        throw std::system_error(static_cast<int>(map_error), std::system_category(),
                                "MapViewOfFile");
    }
    mapping_ = file;
    return view;
}
#else
void* Region::map() {
    const int flags = O_RDWR | (creator_ ? O_CREAT | O_EXCL : 0);
    const int fd = shm_open(name_.c_str(), flags, 0600);
    if (fd == -1) {
        throw std::system_error(errno, std::generic_category(), "shm_open");
    }
    const auto fail = [&](int error, const char* operation) {
        close(fd);
        if (creator_) {
            shm_unlink(name_.c_str());
        }
        throw std::system_error(error, std::generic_category(), operation);
    };
    if (creator_ && ftruncate(fd, static_cast<off_t>(length)) != 0) {
        fail(errno, "ftruncate");
    }
    struct stat info{};
    if (fstat(fd, &info) != 0) {
        fail(errno, "fstat");
    }
    if (info.st_size != static_cast<off_t>(length)) {
        fail(EINVAL, "Incorrect mapping size");
    }
    void* view = mmap(nullptr, length, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
    if (view == MAP_FAILED) {
        fail(errno, "mmap");
    }
    close(fd);
    return view;
}
#endif

Region::Region(std::string_view name, Role role)
    : name_(native_name(name)), creator_(role == Role::Parent) {
    void* memory = map();
    if (creator_) {
        view_ = ::new (memory) SharedLayout;
        view_->signature.store(SharedLayout::format, std::memory_order_release);
    } else {
        view_ = static_cast<SharedLayout*>(memory);
        if (view_->signature.load(std::memory_order_acquire) != SharedLayout::format) {
            unmap();
            throw std::runtime_error("Mapping not initialized or incompatible");
        }
    }
}

void Region::unlink_name() noexcept {
#ifndef _WIN32
    // Only one endpoint may remove this name, even if a later pair reuses it.
    if (view_->unlinked.exchange(1, std::memory_order_acq_rel) == 0) {
        shm_unlink(name_.c_str());
    }
#endif
}

Region::~Region() {
    if (creator_) {
        unlink_name();
    }
    unmap();
}

std::uint32_t process_id() noexcept {
#ifdef _WIN32
    return GetCurrentProcessId();
#else
    return static_cast<std::uint32_t>(getpid());
#endif
}

bool process_alive(std::uint32_t pid) noexcept {
#ifdef _WIN32
    const HANDLE process = OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION | SYNCHRONIZE,
                                       FALSE, pid);
    if (!process) {
        // Access restrictions leave the heartbeat as the fallback.
        return GetLastError() != ERROR_INVALID_PARAMETER;
    }
    DWORD code{};
    const bool exited = GetExitCodeProcess(process, &code) && code != STILL_ACTIVE;
    const bool signaled = WaitForSingleObject(process, 0) == WAIT_OBJECT_0;
    CloseHandle(process);
    return !exited && !signaled;
#else
    const auto id = static_cast<pid_t>(pid);
    if (id <= 0 || (kill(id, 0) != 0 && errno == ESRCH)) {
        return false;
    }
    // A zombie still answers kill. Observe an exited child without reaping it.
    siginfo_t result{};
    return waitid(P_PID, static_cast<id_t>(id), &result, WEXITED | WNOHANG | WNOWAIT) != 0
        || result.si_pid != id;
#endif
}

} // namespace shmipc::detail
