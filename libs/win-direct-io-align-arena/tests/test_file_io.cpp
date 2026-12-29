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
#include <cstdlib>
#include <fcntl.h>
#include <unistd.h>
#endif

#include "io_fixture.hpp"

#include <cstdio>

#ifdef _WIN32

void verify(HANDLE file, std::span<const std::byte> data, std::size_t sector) {
    fixture::check_reads(data, sector, [file](std::uint64_t offset, std::span<std::byte> output) {
        LARGE_INTEGER position{};
        position.QuadPart = static_cast<LONGLONG>(offset);
        CHECK(::SetFilePointerEx(file, position, nullptr, FILE_BEGIN));
        DWORD received = 0;
        CHECK(::ReadFile(file, output.data(), static_cast<DWORD>(output.size()), &received, nullptr));
        return static_cast<std::size_t>(received);
    });
}

int main() {
    const auto data = fixture::contents();
    wchar_t directory[MAX_PATH + 1]{};
    wchar_t path[MAX_PATH + 1]{};
    const auto length = ::GetTempPathW(MAX_PATH + 1, directory);
    CHECK(length > 0 && length <= MAX_PATH);
    CHECK(::GetTempFileNameW(directory, L"dio", 0, path));
    const auto file = ::CreateFileW(path, GENERIC_READ | GENERIC_WRITE, 0, nullptr, CREATE_ALWAYS,
                                    FILE_ATTRIBUTE_NORMAL, nullptr);
    CHECK(file != INVALID_HANDLE_VALUE);
    DWORD written = 0;
    CHECK(::WriteFile(file, data.data(), static_cast<DWORD>(data.size()), &written, nullptr));
    CHECK(written == data.size() && ::FlushFileBuffers(file));
    verify(file, data, 512);
    verify(file, data, 4096);
    CHECK(::CloseHandle(file));

    const auto direct = ::CreateFileW(path, GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING,
                                      FILE_FLAG_NO_BUFFERING, nullptr);
    if (direct == INVALID_HANDLE_VALUE) {
        const auto error = ::GetLastError();
        CHECK(error == ERROR_NOT_SUPPORTED || error == ERROR_INVALID_FUNCTION ||
              error == ERROR_INVALID_PARAMETER);
        std::printf("Temp volume rejected FILE_FLAG_NO_BUFFERING (error %lu)\n", error);
    } else {
        verify(direct, data, 4096);
        CHECK(::CloseHandle(direct));
        std::puts("FILE_FLAG_NO_BUFFERING reads passed");
    }
    CHECK(::DeleteFileW(path));
}

#else

void verify(int file, std::span<const std::byte> data, std::size_t sector) {
    fixture::check_reads(data, sector, [file](std::uint64_t offset, std::span<std::byte> output) {
        ssize_t received;
        do {
            received = ::pread(file, output.data(), output.size(), static_cast<off_t>(offset));
        } while (received == -1 && errno == EINTR);
        CHECK(received >= 0);
        return static_cast<std::size_t>(received);
    });
}

int main() {
    const auto data = fixture::contents();
    char path[] = "arena-XXXXXX";
    const int file = ::mkstemp(path);
    CHECK(file >= 0);
    std::size_t written = 0;
    while (written != data.size()) {
        const auto result = ::write(file, data.data() + written, data.size() - written);
        if (result == -1 && errno == EINTR) {
            continue;
        }
        CHECK(result > 0);
        written += static_cast<std::size_t>(result);
    }
    CHECK(::fsync(file) == 0);
#ifdef O_DIRECT
    const int direct = ::open(path, O_RDONLY | O_DIRECT);
    if (direct == -1) {
        const int error = errno;
        CHECK(error == EINVAL || error == EOPNOTSUPP || error == ENOSYS);
        std::printf("Temp volume rejected O_DIRECT (errno %d)\n", error);
    }
#endif
    CHECK(::unlink(path) == 0);
    verify(file, data, 512);
    verify(file, data, 4096);
    CHECK(::close(file) == 0);
#ifdef O_DIRECT
    if (direct >= 0) {
        verify(direct, data, 4096);
        CHECK(::close(direct) == 0);
        std::puts("O_DIRECT reads passed");
    }
#endif
}

#endif
