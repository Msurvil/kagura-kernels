#pragma once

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
#include <spawn.h>
#include <sys/wait.h>
#include <unistd.h>
#endif

#include <string>
#include <system_error>

namespace support {

// Re-run the test or benchmark with two simple, space-free arguments.
class Worker {
public:
    Worker(std::string executable, std::string mode, std::string name) {
#ifdef _WIN32
        std::string command = "\"" + executable + "\" " + mode + " " + name;
        STARTUPINFOA start{};
        start.cb = sizeof(start);
        PROCESS_INFORMATION child{};
        if (!CreateProcessA(executable.c_str(), command.data(), nullptr, nullptr, FALSE,
                            0, nullptr, nullptr, &start, &child)) {
            throw std::system_error(static_cast<int>(GetLastError()), std::system_category(),
                                    "CreateProcessA");
        }
        CloseHandle(child.hThread);
        process_ = child.hProcess;
        pid_ = child.dwProcessId;
#else
        char* args[]{executable.data(), mode.data(), name.data(), nullptr};
        const int error = posix_spawnp(&pid_, executable.c_str(), nullptr, nullptr, args, environ);
        if (error != 0) {
            throw std::system_error(error, std::generic_category(), "posix_spawnp");
        }
#endif
    }

    Worker(const Worker&) = delete;
    Worker& operator=(const Worker&) = delete;

    ~Worker() {
        if (pid_) {
            terminate();
            join();
        }
    }

    unsigned long id() const noexcept { return static_cast<unsigned long>(pid_); }

    void terminate() noexcept {
        if (pid_) {
#ifdef _WIN32
            TerminateProcess(process_, 99);
#else
            kill(pid_, SIGKILL);
#endif
        }
    }

    int join() noexcept {
        int result = -1;
#ifdef _WIN32
        DWORD code{};
        if (WaitForSingleObject(process_, INFINITE) == WAIT_OBJECT_0 &&
            GetExitCodeProcess(process_, &code)) {
            result = static_cast<int>(code);
        }
        CloseHandle(process_);
#else
        int status{};
        pid_t child;
        do {
            child = waitpid(pid_, &status, 0);
        } while (child < 0 && errno == EINTR);
        if (child == pid_ && WIFEXITED(status)) {
            result = WEXITSTATUS(status);
        }
#endif
        pid_ = 0;
        return result;
    }

private:
#ifdef _WIN32
    HANDLE process_{};
    DWORD pid_{};
#else
    pid_t pid_{};
#endif
};

} // namespace support
