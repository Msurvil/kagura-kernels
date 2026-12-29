#include "grpo/process.hpp"

#include <algorithm>
#include <cerrno>
#include <csignal>
#include <fcntl.h>
#include <spawn.h>
#include <sys/wait.h>
#include <thread>
#include <unistd.h>

extern char** environ;

namespace grpo {
namespace {
using Clock = std::chrono::steady_clock;
using namespace std::chrono_literals;

int spawn_child(const ProcessSpec& spec, char** args, pid_t& pid) {
    posix_spawn_file_actions_t files;
    int error = posix_spawn_file_actions_init(&files);
    if (error != 0) {
        return error;
    }
    posix_spawnattr_t attr;
    error = posix_spawnattr_init(&attr);
    if (error != 0) {
        posix_spawn_file_actions_destroy(&files);
        return error;
    }

    for (const int fd : {STDIN_FILENO, STDOUT_FILENO, STDERR_FILENO}) {
        error = posix_spawn_file_actions_addopen(&files, fd, "/dev/null",
                                                 fd == STDIN_FILENO ? O_RDONLY : O_WRONLY, 0);
        if (error != 0) {
            break;
        }
    }
    if (!error) {
        error = posix_spawnattr_setpgroup(&attr, 0);
    }
    if (!error) {
        error = posix_spawnattr_setflags(&attr, POSIX_SPAWN_SETPGROUP);
    }
    if (!error) {
        error = posix_spawn(&pid, spec.executable.c_str(), &files, &attr, args, environ);
    }
    posix_spawnattr_destroy(&attr);
    posix_spawn_file_actions_destroy(&files);
    return error;
}

} // namespace

ProcessResult LocalProcessRunner::execute(const ProcessSpec& spec) const {
    std::vector<char*> args;
    args.reserve(spec.arguments.size() + 2);
    // posix_spawn accepts mutable pointers but leaves the parent's strings intact.
    args.push_back(const_cast<char*>(spec.executable.c_str()));
    for (const auto& arg : spec.arguments) {
        args.push_back(const_cast<char*>(arg.c_str()));
    }
    args.push_back(nullptr);

    const auto start = Clock::now();
    const auto elapsed = [&] {
        return std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now() - start);
    };
    pid_t pid{};
    if (const int error = spawn_child(spec, args.data(), pid)) {
        return {ProcessStatus::launch_failed, -1, elapsed(), {error, std::generic_category()}};
    }

    const auto deadline = start + spec.timeout;
    int status = 0;
    for (;;) {
        const pid_t result = waitpid(pid, &status, WNOHANG);
        if (result == pid) {
            if (WIFEXITED(status)) {
                return {ProcessStatus::exited, WEXITSTATUS(status), elapsed()};
            }
            if (WIFSIGNALED(status)) {
                return {ProcessStatus::signaled, WTERMSIG(status), elapsed()};
            }
        } else if (result < 0 && errno != EINTR) {
            const int error = errno;
            return {ProcessStatus::system_error, -1, elapsed(), {error, std::generic_category()}};
        }

        const auto now = Clock::now();
        if (now >= deadline) {
            // The child leads its own process group. Stop its descendants too.
            if (kill(-pid, SIGKILL) < 0 && kill(pid, SIGKILL) < 0 && errno != ESRCH) {
                const int error = errno;
                return {ProcessStatus::system_error, -1, elapsed(), {error, std::generic_category()}};
            }
            while (waitpid(pid, &status, 0) < 0) {
                if (errno != EINTR) {
                    const int error = errno;
                    return {ProcessStatus::system_error, -1, elapsed(), {error, std::generic_category()}};
                }
            }
            return {ProcessStatus::timed_out, -1, elapsed()};
        }
        std::this_thread::sleep_until(std::min(deadline, now + 1ms));
    }
}

} // namespace grpo
