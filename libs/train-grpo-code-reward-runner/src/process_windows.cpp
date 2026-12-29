#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>

#include "grpo/process.hpp"

#include <memory>

namespace grpo {
namespace {

using Handle = std::unique_ptr<void, decltype(&CloseHandle)>;
using Clock = std::chrono::steady_clock;

std::error_code last_error() {
    return {static_cast<int>(GetLastError()), std::system_category()};
}

// Quote one argument for the C runtime, doubling runs of backslashes
// before a literal quote or the final delimiter.
std::error_code append_argument(std::wstring& line, const std::string& arg) {
    if (arg.size() > 32767) {
        return std::make_error_code(std::errc::argument_list_too_long);
    }
    std::wstring wide(arg.size(), L'\0');
    if (!arg.empty()) {
        const auto length = static_cast<int>(arg.size());
        const int n = MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS, arg.data(), length,
                                          wide.data(), length);
        if (!n) {
            return last_error();
        }
        wide.resize(static_cast<std::size_t>(n));
    }
    line += L" \"";
    std::size_t slashes = 0;
    for (const wchar_t c : wide) {
        if (c == L'\\') {
            ++slashes;
        } else {
            line.append(c == L'"' ? 2 * slashes + 1 : slashes, L'\\');
            line += c;
            slashes = 0;
        }
    }
    line.append(2 * slashes, L'\\');
    line += L'"';
    if (line.size() >= 32767) {
        return std::make_error_code(std::errc::argument_list_too_long);
    }
    return {};
}

} // namespace

ProcessResult LocalProcessRunner::execute(const ProcessSpec& spec) const {
    std::error_code ec;
    const auto executable = std::filesystem::absolute(spec.executable, ec);
    if (ec) {
        return {ProcessStatus::launch_failed, -1, {}, ec};
    }
    std::wstring command = L"\"" + executable.native() + L"\"";
    for (const auto& arg : spec.arguments) {
        if (const auto error = append_argument(command, arg)) {
            return {ProcessStatus::launch_failed, -1, {}, error};
        }
    }

    Handle job(CreateJobObjectW(nullptr, nullptr), &CloseHandle);
    if (!job) {
        return {ProcessStatus::system_error, -1, {}, last_error()};
    }
    JOBOBJECT_EXTENDED_LIMIT_INFORMATION limits{};
    limits.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE;
    if (!SetInformationJobObject(job.get(), JobObjectExtendedLimitInformation, &limits,
                                 sizeof(limits))) {
        return {ProcessStatus::system_error, -1, {}, last_error()};
    }

    STARTUPINFOW startup{};
    startup.cb = sizeof(startup);
    PROCESS_INFORMATION info{};
    const auto start = Clock::now();
    const auto elapsed = [&] {
        return std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now() - start);
    };
    if (!CreateProcessW(executable.c_str(), command.data(), nullptr, nullptr, FALSE,
                        CREATE_SUSPENDED | CREATE_NO_WINDOW, nullptr, nullptr, &startup, &info)) {
        const auto error = last_error();
        return {ProcessStatus::launch_failed, -1, elapsed(), error};
    }
    Handle process(info.hProcess, &CloseHandle);
    Handle thread(info.hThread, &CloseHandle);
    // Assign before the first instruction so descendants join the job too.
    if (!AssignProcessToJobObject(job.get(), process.get()) ||
        ResumeThread(thread.get()) == static_cast<DWORD>(-1)) {
        const auto error = last_error();
        TerminateProcess(process.get(), 1);
        return {ProcessStatus::system_error, -1, elapsed(), error};
    }

    const auto left = std::chrono::ceil<std::chrono::milliseconds>(spec.timeout - elapsed());
    const DWORD wait = WaitForSingleObject(process.get(),
        left.count() > 0 ? static_cast<DWORD>(left.count()) : 0);
    if (wait == WAIT_TIMEOUT) {
        if (!TerminateJobObject(job.get(), 1)) {
            const auto error = last_error();
            return {ProcessStatus::system_error, -1, elapsed(), error};
        }
        return {ProcessStatus::timed_out, -1, elapsed()};
    }
    DWORD code{};
    if (wait != WAIT_OBJECT_0 || !GetExitCodeProcess(process.get(), &code)) {
        const auto error = last_error();
        return {ProcessStatus::system_error, -1, elapsed(), error};
    }
    return {ProcessStatus::exited, code, elapsed()};
}

} // namespace grpo
#endif
