#include "dual_gpu_shm_activation_pipe.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <iostream>
#include <numeric>
#include <string>
#include <thread>
#include <vector>

#ifdef _WIN32
#  ifndef NOMINMAX
#    define NOMINMAX
#  endif
#  include <windows.h>
#else
#  include <fcntl.h>
#  include <signal.h>
#  include <sys/mman.h>
#  include <sys/wait.h>
#  include <unistd.h>
#endif

using dual_gpu_shm::ActivationPipe;
using dual_gpu_shm::ControlHeader;
using dual_gpu_shm::PipeConfig;
using dual_gpu_shm::PipeStatus;
using dual_gpu_shm::Slot;

namespace {

std::string make_name(const char* tag) {
#ifdef _WIN32
    return std::string("dgshm_") + tag + "_" + std::to_string(::GetCurrentProcessId());
#else
    static unsigned counter = 0;
    return std::string("/dgshm_") + tag + "_" + std::to_string(::getpid()) + "_" +
           std::to_string(++counter);
#endif
}

#define CHECK(expr) do { \
    if (!(expr)) { \
        std::cerr << "check failed at " << __FILE__ << ':' << __LINE__ << "\n  " #expr << '\n'; \
        return false; \
    } \
} while (false)

bool roundtrip(std::size_t bytes) {
    const auto name = make_name("roundtrip");
    PipeConfig config{name, bytes, 2, 100};
    PipeStatus status = PipeStatus::IoError;
    auto parent = ActivationPipe::create(config, &status);
    CHECK(parent && status == PipeStatus::Ok);
    auto child = ActivationPipe::open(config, &status);
    CHECK(child && status == PipeStatus::Ok);
    CHECK(parent->is_parent() && !child->is_parent());
    CHECK(parent->slot_bytes() == bytes && child->slot_bytes() == bytes);

    Slot write;
    CHECK(parent->acquire_write_slot(write) == PipeStatus::Ok);
    for (std::size_t i = 0; i < write.size; ++i) {
        write.data[i] = static_cast<std::byte>((i * 13U + bytes) & 0xffU);
    }
    CHECK(parent->commit_slot(write) == PipeStatus::Ok);

    Slot read;
    CHECK(child->acquire_read_slot(read) == PipeStatus::Ok);
    CHECK(read.size == bytes);
    for (std::size_t i = 0; i < read.size; ++i) {
        CHECK(read.data[i] == static_cast<std::byte>((i * 13U + bytes) & 0xffU));
    }
    CHECK(child->release_slot(read) == PipeStatus::Ok);

    CHECK(child->acquire_write_slot(write) == PipeStatus::Ok);
    for (std::size_t i = 0; i < write.size; ++i) {
        write.data[i] = static_cast<std::byte>((i * 7U + 3U) & 0xffU);
    }
    CHECK(child->commit_slot(write) == PipeStatus::Ok);
    CHECK(parent->acquire_read_slot(read) == PipeStatus::Ok);
    for (std::size_t i = 0; i < read.size; ++i) {
        CHECK(read.data[i] == static_cast<std::byte>((i * 7U + 3U) & 0xffU));
    }
    CHECK(parent->release_slot(read) == PipeStatus::Ok);
    parent->request_shutdown();
    return true;
}

bool checksum_stress() {
    const auto name = make_name("stress");
    PipeConfig config{name, 256, 2, 100};
    auto parent = ActivationPipe::create(config);
    auto child = ActivationPipe::open(config);
    CHECK(parent && child);
    std::uint64_t expected = 0;
    std::uint64_t received = 0;
    for (std::uint32_t n = 0; n < 100000; ++n) {
        Slot out;
        CHECK(parent->acquire_write_slot(out) == PipeStatus::Ok);
        std::uint64_t value = static_cast<std::uint64_t>(n) * 0x9e3779b97f4a7c15ULL;
        std::memcpy(out.data, &value, sizeof(value));
        for (std::size_t i = sizeof(value); i < out.size; ++i) {
            out.data[i] = static_cast<std::byte>((n + i) & 0xffU);
        }
        CHECK(parent->commit_slot(out) == PipeStatus::Ok);
        Slot in;
        CHECK(child->acquire_read_slot(in) == PipeStatus::Ok);
        std::uint64_t got = 0;
        std::memcpy(&got, in.data, sizeof(got));
        CHECK(got == value);
        expected ^= value;
        received ^= got;
        CHECK(child->release_slot(in) == PipeStatus::Ok);
    }
    CHECK(expected == received);
    parent->request_shutdown();
    return true;
}

bool timeout_and_shutdown() {
    const auto name = make_name("timeout");
    auto parent = ActivationPipe::create(PipeConfig{name, 64, 2, 100});
    auto child = ActivationPipe::open(PipeConfig{name, 64, 2, 100});
    CHECK(parent && child);
    for (int i = 0; i < 2; ++i) {
        Slot out;
        CHECK(parent->acquire_write_slot(out) == PipeStatus::Ok);
        out.data[0] = static_cast<std::byte>(i);
        CHECK(parent->commit_slot(out) == PipeStatus::Ok);
    }
    Slot blocked;
    CHECK(parent->acquire_write_slot(blocked, 5) == PipeStatus::Timeout);
    parent->request_shutdown();
    CHECK(child->acquire_read_slot(blocked, 5) == PipeStatus::Shutdown);
    return true;
}

bool corrupt_header() {
    const auto name = make_name("corrupt");
    auto parent = ActivationPipe::create(PipeConfig{name, 128, 2, 100});
    CHECK(parent);
#ifdef _WIN32
    HANDLE mapping = ::OpenFileMappingA(FILE_MAP_ALL_ACCESS, FALSE, name.c_str());
    CHECK(mapping != nullptr);
    auto* view = static_cast<ControlHeader*>(::MapViewOfFile(mapping, FILE_MAP_ALL_ACCESS, 0, 0, 0));
    CHECK(view != nullptr);
    view->magic ^= 1U;
    ::UnmapViewOfFile(view);
    ::CloseHandle(mapping);
#else
    int fd = ::shm_open(name.c_str(), O_RDWR, 0600);
    CHECK(fd >= 0);
    void* view = ::mmap(nullptr, sizeof(ControlHeader), PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
    CHECK(view != MAP_FAILED);
    static_cast<ControlHeader*>(view)->magic ^= 1U;
    ::msync(view, sizeof(ControlHeader), MS_SYNC);
    ::munmap(view, sizeof(ControlHeader));
    ::close(fd);
#endif
    PipeStatus status = PipeStatus::Ok;
    auto rejected = ActivationPipe::open(PipeConfig{name, 128, 2, 100}, &status);
    CHECK(!rejected && status == PipeStatus::CorruptHeader);
    return true;
}

bool abi_layout() {
    CHECK(sizeof(ControlHeader) == 448);
    CHECK(alignof(ControlHeader) == 64);
    CHECK(offsetof(ControlHeader, send_seq) % 64 == 0);
    CHECK(offsetof(ControlHeader, ack_seq) % 64 == 0);
    CHECK(offsetof(ControlHeader, parent_heartbeat_ns) % 64 == 0);
    CHECK(offsetof(ControlHeader, child_heartbeat_ns) % 64 == 0);
    CHECK(std::atomic<std::uint64_t>::is_always_lock_free);
    const auto name = make_name("abi");
    auto p = ActivationPipe::create(PipeConfig{name, 80, 2, 100});
    CHECK(p && p->valid());
    CHECK(p->slot_bytes() == 80 && p->num_slots() == 2);
    return true;
}

#ifndef _WIN32
bool peer_death(const char* executable) {
    (void)executable;
    const auto name = make_name("peerdeath");
    int report[2] = {-1, -1};
    CHECK(::pipe(report) == 0);
    pid_t server = ::fork();
    CHECK(server >= 0);
    if (server == 0) {
        ::close(report[0]);
        PipeConfig config{name, 128, 2, 100};
        auto parent = ActivationPipe::create(config);
        if (!parent) {
            _exit(10);
        }
        pid_t worker = ::fork();
        if (worker == 0) {
            auto child = ActivationPipe::open(config);
            if (!child) {
                _exit(11);
            }
            Slot slot;
            for (;;) {
                const PipeStatus result = child->acquire_read_slot(slot);
                if (result == PipeStatus::PeerDead) {
                    const char done = 'D';
                    const auto written = ::write(report[1], &done, 1);
                    (void)written;
                    _exit(0);
                }
                if (result == PipeStatus::Shutdown) {
                    const char done = 'S';
                    const auto written = ::write(report[1], &done, 1);
                    (void)written;
                    _exit(12);
                }
            }
        }
        if (worker < 0) {
            _exit(13);
        }
        const auto written = ::write(report[1], &worker, sizeof(worker));
        (void)written;
        for (;;) {
            ::pause();
        }
    }
    ::close(report[1]);
    pid_t worker = -1;
    const ssize_t got = ::read(report[0], &worker, sizeof(worker));
    CHECK(got == static_cast<ssize_t>(sizeof(worker)) && worker > 0);
    const auto start = std::chrono::steady_clock::now();
    CHECK(::kill(server, SIGKILL) == 0);
    int server_status = 0;
    CHECK(::waitpid(server, &server_status, 0) == server);
    char result = 0;
    const ssize_t result_bytes = ::read(report[0], &result, 1);
    ::close(report[0]);
    CHECK(result_bytes == 1 && result == 'D');
    CHECK(std::chrono::steady_clock::now() - start < std::chrono::milliseconds(500));
    return true;
}
#else
bool write_pipe_bytes(HANDLE pipe, const void* data, DWORD size) {
    DWORD written = 0;
    return ::WriteFile(pipe, data, size, &written, nullptr) != FALSE && written == size;
}

int run_win_worker(const char* name, HANDLE report) {
    PipeConfig config{name, 128, 2, 100};
    auto child = ActivationPipe::open(config);
    if (!child) {
        return 11;
    }
    const DWORD self_pid = ::GetCurrentProcessId();
    if (!write_pipe_bytes(report, &self_pid, sizeof(self_pid))) {
        return 15;
    }
    Slot slot;
    for (;;) {
        const PipeStatus result = child->acquire_read_slot(slot);
        if (result == PipeStatus::PeerDead) {
            const char done = 'D';
            (void)write_pipe_bytes(report, &done, 1);
            return 0;
        }
        if (result == PipeStatus::Shutdown) {
            const char done = 'S';
            (void)write_pipe_bytes(report, &done, 1);
            return 12;
        }
    }
}

int run_win_server(const char* executable, const char* name, HANDLE report) {
    PipeConfig config{name, 128, 2, 100};
    auto parent = ActivationPipe::create(config);
    if (!parent) {
        return 10;
    }
    const std::string handle_text = std::to_string(
        static_cast<unsigned long long>(reinterpret_cast<std::uintptr_t>(report)));
    std::string command = "\"" + std::string(executable) + "\" --win-worker " +
                          std::string(name) + " " + handle_text;
    STARTUPINFOA startup{};
    startup.cb = sizeof(startup);
    PROCESS_INFORMATION process{};
    if (!::CreateProcessA(nullptr, command.data(), nullptr, nullptr, TRUE, 0, nullptr, nullptr,
                          &startup, &process)) {
        return 13;
    }
    ::CloseHandle(process.hThread);
    (void)::WaitForSingleObject(process.hProcess, INFINITE);
    ::CloseHandle(process.hProcess);
    return 0;
}

bool peer_death(const char* executable) {
    const auto name = make_name("peerdeath");
    SECURITY_ATTRIBUTES attributes{};
    attributes.nLength = sizeof(attributes);
    attributes.bInheritHandle = TRUE;
    HANDLE report_read = nullptr;
    HANDLE report_write = nullptr;
    CHECK(::CreatePipe(&report_read, &report_write, &attributes, 0) != FALSE);
    CHECK(::SetHandleInformation(report_read, HANDLE_FLAG_INHERIT, 0) != FALSE);
    const std::string handle_text = std::to_string(
        static_cast<unsigned long long>(reinterpret_cast<std::uintptr_t>(report_write)));
    std::string command = "\"" + std::string(executable) + "\" --win-server " +
                          name + " " + handle_text;
    STARTUPINFOA startup{};
    startup.cb = sizeof(startup);
    PROCESS_INFORMATION server{};
    CHECK(::CreateProcessA(nullptr, command.data(), nullptr, nullptr, TRUE, 0, nullptr, nullptr,
                           &startup, &server) != FALSE);
    ::CloseHandle(server.hThread);
    ::CloseHandle(report_write);
    DWORD worker_pid = 0;
    DWORD read = 0;
    CHECK(::ReadFile(report_read, &worker_pid, sizeof(worker_pid), &read, nullptr) != FALSE &&
          read == sizeof(worker_pid) && worker_pid != 0);
    const auto start = std::chrono::steady_clock::now();
    CHECK(::TerminateProcess(server.hProcess, 9) != FALSE);
    CHECK(::WaitForSingleObject(server.hProcess, 1000) == WAIT_OBJECT_0);
    ::CloseHandle(server.hProcess);

    HANDLE worker = nullptr;
    for (;;) {
        worker = ::OpenProcess(SYNCHRONIZE, FALSE, worker_pid);
        if (worker != nullptr ||
            std::chrono::steady_clock::now() - start >= std::chrono::milliseconds(500)) {
            break;
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(2));
    }
    if (worker != nullptr) {
        CHECK(::WaitForSingleObject(worker, 500) == WAIT_OBJECT_0);
        ::CloseHandle(worker);
    }
    char result = 0;
    bool got_result = false;
    for (;;) {
        DWORD available = 0;
        if (::PeekNamedPipe(report_read, nullptr, 0, nullptr, &available, nullptr) == FALSE) {
            break;
        }
        if (available != 0) {
            CHECK(::ReadFile(report_read, &result, 1, &read, nullptr) != FALSE && read == 1);
            got_result = true;
            break;
        }
        CHECK(std::chrono::steady_clock::now() - start < std::chrono::milliseconds(500));
        std::this_thread::sleep_for(std::chrono::milliseconds(2));
    }
    ::CloseHandle(report_read);
    CHECK(got_result && result == 'D');
    CHECK(std::chrono::steady_clock::now() - start < std::chrono::milliseconds(500));
    return true;
}
#endif

bool run_named(const std::string& name, const char* executable) {
    if (name == "abi_layout") return abi_layout();
    if (name == "roundtrip_m1") return roundtrip(1U * 5120U * 2U);
    if (name == "roundtrip_m4") return roundtrip(4U * 5120U * 2U);
    if (name == "roundtrip_m5") return roundtrip(5U * 5120U * 2U);
    if (name == "roundtrip_m8") return roundtrip(8U * 5120U * 2U);
    if (name == "checksum_stress") return checksum_stress();
    if (name == "corrupt_header") return corrupt_header();
    if (name == "timeout_and_shutdown") return timeout_and_shutdown();
    if (name == "peer_death") return peer_death(executable);
    std::cerr << "unknown test: " << name << '\n';
    return false;
}

} // namespace

int main(int argc, char** argv) {
#ifdef _WIN32
    if (argc == 4 && std::strcmp(argv[1], "--win-worker") == 0) {
        const auto value = std::strtoull(argv[3], nullptr, 10);
        return run_win_worker(argv[2], reinterpret_cast<HANDLE>(static_cast<std::uintptr_t>(value)));
    }
    if (argc == 4 && std::strcmp(argv[1], "--win-server") == 0) {
        const auto value = std::strtoull(argv[3], nullptr, 10);
        return run_win_server(argv[0], argv[2],
                              reinterpret_cast<HANDLE>(static_cast<std::uintptr_t>(value)));
    }
#endif
    if (argc != 2) {
        std::cerr << "usage: test_shm_pipe <test-name>\n";
        return 2;
    }
    try {
        const bool passed = run_named(argv[1], argv[0]);
        std::cout << argv[1] << (passed ? " PASS\n" : " FAIL\n");
        return passed ? 0 : 1;
    } catch (const std::exception& error) {
        std::cerr << "exception: " << error.what() << '\n';
        return 1;
    }
}
