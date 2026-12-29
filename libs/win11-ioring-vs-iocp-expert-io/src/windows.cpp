#include "state.hpp"
#include "ioring_api.hpp"

#include <algorithm>
#include <bit>
#include <stdexcept>
#include <system_error>

namespace expert_io::detail {
namespace {

struct NativeHandle {
    HANDLE value{};
    ~NativeHandle() {
        if (value && value != INVALID_HANDLE_VALUE) CloseHandle(value);
    }
};

[[noreturn]] void fail(const char* operation) {
    const auto error = GetLastError();
    throw std::system_error(static_cast<int>(error), std::system_category(), operation);
}

constexpr ring::FileRef registered_file{ring::registered, {0}};
constexpr UINT_PTR cancel_base = max_chunks + 1;

void complete(Chunk& chunk, ULONG_PTR bytes, std::uint32_t error, bool cancelled) noexcept {
    chunk.error = error;
    if (cancelled) chunk.status = Status::cancelled;
    else if (error) chunk.status = Status::error;
    else if (bytes != chunk.length) chunk.status = Status::short_read;
}

class WindowsReader final : public State {
    NativeHandle file;
    NativeHandle port;
    std::array<OVERLAPPED, max_chunks> requests{};
    std::array<OVERLAPPED_ENTRY, max_chunks> packets{};
    ring::Api api{};
    ring::Handle handle{};
    std::array<ring::Buffer, max_depth> registrations{};
    std::uint32_t pending{};
    HRESULT submission_error{S_OK};

    void close_ring() noexcept {
        if (handle) {
            api.close(handle);
            handle = nullptr;
        }
    }

    HRESULT register_one(HRESULT built) noexcept {
        if (FAILED(built)) return built;
        UINT32 submitted{};
        HRESULT result = api.submit(handle, 1, INFINITE, &submitted);
        if (FAILED(result)) return result;
        ring::Completion completion{};
        result = api.pop(handle, &completion);
        if (result != S_OK) return FAILED(result) ? result : E_UNEXPECTED;
        return completion.result;
    }

    HRESULT open_ring() noexcept {
        if (!api.load()) return HRESULT_FROM_WIN32(ERROR_PROC_NOT_FOUND);
        ring::Capabilities caps{};
        HRESULT result = api.query(&caps);
        if (FAILED(result)) return result;
        // Leave room for a cancellation SQE and CQE per outstanding read.
        const UINT32 sq = std::bit_ceil(std::max(8u, 2u * options.queue_depth * options.split_chunks));
        const UINT32 cq = 2 * sq;
        if (caps.max_version < ring::version || caps.max_submission < sq || caps.max_completion < cq)
            return HRESULT_FROM_WIN32(ERROR_NOT_SUPPORTED);
        result = api.create(ring::version, {}, sq, cq, &handle);
        if (FAILED(result)) return result;

        result = register_one(api.register_files(handle, 1, &file.value, 0));
        if (FAILED(result)) return result;
        for (std::uint32_t i = 0; i < options.queue_depth; ++i)
            registrations[i] = {buffer(i), options.max_read_bytes};
        return register_one(api.register_buffers(handle, options.queue_depth, registrations.data(), 0));
    }

    void start_port() noexcept {
        for (std::uint32_t i = 0; i < chunk_count; ++i) {
            auto& chunk = chunks[i];
            auto& op = requests[i];
            op = {};
            op.Offset = static_cast<DWORD>(chunk.offset);
            op.OffsetHigh = static_cast<DWORD>(chunk.offset >> 32);
            ++calls;
            if (!ReadFile(file.value, destination(chunk), chunk.length, nullptr, &op)) {
                const auto error = GetLastError();
                if (error != ERROR_IO_PENDING) {
                    complete(chunk, 0, error, false);
                    continue;
                }
            }
            // Synchronous successes also generate packets on this port.
            ++pending;
        }
    }

    void drain_port() noexcept {
        while (pending) {
            ULONG count{};
            ++calls;
            if (!GetQueuedCompletionStatusEx(port.value, packets.data(), pending, &count, INFINITE, FALSE)) {
                // This private port stays open through drain. Never release a live OVERLAPPED.
                Sleep(1);
                continue;
            }
            for (ULONG j = 0; j < count; ++j) {
                const auto& packet = packets[j];
                auto* op = packet.lpOverlapped;
                auto& chunk = chunks[static_cast<std::size_t>(op - requests.data())];
                DWORD bytes = packet.dwNumberOfBytesTransferred;
                DWORD error = 0;
                if (op->Internal != 0 && !GetOverlappedResult(file.value, op, &bytes, FALSE))
                    error = GetLastError();
                complete(chunk, bytes, error, error == ERROR_OPERATION_ABORTED);
                --pending;
            }
        }
    }

    // Entries left on a failed submission must never be sent with the next batch.
    UINT32 send(UINT32 built) noexcept {
        if (built == 0) return 0;
        UINT32 submitted{};
        ++calls;
        const HRESULT result = api.submit(handle, 0, 0, &submitted);
        if (FAILED(result) || submitted != built)
            submission_error = FAILED(result) ? result : E_UNEXPECTED;
        pending += submitted;
        return submitted;
    }

    void start_ring() noexcept {
        std::array<UINT32, max_chunks> indices;
        UINT32 built = 0;
        for (UINT32 i = 0; i < chunk_count; ++i) {
            auto& chunk = chunks[i];
            const ring::BufferRef ref{ring::registered, {{chunk.slot, chunk.displacement}}};
            const auto result = api.read(handle, registered_file, ref, chunk.length,
                                         chunk.offset, i + 1, 0);
            if (FAILED(result)) complete(chunk, 0, static_cast<UINT32>(result), false);
            else indices[built++] = i;
        }
        for (UINT32 j = send(built); j < built; ++j)
            complete(chunks[indices[j]], 0, static_cast<UINT32>(submission_error), false);
    }

    void drain_ring() noexcept {
        while (pending) {
            ring::Completion completion{};
            const HRESULT popped = api.pop(handle, &completion);
            if (popped != S_OK) {
                if (FAILED(submission_error)) {
                    // Poll only for operations already accepted by the kernel.
                    Sleep(1);
                } else {
                    UINT32 submitted{};
                    ++calls;
                    const auto result = api.submit(handle, 1, INFINITE, &submitted);
                    if (FAILED(result)) submission_error = result;
                }
                continue;
            }
            --pending;
            // Cancel commands have their own completions. A read can win the race.
            if (completion.tag >= cancel_base) continue;
            auto& chunk = chunks[completion.tag - 1];
            const auto hr = completion.result;
            complete(chunk, completion.bytes, FAILED(hr) ? static_cast<UINT32>(hr) : 0,
                     hr == HRESULT_FROM_WIN32(ERROR_OPERATION_ABORTED)
                     || hr == HRESULT_FROM_WIN32(ERROR_CANCELLED)
                     || static_cast<UINT32>(hr) == 0xd0000120u); // HRESULT_FROM_NT(STATUS_CANCELLED)
        }
        if (FAILED(submission_error)) {
            close_ring();
            port.value = CreateIoCompletionPort(file.value, nullptr, 0, 1);
            if (port.value) {
                actual = Backend::iocp;
                fallback_error = static_cast<UINT32>(submission_error);
            }
        }
    }

    void start() noexcept override {
        if (actual == Backend::iocp) start_port();
        else if (handle) start_ring();
        else {
            for (UINT32 i = 0; i < chunk_count; ++i)
                complete(chunks[i], 0, static_cast<UINT32>(submission_error), false);
        }
    }

    void cancel() noexcept override {
        if (!pending) return;
        if (actual == Backend::iocp) {
            ++calls;
            CancelIoEx(file.value, nullptr);
        } else if (SUCCEEDED(submission_error)) {
            UINT32 built = 0;
            for (UINT32 i = 0; i < chunk_count; ++i) {
                if (chunks[i].status == Status::complete &&
                    SUCCEEDED(api.cancel(handle, registered_file, i + 1, cancel_base + i)))
                    ++built;
            }
            send(built);
        }
    }

    void drain() noexcept override {
        if (actual == Backend::iocp) drain_port();
        else if (handle) drain_ring();
    }

public:
    WindowsReader(const std::filesystem::path& path, Options config) : State(config) {
        if (config.backend != Backend::io_ring && config.backend != Backend::iocp)
            throw std::invalid_argument("expected a Windows backend");
        file.value = CreateFileW(path.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING,
                                 FILE_FLAG_NO_BUFFERING | FILE_FLAG_OVERLAPPED, nullptr);
        if (file.value == INVALID_HANDLE_VALUE) fail("CreateFileW");
        LARGE_INTEGER size{};
        if (!GetFileSizeEx(file.value, &size)) fail("GetFileSizeEx");
        file_size = static_cast<std::uint64_t>(size.QuadPart);
        if (config.backend == Backend::io_ring) {
            const auto result = open_ring();
            if (SUCCEEDED(result)) return;
            close_ring();
            fallback_error = static_cast<std::uint32_t>(result);
            actual = Backend::iocp;
        }
        port.value = CreateIoCompletionPort(file.value, nullptr, 0, 1);
        if (!port.value) fail("CreateIoCompletionPort");
    }

    ~WindowsReader() override { close_ring(); }
};

} // namespace

std::unique_ptr<State> open_reader(const std::filesystem::path& path, Options options) {
    return std::make_unique<WindowsReader>(path, options);
}

} // namespace expert_io::detail
