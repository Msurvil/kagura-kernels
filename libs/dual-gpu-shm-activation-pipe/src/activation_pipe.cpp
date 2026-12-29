#include "dual_gpu_shm_activation_pipe.hpp"

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cstring>
#include <limits>
#include <new>
#include <thread>
#include <utility>

#ifdef _WIN32
#  ifndef NOMINMAX
#    define NOMINMAX
#  endif
#  include <windows.h>
#else
#  include <fcntl.h>
#  include <signal.h>
#  include <sys/mman.h>
#  include <sys/stat.h>
#  include <sys/types.h>
#  include <unistd.h>
#endif

#if defined(__i386__) || defined(__x86_64__) || defined(_M_IX86) || defined(_M_X64)
#  include <immintrin.h>
#endif

namespace dual_gpu_shm {
namespace {

constexpr std::uint32_t kVersion = 1;
constexpr std::size_t kCacheLine = 64;
constexpr std::size_t kMinSlots = 2;
constexpr std::size_t kMaxSlots = 64;
constexpr std::size_t kMaxSlotBytes = 1U << 30;
constexpr std::uint32_t kDefaultHeartbeatMs = 250;

std::uint64_t monotonic_ns() noexcept {
    const auto now = std::chrono::steady_clock::now().time_since_epoch();
    return static_cast<std::uint64_t>(
        std::chrono::duration_cast<std::chrono::nanoseconds>(now).count());
}

std::uint64_t process_id() noexcept {
#ifdef _WIN32
    return static_cast<std::uint64_t>(::GetCurrentProcessId());
#else
    return static_cast<std::uint64_t>(::getpid());
#endif
}

void cpu_pause() noexcept {
#if defined(__i386__) || defined(__x86_64__)
    _mm_pause();
#elif defined(_M_IX86) || defined(_M_X64)
    _mm_pause();
#else
    std::this_thread::yield();
#endif
}

bool checked_layout(std::size_t slot_bytes, std::uint32_t num_slots,
                    std::size_t& total) noexcept {
    if (slot_bytes == 0 || slot_bytes > kMaxSlotBytes ||
        num_slots < kMinSlots || num_slots > kMaxSlots) {
        return false;
    }
    const std::size_t header = sizeof(ControlHeader);
    if (slot_bytes > (std::numeric_limits<std::size_t>::max() - header) /
                          static_cast<std::size_t>(num_slots)) {
        return false;
    }
    const std::size_t raw_channel = header + slot_bytes * num_slots;
    if (raw_channel > std::numeric_limits<std::size_t>::max() - (kCacheLine - 1)) {
        return false;
    }
    const std::size_t channel = (raw_channel + (kCacheLine - 1)) & ~(kCacheLine - 1);
    if (channel > std::numeric_limits<std::size_t>::max() / 2) {
        return false;
    }
    total = channel * 2;
    return true;
}

std::size_t channel_region_size(std::size_t slot_bytes, std::uint32_t num_slots) noexcept {
    const std::size_t raw = sizeof(ControlHeader) + slot_bytes * num_slots;
    return (raw + (kCacheLine - 1)) & ~(kCacheLine - 1);
}

bool valid_header(const ControlHeader* h) noexcept {
    return h != nullptr && h->magic == kMagic && h->version == kVersion &&
           h->header_bytes == sizeof(ControlHeader) && h->parent_pid != 0 &&
           h->slot_bytes > 0 && h->slot_bytes <= kMaxSlotBytes &&
           h->num_slots >= kMinSlots && h->num_slots <= kMaxSlots;
}

void initialize_header(ControlHeader* h, std::uint64_t parent_pid,
                       std::size_t slot_bytes, std::uint32_t num_slots) noexcept {
    ::new (static_cast<void*>(h)) ControlHeader{};
    h->magic = kMagic;
    h->version = kVersion;
    h->header_bytes = static_cast<std::uint32_t>(sizeof(ControlHeader));
    h->parent_pid = parent_pid;
    h->slot_bytes = static_cast<std::uint64_t>(slot_bytes);
    h->num_slots = num_slots;
    h->reserved = 0;
    std::memset(h->reserved_prefix, 0, sizeof(h->reserved_prefix));
    h->send_seq.store(0, std::memory_order_relaxed);
    h->ack_seq.store(0, std::memory_order_relaxed);
    const auto heartbeat = monotonic_ns();
    h->parent_heartbeat_ns.store(heartbeat, std::memory_order_relaxed);
    h->child_heartbeat_ns.store(0, std::memory_order_relaxed);
    h->shutdown_flag.store(0, std::memory_order_relaxed);
    h->error_code.store(0, std::memory_order_relaxed);
}

} // namespace

struct ActivationPipe::Impl {
    void* mapping = nullptr;
    std::size_t mapping_size = 0;
    bool owner = false;
    bool anonymous = false;
    std::atomic<bool> cleaned_up{false};
    std::atomic<bool> stop_heartbeat{false};
    std::thread heartbeat_thread;
    std::uint32_t heartbeat_timeout_ms = kDefaultHeartbeatMs;
    std::size_t slot_bytes = 0;
    std::uint32_t num_slots = 0;
    std::string name;
    ControlHeader* first = nullptr;
    ControlHeader* second = nullptr;
    ControlHeader* write_control = nullptr;
    ControlHeader* read_control = nullptr;
    std::byte* write_slots = nullptr;
    std::byte* read_slots = nullptr;
    bool write_borrowed = false;
    bool read_borrowed = false;
    std::uint64_t write_pending = 0;
    std::uint64_t read_pending = 0;
#ifdef _WIN32
    HANDLE mapping_handle = nullptr;
#else
    int fd = -1;
#endif

    ~Impl() {
        stop_heartbeat.store(true, std::memory_order_release);
        if (heartbeat_thread.joinable()) {
            heartbeat_thread.join();
        }
    }
};

namespace {

void set_status(PipeStatus* out, PipeStatus status) noexcept {
    if (out != nullptr) {
        *out = status;
    }
}

#ifdef _WIN32
std::string normalized_name(std::string name) {
    if (name.empty()) {
        return name;
    }
    return name;
}
#else
std::string normalized_name(std::string name) {
    if (!name.empty() && name.front() != '/') {
        name.insert(name.begin(), '/');
    }
    return name;
}
#endif

void close_mapping(ActivationPipe::Impl& p) noexcept {
#ifdef _WIN32
    if (p.mapping != nullptr) {
        ::UnmapViewOfFile(p.mapping);
        p.mapping = nullptr;
    }
    if (p.mapping_handle != nullptr) {
        ::CloseHandle(p.mapping_handle);
        p.mapping_handle = nullptr;
    }
#else
    if (p.mapping != nullptr && p.mapping_size != 0) {
        ::munmap(p.mapping, p.mapping_size);
        p.mapping = nullptr;
    }
    if (p.fd >= 0) {
        ::close(p.fd);
        p.fd = -1;
    }
#endif
}

void remove_named_mapping(ActivationPipe::Impl& p) noexcept {
    if (p.name.empty() || p.anonymous || p.cleaned_up.load(std::memory_order_acquire)) {
        return;
    }
#ifdef _WIN32
    // A named file mapping is removed automatically after its final handle closes.
#else
    (void)::shm_unlink(p.name.c_str());
#endif
    p.cleaned_up.store(true, std::memory_order_release);
}

std::unique_ptr<ActivationPipe> fail_create(PipeStatus* status, PipeStatus why) {
    set_status(status, why);
    return nullptr;
}

bool peer_parent_alive(std::uint64_t parent_pid) noexcept {
#ifdef _WIN32
    if (parent_pid > std::numeric_limits<DWORD>::max()) {
        return false;
    }
    HANDLE parent = ::OpenProcess(SYNCHRONIZE, FALSE, static_cast<DWORD>(parent_pid));
    if (parent == nullptr) {
        return false;
    }
    const DWORD result = ::WaitForSingleObject(parent, 0);
    ::CloseHandle(parent);
    return result == WAIT_TIMEOUT;
#else
    if (static_cast<std::uint64_t>(::getpid()) == parent_pid) {
        return true;
    }
    if (::getppid() != static_cast<pid_t>(parent_pid)) {
        return false;
    }
    if (::kill(static_cast<pid_t>(parent_pid), 0) == 0) {
        return true;
    }
    return errno == EPERM;
#endif
}

std::uint32_t effective_timeout(const ActivationPipe::Impl& p,
                                std::uint32_t requested) noexcept {
    std::uint32_t value = requested == 0 ? p.heartbeat_timeout_ms : requested;
    return std::min<std::uint32_t>(value, 500);
}

void start_heartbeat_monitor(ActivationPipe::Impl& p, bool is_parent) {
    p.stop_heartbeat.store(false, std::memory_order_release);
    p.heartbeat_thread = std::thread([&p, is_parent] {
        const auto interval = std::chrono::milliseconds(
            std::max<std::uint32_t>(1, std::min<std::uint32_t>(p.heartbeat_timeout_ms / 4, 50)));
        while (!p.stop_heartbeat.load(std::memory_order_acquire)) {
            const auto now = monotonic_ns();
            if (is_parent) {
                p.first->parent_heartbeat_ns.store(now, std::memory_order_release);
                p.second->parent_heartbeat_ns.store(now, std::memory_order_release);
            } else {
                if (!peer_parent_alive(p.first->parent_pid)) {
                    p.first->error_code.store(static_cast<std::int32_t>(PipeStatus::PeerDead),
                                              std::memory_order_release);
                    p.second->error_code.store(static_cast<std::int32_t>(PipeStatus::PeerDead),
                                               std::memory_order_release);
                    p.first->shutdown_flag.store(1, std::memory_order_release);
                    p.second->shutdown_flag.store(1, std::memory_order_release);
#ifndef _WIN32
                    if (!p.name.empty() &&
                        !p.cleaned_up.load(std::memory_order_acquire)) {
                        (void)::shm_unlink(p.name.c_str());
                        p.cleaned_up.store(true, std::memory_order_release);
                    }
#endif
                    break;
                }
                p.first->child_heartbeat_ns.store(now, std::memory_order_release);
                p.second->child_heartbeat_ns.store(now, std::memory_order_release);
            }
            std::this_thread::sleep_for(interval);
        }
    });
}

} // namespace

const char* status_string(PipeStatus status) noexcept {
    switch (status) {
    case PipeStatus::Ok: return "ok";
    case PipeStatus::Empty: return "empty";
    case PipeStatus::Full: return "full";
    case PipeStatus::Timeout: return "timeout";
    case PipeStatus::PeerDead: return "peer dead";
    case PipeStatus::Shutdown: return "shutdown";
    case PipeStatus::CorruptHeader: return "corrupt header";
    case PipeStatus::InvalidArgument: return "invalid argument";
    case PipeStatus::AlreadyBorrowed: return "already borrowed";
    case PipeStatus::NotBorrowed: return "not borrowed";
    case PipeStatus::MappingFailed: return "mapping failed";
    case PipeStatus::NameInUse: return "name in use";
    case PipeStatus::IoError: return "I/O error";
    }
    return "unknown";
}

ActivationPipe::ActivationPipe() noexcept = default;

ActivationPipe::ActivationPipe(std::unique_ptr<Impl> impl) noexcept
    : impl_(std::move(impl)) {}

ActivationPipe::~ActivationPipe() { reset(); }

ActivationPipe::ActivationPipe(ActivationPipe&& other) noexcept
    : impl_(std::move(other.impl_)), is_parent_(other.is_parent_),
      mapping_(other.mapping_), mapping_size_(other.mapping_size_),
      slot_bytes_(other.slot_bytes_), num_slots_(other.num_slots_),
      name_(std::move(other.name_)) {
    other.is_parent_ = false;
    other.mapping_ = nullptr;
    other.mapping_size_ = 0;
    other.slot_bytes_ = 0;
    other.num_slots_ = 0;
}

ActivationPipe& ActivationPipe::operator=(ActivationPipe&& other) noexcept {
    if (this != &other) {
        reset();
        impl_ = std::move(other.impl_);
        is_parent_ = other.is_parent_;
        mapping_ = other.mapping_;
        mapping_size_ = other.mapping_size_;
        slot_bytes_ = other.slot_bytes_;
        num_slots_ = other.num_slots_;
        name_ = std::move(other.name_);
        other.is_parent_ = false;
        other.mapping_ = nullptr;
        other.mapping_size_ = 0;
        other.slot_bytes_ = 0;
        other.num_slots_ = 0;
    }
    return *this;
}

std::unique_ptr<ActivationPipe> ActivationPipe::create(const PipeConfig& config,
                                                        PipeStatus* status) {
    set_status(status, PipeStatus::Ok);
    std::size_t total_size = 0;
    if (!checked_layout(config.slot_bytes, config.num_slots, total_size)) {
        return fail_create(status, PipeStatus::InvalidArgument);
    }
    auto impl = std::make_unique<Impl>();
    impl->owner = true;
    impl->anonymous = config.name.empty();
    impl->name = normalized_name(config.name);
    impl->slot_bytes = config.slot_bytes;
    impl->num_slots = config.num_slots;
    impl->heartbeat_timeout_ms = std::min<std::uint32_t>(
        config.heartbeat_timeout_ms == 0 ? kDefaultHeartbeatMs : config.heartbeat_timeout_ms, 500);
    impl->mapping_size = total_size;

#ifdef _WIN32
    if (impl->anonymous) {
        impl->mapping_handle = ::CreateFileMappingA(INVALID_HANDLE_VALUE, nullptr, PAGE_READWRITE,
                                                     static_cast<DWORD>(total_size >> 32),
                                                     static_cast<DWORD>(total_size & 0xffffffffU),
                                                     nullptr);
    } else {
        impl->mapping_handle = ::CreateFileMappingA(INVALID_HANDLE_VALUE, nullptr, PAGE_READWRITE,
                                                     static_cast<DWORD>(total_size >> 32),
                                                     static_cast<DWORD>(total_size & 0xffffffffU),
                                                     impl->name.c_str());
    }
    if (impl->mapping_handle == nullptr) {
        return fail_create(status, PipeStatus::MappingFailed);
    }
    if (!impl->anonymous && ::GetLastError() == ERROR_ALREADY_EXISTS) {
        close_mapping(*impl);
        return fail_create(status, PipeStatus::NameInUse);
    }
    impl->mapping = ::MapViewOfFile(impl->mapping_handle, FILE_MAP_ALL_ACCESS, 0, 0, 0);
    if (impl->mapping == nullptr) {
        close_mapping(*impl);
        return fail_create(status, PipeStatus::MappingFailed);
    }
#else
    if (impl->anonymous) {
        impl->mapping = ::mmap(nullptr, total_size, PROT_READ | PROT_WRITE,
                               MAP_SHARED | MAP_ANONYMOUS, -1, 0);
        if (impl->mapping == MAP_FAILED) {
            impl->mapping = nullptr;
            return fail_create(status, PipeStatus::MappingFailed);
        }
    } else {
        impl->fd = ::shm_open(impl->name.c_str(), O_CREAT | O_EXCL | O_RDWR, 0600);
        if (impl->fd < 0) {
            return fail_create(status, errno == EEXIST ? PipeStatus::NameInUse
                                                       : PipeStatus::MappingFailed);
        }
        if (::ftruncate(impl->fd, static_cast<off_t>(total_size)) != 0) {
            close_mapping(*impl);
            (void)::shm_unlink(impl->name.c_str());
            return fail_create(status, PipeStatus::MappingFailed);
        }
        impl->mapping = ::mmap(nullptr, total_size, PROT_READ | PROT_WRITE, MAP_SHARED,
                               impl->fd, 0);
        if (impl->mapping == MAP_FAILED) {
            impl->mapping = nullptr;
            close_mapping(*impl);
            (void)::shm_unlink(impl->name.c_str());
            return fail_create(status, PipeStatus::MappingFailed);
        }
    }
#endif

    auto* base = static_cast<std::byte*>(impl->mapping);
#ifndef _WIN32
    if (impl->mapping_size < sizeof(ControlHeader)) {
        close_mapping(*impl);
        return fail_create(status, PipeStatus::CorruptHeader);
    }
#endif
    impl->first = reinterpret_cast<ControlHeader*>(base);
    const std::size_t channel_size = channel_region_size(config.slot_bytes, config.num_slots);
    impl->second = reinterpret_cast<ControlHeader*>(base + channel_size);
    initialize_header(impl->first, process_id(), config.slot_bytes, config.num_slots);
    initialize_header(impl->second, process_id(), config.slot_bytes, config.num_slots);
    impl->write_control = impl->first;
    impl->read_control = impl->second;
    impl->write_slots = base + sizeof(ControlHeader);
    impl->read_slots = base + channel_size + sizeof(ControlHeader);
    start_heartbeat_monitor(*impl, true);
    auto pipe = std::unique_ptr<ActivationPipe>(new ActivationPipe(std::move(impl)));
    pipe->is_parent_ = true;
    pipe->mapping_ = pipe->impl_->mapping;
    pipe->mapping_size_ = pipe->impl_->mapping_size;
    pipe->slot_bytes_ = pipe->impl_->slot_bytes;
    pipe->num_slots_ = pipe->impl_->num_slots;
    pipe->name_ = pipe->impl_->name;
    return pipe;
}

std::unique_ptr<ActivationPipe> ActivationPipe::open(const PipeConfig& config,
                                                      PipeStatus* status) {
    set_status(status, PipeStatus::Ok);
    if (config.name.empty()) {
        return fail_create(status, PipeStatus::InvalidArgument);
    }
    auto impl = std::make_unique<Impl>();
    impl->name = normalized_name(config.name);
    impl->owner = false;
    impl->anonymous = false;
#ifdef _WIN32
    impl->mapping_handle = ::OpenFileMappingA(FILE_MAP_ALL_ACCESS, FALSE, impl->name.c_str());
    if (impl->mapping_handle == nullptr) {
        return fail_create(status, PipeStatus::MappingFailed);
    }
    impl->mapping = ::MapViewOfFile(impl->mapping_handle, FILE_MAP_ALL_ACCESS, 0, 0, 0);
    if (impl->mapping == nullptr) {
        close_mapping(*impl);
        return fail_create(status, PipeStatus::MappingFailed);
    }
    // A Windows view mapped with size zero spans the mapping object. The ABI header
    // supplies the exact region size after validation.
    impl->mapping_size = 0;
#else
    impl->fd = ::shm_open(impl->name.c_str(), O_RDWR, 0600);
    if (impl->fd < 0) {
        return fail_create(status, PipeStatus::MappingFailed);
    }
    struct stat st {};
    if (::fstat(impl->fd, &st) != 0 || st.st_size <= 0) {
        close_mapping(*impl);
        return fail_create(status, PipeStatus::MappingFailed);
    }
    impl->mapping_size = static_cast<std::size_t>(st.st_size);
    impl->mapping = ::mmap(nullptr, impl->mapping_size, PROT_READ | PROT_WRITE, MAP_SHARED,
                           impl->fd, 0);
    if (impl->mapping == MAP_FAILED) {
        impl->mapping = nullptr;
        close_mapping(*impl);
        return fail_create(status, PipeStatus::MappingFailed);
    }
#endif

    auto* base = static_cast<std::byte*>(impl->mapping);
#ifndef _WIN32
    if (impl->mapping_size < sizeof(ControlHeader)) {
        close_mapping(*impl);
        return fail_create(status, PipeStatus::CorruptHeader);
    }
#endif
    impl->first = reinterpret_cast<ControlHeader*>(base);
    if (!valid_header(impl->first)) {
        close_mapping(*impl);
        return fail_create(status, PipeStatus::CorruptHeader);
    }
    const auto slot_bytes = static_cast<std::size_t>(impl->first->slot_bytes);
    const auto num_slots = impl->first->num_slots;
    std::size_t expected_size = 0;
    if (!checked_layout(slot_bytes, num_slots, expected_size) ||
        (config.slot_bytes != 0 && config.slot_bytes != slot_bytes) ||
        (config.num_slots != 0 && config.num_slots != num_slots)) {
        close_mapping(*impl);
        return fail_create(status, PipeStatus::CorruptHeader);
    }
#ifndef _WIN32
    if (impl->mapping_size < expected_size) {
        close_mapping(*impl);
        return fail_create(status, PipeStatus::CorruptHeader);
    }
#endif
    impl->slot_bytes = slot_bytes;
    impl->num_slots = num_slots;
    const std::size_t channel_size = channel_region_size(slot_bytes, num_slots);
    impl->second = reinterpret_cast<ControlHeader*>(base + channel_size);
    if (!valid_header(impl->second) ||
        impl->second->parent_pid != impl->first->parent_pid ||
        impl->second->slot_bytes != impl->first->slot_bytes ||
        impl->second->num_slots != impl->first->num_slots) {
        close_mapping(*impl);
        return fail_create(status, PipeStatus::CorruptHeader);
    }
    impl->write_control = impl->second;
    impl->read_control = impl->first;
    impl->write_slots = base + channel_size + sizeof(ControlHeader);
    impl->read_slots = base + sizeof(ControlHeader);
    impl->heartbeat_timeout_ms = std::min<std::uint32_t>(
        config.heartbeat_timeout_ms == 0 ? kDefaultHeartbeatMs : config.heartbeat_timeout_ms, 500);
    const auto now = monotonic_ns();
    impl->first->child_heartbeat_ns.store(now, std::memory_order_release);
    impl->second->child_heartbeat_ns.store(now, std::memory_order_release);
    start_heartbeat_monitor(*impl, false);
    auto pipe = std::unique_ptr<ActivationPipe>(new ActivationPipe(std::move(impl)));
    pipe->is_parent_ = false;
    pipe->mapping_ = pipe->impl_->mapping;
    pipe->mapping_size_ = pipe->impl_->mapping_size;
    pipe->slot_bytes_ = pipe->impl_->slot_bytes;
    pipe->num_slots_ = pipe->impl_->num_slots;
    pipe->name_ = pipe->impl_->name;
    return pipe;
}

namespace {

PipeStatus check_peer(ActivationPipe::Impl& p, bool is_parent) noexcept {
    const auto now = monotonic_ns();
    if (!is_parent) {
        if (!peer_parent_alive(p.first->parent_pid)) {
            p.first->error_code.store(static_cast<std::int32_t>(PipeStatus::PeerDead),
                                      std::memory_order_release);
            p.second->error_code.store(static_cast<std::int32_t>(PipeStatus::PeerDead),
                                       std::memory_order_release);
            p.first->shutdown_flag.store(1, std::memory_order_release);
            p.second->shutdown_flag.store(1, std::memory_order_release);
#ifndef _WIN32
            if (!p.name.empty() && !p.cleaned_up.load(std::memory_order_acquire)) {
                (void)::shm_unlink(p.name.c_str());
                p.cleaned_up.store(true, std::memory_order_release);
            }
#endif
            return PipeStatus::PeerDead;
        }
    }
    if (p.first->shutdown_flag.load(std::memory_order_acquire) != 0 ||
        p.second->shutdown_flag.load(std::memory_order_acquire) != 0) {
        return PipeStatus::Shutdown;
    }
    if (is_parent) {
        const auto timeout_ns = static_cast<std::uint64_t>(p.heartbeat_timeout_ms) * 1000000ULL;
        const auto child_a = p.first->child_heartbeat_ns.load(std::memory_order_acquire);
        const auto child_b = p.second->child_heartbeat_ns.load(std::memory_order_acquire);
        const bool stale_a = child_a != 0 && now > child_a && now - child_a > timeout_ns;
        const bool stale_b = child_b != 0 && now > child_b && now - child_b > timeout_ns;
        if (stale_a || stale_b) {
            p.first->error_code.store(static_cast<std::int32_t>(PipeStatus::PeerDead),
                                      std::memory_order_release);
            p.second->error_code.store(static_cast<std::int32_t>(PipeStatus::PeerDead),
                                       std::memory_order_release);
            p.first->shutdown_flag.store(1, std::memory_order_release);
            p.second->shutdown_flag.store(1, std::memory_order_release);
            return PipeStatus::PeerDead;
        }
    }
    if (is_parent) {
        p.first->parent_heartbeat_ns.store(now, std::memory_order_release);
        p.second->parent_heartbeat_ns.store(now, std::memory_order_release);
    } else {
        p.first->child_heartbeat_ns.store(now, std::memory_order_release);
        p.second->child_heartbeat_ns.store(now, std::memory_order_release);
    }
    return PipeStatus::Ok;
}

PipeStatus wait_for_slot(ActivationPipe::Impl& p, bool is_parent, bool write,
                         Slot& slot, std::uint32_t requested_timeout) noexcept {
    const std::uint32_t timeout_ms = effective_timeout(p, requested_timeout);
    const auto start = monotonic_ns();
    const auto timeout_ns = static_cast<std::uint64_t>(timeout_ms) * 1000000ULL;
    unsigned spins = 0;
    for (;;) {
        const auto peer_status = check_peer(p, is_parent);
        if (peer_status != PipeStatus::Ok) {
            return peer_status;
        }
        ControlHeader* control = write ? p.write_control : p.read_control;
        const auto send = control->send_seq.load(std::memory_order_acquire);
        const auto ack = control->ack_seq.load(std::memory_order_acquire);
        if (send < ack || send - ack > p.num_slots) {
            control->error_code.store(static_cast<std::int32_t>(PipeStatus::CorruptHeader),
                                      std::memory_order_release);
            return PipeStatus::CorruptHeader;
        }
        const bool available = write ? (send - ack < p.num_slots) : (ack < send);
        if (available) {
            const auto sequence = write ? send : ack;
            auto* slots = write ? p.write_slots : p.read_slots;
            slot.data = slots + (sequence % p.num_slots) * p.slot_bytes;
            slot.size = p.slot_bytes;
            if (write) {
                p.write_borrowed = true;
                p.write_pending = sequence;
            } else {
                p.read_borrowed = true;
                p.read_pending = sequence;
            }
            return PipeStatus::Ok;
        }
        if (timeout_ns == 0 || monotonic_ns() - start >= timeout_ns) {
            return PipeStatus::Timeout;
        }
        if (spins++ < 128) {
            cpu_pause();
        } else {
            std::this_thread::yield();
            if ((spins & 31U) == 0) {
                std::this_thread::sleep_for(std::chrono::microseconds(20));
            }
        }
    }
}

} // namespace

PipeStatus ActivationPipe::acquire_write_slot(Slot& slot, std::uint32_t timeout_ms) {
    if (!impl_ || impl_->mapping == nullptr) {
        return PipeStatus::MappingFailed;
    }
    if (impl_->write_borrowed) {
        return PipeStatus::AlreadyBorrowed;
    }
    slot = {};
    return wait_for_slot(*impl_, is_parent_, true, slot, timeout_ms);
}

PipeStatus ActivationPipe::commit_slot(Slot& slot) {
    if (!impl_ || !impl_->write_borrowed) {
        return PipeStatus::NotBorrowed;
    }
    auto* expected = impl_->write_slots + (impl_->write_pending % impl_->num_slots) * impl_->slot_bytes;
    if (slot.data != expected || slot.size != impl_->slot_bytes) {
        return PipeStatus::InvalidArgument;
    }
    impl_->write_control->send_seq.store(impl_->write_pending + 1, std::memory_order_release);
    impl_->write_borrowed = false;
    slot = {};
    return PipeStatus::Ok;
}

PipeStatus ActivationPipe::acquire_read_slot(Slot& slot, std::uint32_t timeout_ms) {
    if (!impl_ || impl_->mapping == nullptr) {
        return PipeStatus::MappingFailed;
    }
    if (impl_->read_borrowed) {
        return PipeStatus::AlreadyBorrowed;
    }
    slot = {};
    return wait_for_slot(*impl_, is_parent_, false, slot, timeout_ms);
}

PipeStatus ActivationPipe::release_slot(Slot& slot) {
    if (!impl_ || !impl_->read_borrowed) {
        return PipeStatus::NotBorrowed;
    }
    auto* expected = impl_->read_slots + (impl_->read_pending % impl_->num_slots) * impl_->slot_bytes;
    if (slot.data != expected || slot.size != impl_->slot_bytes) {
        return PipeStatus::InvalidArgument;
    }
    impl_->read_control->ack_seq.store(impl_->read_pending + 1, std::memory_order_release);
    impl_->read_borrowed = false;
    slot = {};
    return PipeStatus::Ok;
}

void ActivationPipe::request_shutdown() noexcept {
    if (!impl_ || impl_->mapping == nullptr) {
        return;
    }
    impl_->first->shutdown_flag.store(1, std::memory_order_release);
    impl_->second->shutdown_flag.store(1, std::memory_order_release);
}

void ActivationPipe::reset() noexcept {
    if (!impl_) {
        return;
    }
    if (impl_->mapping != nullptr) {
        request_shutdown();
    }
    impl_->stop_heartbeat.store(true, std::memory_order_release);
    if (impl_->heartbeat_thread.joinable()) {
        impl_->heartbeat_thread.join();
    }
    close_mapping(*impl_);
    if (impl_->owner) {
        remove_named_mapping(*impl_);
    }
    impl_.reset();
    mapping_ = nullptr;
    mapping_size_ = 0;
    slot_bytes_ = 0;
    num_slots_ = 0;
    is_parent_ = false;
    name_.clear();
}

} // namespace dual_gpu_shm
