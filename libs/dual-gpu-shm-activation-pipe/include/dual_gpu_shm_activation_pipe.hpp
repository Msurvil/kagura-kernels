/*
 * dual-gpu-shm-activation-pipe
 * Copyright (c) 2026 Cleanroom Contributors
 * SPDX-License-Identifier: MIT
 */
#pragma once

#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <string_view>

namespace dual_gpu_shm {

inline constexpr std::uint64_t kMagic = 0x44534753484d5031ULL;

// A result returned by operations on the pipe. Methods return Ok on success.
enum class PipeStatus : std::uint8_t {
    Ok = 0,
    Empty,
    Full,
    Timeout,
    PeerDead,
    Shutdown,
    CorruptHeader,
    InvalidArgument,
    AlreadyBorrowed,
    NotBorrowed,
    MappingFailed,
    NameInUse,
    IoError,
};

const char* status_string(PipeStatus status) noexcept;

struct PipeConfig {
    // POSIX names must begin with '/'. An empty name creates an anonymous,
    // in-process mapping. Windows names are ordinary named kernel objects.
    std::string name;
    std::size_t slot_bytes = 0;
    std::uint32_t num_slots = 2;
    std::uint32_t heartbeat_timeout_ms = 250;
};

// The control header is part of the shared-memory ABI. Each channel has one.
// Every sequence or heartbeat value occupies its own cache line.
struct alignas(64) ControlHeader {
    std::uint64_t magic;
    std::uint32_t version;
    std::uint32_t header_bytes;
    std::uint64_t parent_pid;
    std::uint64_t slot_bytes;
    std::uint32_t num_slots;
    std::uint32_t reserved;
    std::uint8_t reserved_prefix[24];
    alignas(64) std::atomic<std::uint64_t> send_seq;
    alignas(64) std::atomic<std::uint64_t> ack_seq;
    alignas(64) std::atomic<std::uint64_t> parent_heartbeat_ns;
    alignas(64) std::atomic<std::uint64_t> child_heartbeat_ns;
    alignas(64) std::atomic<std::uint32_t> shutdown_flag;
    alignas(64) std::atomic<std::int32_t> error_code;
};

static_assert(alignof(ControlHeader) == 64);
static_assert(sizeof(ControlHeader) == 448);
static_assert(offsetof(ControlHeader, send_seq) % 64 == 0);
static_assert(offsetof(ControlHeader, ack_seq) % 64 == 0);
static_assert(offsetof(ControlHeader, parent_heartbeat_ns) % 64 == 0);
static_assert(offsetof(ControlHeader, child_heartbeat_ns) % 64 == 0);
static_assert(offsetof(ControlHeader, shutdown_flag) % 64 == 0);
static_assert(offsetof(ControlHeader, error_code) % 64 == 0);
static_assert(std::atomic<std::uint64_t>::is_always_lock_free);

struct Slot {
    std::byte* data = nullptr;
    std::size_t size = 0;
    explicit operator bool() const noexcept { return data != nullptr; }
};

class ActivationPipe final {
public:
    struct Impl;
    ActivationPipe() noexcept;
    ~ActivationPipe();
    ActivationPipe(const ActivationPipe&) = delete;
    ActivationPipe& operator=(const ActivationPipe&) = delete;
    ActivationPipe(ActivationPipe&& other) noexcept;
    ActivationPipe& operator=(ActivationPipe&& other) noexcept;

    // On failure, returns nullptr and writes the reason to status when supplied.
    static std::unique_ptr<ActivationPipe> create(const PipeConfig& config,
                                                   PipeStatus* status = nullptr);
    static std::unique_ptr<ActivationPipe> open(const PipeConfig& config,
                                                 PipeStatus* status = nullptr);

    PipeStatus acquire_write_slot(Slot& slot, std::uint32_t timeout_ms = 0);
    PipeStatus commit_slot(Slot& slot);
    PipeStatus acquire_read_slot(Slot& slot, std::uint32_t timeout_ms = 0);
    PipeStatus release_slot(Slot& slot);

    // Requests an orderly stop visible to the peer.
    void request_shutdown() noexcept;
    bool is_parent() const noexcept { return is_parent_; }
    bool valid() const noexcept { return mapping_ != nullptr; }
    std::size_t slot_bytes() const noexcept { return slot_bytes_; }
    std::uint32_t num_slots() const noexcept { return num_slots_; }
    const std::string& name() const noexcept { return name_; }

private:
    explicit ActivationPipe(std::unique_ptr<Impl> impl) noexcept;
    std::unique_ptr<Impl> impl_;
    void reset() noexcept;
    bool is_parent_ = false;
    void* mapping_ = nullptr;
    std::size_t mapping_size_ = 0;
    std::size_t slot_bytes_ = 0;
    std::uint32_t num_slots_ = 0;
    std::string name_;
};

} // namespace dual_gpu_shm
