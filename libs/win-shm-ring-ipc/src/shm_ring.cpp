// SPDX-License-Identifier: MIT
#include "win_shm_ring/shm_ring.hpp"

#include <algorithm>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <thread>

#if defined(__x86_64__) || defined(__i386__) || defined(_M_X64) || defined(_M_IX86)
#include <immintrin.h>
#endif

namespace win_shm_ring {
namespace {

template<class Attempt>
Result wait_for(Attempt attempt, std::chrono::nanoseconds timeout,
                const std::stop_token& stop) noexcept {
    using Clock = std::chrono::steady_clock;
    const auto start = Clock::now();
    unsigned spins = 64;
    for (;;) {
        if (stop.stop_requested()) {
            return {Status::cancelled};
        }
        const auto result = attempt();
        if (result.status != Status::full && result.status != Status::empty) {
            return result;
        }
        if (Clock::now() - start >= timeout) {
            return {Status::timeout};
        }
        if (spins != 0) {
            --spins;
#if defined(__x86_64__) || defined(__i386__) || defined(_M_X64) || defined(_M_IX86)
            _mm_pause();
#endif
        } else {
            std::this_thread::yield();
        }
    }
}

} // namespace

detail::Endpoint::Endpoint(ShmRegion& region, bool producer)
    : header_(region.header_), config_(region.config_) {
    if (!header_) {
        throw std::invalid_argument("unmapped ring");
    }
    slots_ = reinterpret_cast<std::byte*>(header_) + sizeof(ControlHeader);
    bytes_ = region.size_ - sizeof(ControlHeader);
    // Our own counter is stationary while taking over this endpoint.
    cursor_ = (producer ? header_->head : header_->tail).load(std::memory_order_acquire);
    remote_ = (producer ? header_->tail : header_->head).load(std::memory_order_acquire);
    if ((producer ? cursor_ - remote_ : remote_ - cursor_) > config_.capacity) {
        throw std::runtime_error("invalid ring cursors");
    }
}

bool detail::Endpoint::is_closed() const noexcept {
    return header_->closed.load(std::memory_order_acquire) != 0;
}

std::uint32_t detail::Endpoint::error_code() const noexcept {
    return header_->error.load(std::memory_order_acquire);
}

void detail::Endpoint::fail(std::uint32_t code) noexcept {
    std::uint32_t clear = 0;
    header_->error.compare_exchange_strong(clear, code == 0 ? 1 : code,
                                          std::memory_order_release, std::memory_order_relaxed);
}

std::size_t detail::Endpoint::position() const noexcept {
    return static_cast<std::size_t>(cursor_ & (config_.capacity - 1)) * config_.slot_size;
}

std::size_t detail::Endpoint::frame_slots(std::size_t length) const noexcept {
    return 1 + (length + sizeof(std::uint32_t) - 1) / config_.slot_size;
}

void ShmRingProducer::close() noexcept {
    header_->closed.store(1, std::memory_order_release);
}

Result ShmRingProducer::available(std::size_t requested) noexcept {
    if (error_code()) {
        return {Status::error};
    }
    if (is_closed()) {
        return {Status::closed};
    }
    auto used = cursor_ - remote_;
    if (config_.capacity - used < requested) {
        // The consumer releases tail only after finishing all slot reads.
        remote_ = header_->tail.load(std::memory_order_acquire);
        used = cursor_ - remote_;
        if (used > config_.capacity) {
            fail();
            return {Status::error};
        }
    }
    const auto free = static_cast<std::size_t>(config_.capacity - used);
    return {free ? Status::ok : Status::full, std::min(requested, free)};
}

void ShmRingProducer::publish(std::size_t count) noexcept {
    cursor_ += count;
    header_->head.store(cursor_, std::memory_order_release);
}

void ShmRingProducer::copy_in(std::size_t offset, std::span<const std::byte> source) noexcept {
    if (source.empty()) {
        return;
    }
    const auto first = std::min(bytes_ - offset, source.size());
    std::memcpy(slots_ + offset, source.data(), first);
    if (first < source.size()) {
        std::memcpy(slots_, source.data() + first, source.size() - first);
    }
}

Result ShmRingProducer::try_push(std::span<const std::byte> message) noexcept {
    if (config_.mode != Mode::fixed) {
        return {Status::wrong_mode};
    }
    if (message.size() != config_.slot_size) {
        return {Status::invalid_size};
    }
    auto result = available(1);
    if (result) {
        std::memcpy(slots_ + position(), message.data(), message.size());
        publish(1);
    }
    return result;
}

Result ShmRingProducer::try_push_batch(std::span<const std::byte> messages) noexcept {
    if (config_.mode != Mode::fixed) {
        return {Status::wrong_mode};
    }
    if (messages.size() % config_.slot_size != 0) {
        return {Status::invalid_size};
    }
    if (messages.empty()) {
        return {Status::ok};
    }
    auto result = available(messages.size() / config_.slot_size);
    if (result) {
        copy_in(position(), messages.first(result.count * config_.slot_size));
        publish(result.count);
    }
    return result;
}

Result ShmRingProducer::try_push_frame(std::span<const std::byte> payload) noexcept {
    if (config_.mode != Mode::framed) {
        return {Status::wrong_mode};
    }
    if (payload.size() > std::numeric_limits<std::uint32_t>::max() ||
        payload.size() > bytes_ - sizeof(std::uint32_t)) {
        return {Status::invalid_size};
    }
    const auto count = frame_slots(payload.size());
    const auto result = available(count);
    if (!result) {
        return result;
    }
    if (result.count < count) {
        return {Status::full};
    }
    const auto length = static_cast<std::uint32_t>(payload.size());
    const auto offset = position();
    std::memcpy(slots_ + offset, &length, sizeof(length));
    const auto start = offset + sizeof(length);
    copy_in(start == bytes_ ? 0 : start, payload);
    publish(count);
    return {Status::ok, payload.size()};
}

Result ShmRingProducer::wait_push(std::span<const std::byte> message,
                                  std::chrono::nanoseconds timeout,
                                  std::stop_token stop) noexcept {
    return wait_for([&] {
        return config_.mode == Mode::fixed ? try_push(message) : try_push_frame(message);
    }, timeout, stop);
}

Result ShmRingConsumer::available(std::size_t requested) noexcept {
    if (error_code()) {
        return {Status::error};
    }
    auto ready = remote_ - cursor_;
    if (ready < requested) {
        // Acquire close *before* sampling head so a final publication cannot
        // be missed when reporting end of stream.
        const bool closed = is_closed();
        remote_ = header_->head.load(std::memory_order_acquire);
        ready = remote_ - cursor_;
        if (ready > config_.capacity) {
            fail();
            return {Status::error};
        }
        if (ready == 0) {
            return {closed ? Status::closed : Status::empty};
        }
    }
    return {Status::ok, std::min(requested, static_cast<std::size_t>(ready))};
}

void ShmRingConsumer::consume(std::size_t count) noexcept {
    cursor_ += count;
    header_->tail.store(cursor_, std::memory_order_release);
}

void ShmRingConsumer::copy_out(std::size_t offset, std::span<std::byte> destination) const noexcept {
    if (destination.empty()) {
        return;
    }
    const auto first = std::min(bytes_ - offset, destination.size());
    std::memcpy(destination.data(), slots_ + offset, first);
    if (first < destination.size()) {
        std::memcpy(destination.data() + first, slots_, destination.size() - first);
    }
}

Result ShmRingConsumer::try_pop(std::span<std::byte> message) noexcept {
    if (config_.mode != Mode::fixed) {
        return {Status::wrong_mode};
    }
    if (message.size() != config_.slot_size) {
        return {Status::invalid_size};
    }
    auto result = available(1);
    if (result) {
        std::memcpy(message.data(), slots_ + position(), message.size());
        consume(1);
    }
    return result;
}

Result ShmRingConsumer::try_pop_batch(std::span<std::byte> messages) noexcept {
    if (config_.mode != Mode::fixed) {
        return {Status::wrong_mode};
    }
    if (messages.size() % config_.slot_size != 0) {
        return {Status::invalid_size};
    }
    if (messages.empty()) {
        return {Status::ok};
    }
    auto result = available(messages.size() / config_.slot_size);
    if (result) {
        copy_out(position(), messages.first(result.count * config_.slot_size));
        consume(result.count);
    }
    return result;
}

Result ShmRingConsumer::try_pop_frame(std::span<std::byte> destination) noexcept {
    if (config_.mode != Mode::framed) {
        return {Status::wrong_mode};
    }
    const auto result = available(1);
    if (!result) {
        return result;
    }
    const auto offset = position();
    std::uint32_t length;
    std::memcpy(&length, slots_ + offset, sizeof(length));
    // A single head publication always covers a whole frame, including wrap.
    if (length > bytes_ - sizeof(length) || frame_slots(length) > remote_ - cursor_) {
        fail();
        return {Status::error};
    }
    if (length > destination.size()) {
        return {Status::buffer_too_small, length};
    }
    const auto start = offset + sizeof(length);
    copy_out(start == bytes_ ? 0 : start, destination.first(length));
    consume(frame_slots(length));
    return {Status::ok, length};
}

Result ShmRingConsumer::wait_pop(std::span<std::byte> message,
                                 std::chrono::nanoseconds timeout,
                                 std::stop_token stop) noexcept {
    return wait_for([&] {
        return config_.mode == Mode::fixed ? try_pop(message) : try_pop_frame(message);
    }, timeout, stop);
}

} // namespace win_shm_ring
