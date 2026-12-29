// SPDX-License-Identifier: MIT
#include "subblock/simulator.hpp"

#include <algorithm>
#include <cassert>
#include <cstring>
#include <stdexcept>

namespace subblock {
namespace {

std::uint64_t duration(std::size_t bytes, std::uint32_t gbps) noexcept {
    return bytes / gbps + (bytes % gbps != 0);
}

} // namespace

double Timing::overlap_percent() const noexcept {
    const auto possible = std::min(read_ns, transfer_busy_ns);
    if (!possible) {
        return 0.0;
    }
    const auto hidden = transfer_busy_ns - (total_ns - read_ns);
    return 100.0 * static_cast<double>(hidden) / static_cast<double>(possible);
}

SimulatedEngine::SimulatedEngine(std::size_t depth, SimConfig config)
    : ReadEngine(depth), pending_(depth), config_(config) {
    if (!config.nvme_gbps || !config.h2d_gbps || config.stall_per_mille > 1000) {
        throw std::invalid_argument("invalid device rate or stall probability");
    }
}

void SimulatedEngine::reset(std::uint64_t seed) noexcept {
    std::fill(pending_.begin(), pending_.end(), Pending{});
    read_ns_ = transfer_end_ns_ = transfer_busy_ns_ = 0;
    state_ = seed;
}

std::uint32_t SimulatedEngine::sample() noexcept {
    // Fixed integer sequence, independent of the standard library's distributions.
    state_ = state_ * 6364136223846793005ULL + 1442695040888963407ULL;
    return static_cast<std::uint32_t>(state_ >> 32);
}

std::optional<Completion> SimulatedEngine::submit(ReadOp op) noexcept {
    assert(pending_[op.slot].buffer.empty());
    const auto jitter = (std::uint64_t{sample()} * config_.read_jitter_ns) >> 32;
    const auto stall = sample() % 1000 < config_.stall_per_mille ? config_.stall_ns : 0;
    pending_[op.slot] = {read_ns_ + config_.read_base_ns + jitter + stall, op.buffer};
    return std::nullopt;
}

Completion SimulatedEngine::wait() noexcept {
    std::size_t first = pending_.size();
    for (std::size_t i = 0; i < pending_.size(); ++i) {
        if (!pending_[i].buffer.empty() &&
            (first == pending_.size() || pending_[i].ready_ns < pending_[first].ready_ns)) {
            first = i;
        }
    }
    assert(first < pending_.size());
    auto& next = pending_[first];
    const auto bytes = next.buffer.size();
    read_ns_ = std::max(read_ns_, next.ready_ns) + duration(bytes, config_.nvme_gbps);
    std::memset(next.buffer.data(), 0, bytes);
    next = {};
    return {first, bytes};
}

void SimulatedEngine::transfer(std::size_t byte_len) noexcept {
    if (byte_len) {
        const auto cost = config_.h2d_setup_ns + duration(byte_len, config_.h2d_gbps);
        transfer_end_ns_ = std::max(read_ns_, transfer_end_ns_) + cost;
        transfer_busy_ns_ += cost;
    }
}

Timing SimulatedEngine::timing() const noexcept {
    return {read_ns_, transfer_busy_ns_, std::max(read_ns_, transfer_end_ns_)};
}

} // namespace subblock
