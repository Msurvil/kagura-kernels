#include "safe_io/mock_backend.hpp"

namespace safe_io {

struct MockBackend::Job {
    Request request{};
    std::atomic<bool> ready{false};
    std::atomic<bool> canceled{false};
};

MockBackend::MockBackend(Hook hook, void* context) noexcept
    : hook_(hook), context_(context) {}

MockBackend::~MockBackend() = default;

void MockBackend::start(std::uint32_t capacity) {
    jobs_ = std::make_unique<Job[]>(capacity);
    capacity_ = capacity;
}

std::uint32_t MockBackend::issue(Request request) noexcept {
    auto& job = jobs_[request.ticket.slot];
    job.request = request;
    job.canceled.store(false);
    job.ready.store(true);
    if (hook_) {
        hook_(context_, *this, MockPoint::issued, request.ticket);
    }
    return 0;
}

void MockBackend::cancel(std::uint32_t slot) noexcept {
    auto& job = jobs_[slot];
    job.canceled.store(true);
    if (hook_) {
        hook_(context_, *this, MockPoint::cancel_requested, job.request.ticket);
    }
}

bool MockBackend::complete_one(std::uint32_t slot, MockResult result) noexcept {
    if (slot >= capacity_) {
        return false;
    }
    auto& job = jobs_[slot];
    if (!job.ready.exchange(false)) {
        return false;
    }
    const auto request = job.request;
    if (result == MockResult::force_abort ||
        (result == MockResult::honor_cancel && job.canceled.load())) {
        return deliver(request.ticket, Outcome::aborted);
    }
    for (std::size_t i = 0; i < request.buffer.size(); ++i) {
        request.buffer[i] = static_cast<std::byte>((request.offset + i) & 255);
    }
    return deliver(request.ticket, Outcome::success, request.buffer.size());
}

void MockBackend::begin_drain() noexcept {
    for (std::uint32_t i = 0; i < capacity_; ++i) {
        complete_one(i);
    }
}

} // namespace safe_io
