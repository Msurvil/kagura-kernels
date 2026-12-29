#include "worker.hpp"

#include <algorithm>
#include <cstring>

namespace split_reap::detail {

void WorkQueue::push(Work* work) {
    {
        std::lock_guard lock(mutex_);
        if (last_) {
            last_->next = work;
        } else {
            first_ = work;
        }
        last_ = work;
    }
    changed_.notify_one();
}

Work* WorkQueue::pop_locked() {
    auto* work = first_;
    first_ = work->next;
    if (!first_) {
        last_ = nullptr;
    }
    work->next = nullptr;
    return work;
}

Work* WorkQueue::take() {
    std::unique_lock lock(mutex_);
    changed_.wait(lock, [this] { return first_ || closed_; });
    return closed_ ? nullptr : pop_locked();
}

void WorkQueue::close() {
    {
        std::lock_guard lock(mutex_);
        closed_ = true;
    }
    changed_.notify_all();
}

std::optional<IoCompletion> WorkQueue::reap(Timeout timeout) {
    std::unique_lock lock(mutex_);
    if (!first_ && (timeout.count() == 0 ||
                    !changed_.wait_for(lock, timeout, [this] { return first_ != nullptr; }))) {
        return std::nullopt;
    }
    auto* work = pop_locked();
    lock.unlock();
    const auto result = work->completion;
    work->owner->release(work);
    return result;
}

void SimulatedReader::operator()(Work& work) const noexcept {
    if (device.before_read) {
        work.completion.error = device.before_read(device.context, work.completion.token);
        if (work.completion.error) {
            return;
        }
    }
    if (work.offset < device.storage.size()) {
        const auto source = device.storage.subspan(static_cast<std::size_t>(work.offset));
        work.completion.bytes = std::min(source.size(), work.destination.size());
        std::memcpy(work.destination.data(), source.data(), work.completion.bytes);
    }
}

} // namespace split_reap::detail
