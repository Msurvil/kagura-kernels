#include "engine.hpp"

#include <limits>
#include <stdexcept>

namespace nvme_pipe::detail {

Engine::Engine(PipelineConfig config, MemorySource source, const std::filesystem::path* file)
    : config_(config), source_(source), memory_(file == nullptr) {
    if (config.queue_depth < min_queue_depth || config.queue_depth > max_queue_depth) {
        throw std::invalid_argument("queue depth must be 8 to 24");
    }
    // Use the same chunk checks as a standalone cursor before allocating.
    (void)SubblockSplitter(0, 0, config.chunk_size);
    const auto& latency = source.latency;
    if (latency.lanes == 0 || latency.lanes > max_queue_depth ||
        latency.per_read.count() < 0 || latency.first_extra.count() < 0 ||
        latency.per_read > std::chrono::hours(1) || latency.first_extra > std::chrono::hours(1)) {
        throw std::invalid_argument("invalid lane count or read delay");
    }

    const auto capacity = config.chunk_size * config.queue_depth;
    storage_.reset(static_cast<std::byte*>(::operator new(capacity, std::align_val_t{sector_size})));
    for (std::size_t i = 0; i < config.queue_depth; ++i) {
        free_.push(i);
    }
    try {
        if (file) {
            open_file(*file);
        }
        start_readers();
        dispatcher_ = std::thread(&Engine::dispatch, this);
    } catch (...) {
        shutdown();
        throw;
    }
}

Engine::~Engine() {
    shutdown();
}

void Engine::shutdown() noexcept {
    {
        std::unique_lock lock(mutex_);
        closing_ = true;
        finished_cv_.wait(lock, [this] { return free_.size() == config_.queue_depth; });
        stopping_ = true;
    }
    dispatcher_cv_.notify_one();
    readers_cv_.notify_all();
    stop_readers();
    if (dispatcher_.joinable()) {
        dispatcher_.join();
    }
}

Parent* Engine::find(RequestId id) noexcept {
    if (id != invalid_request) {
        for (auto& parent : parents_) {
            if (parent.id == id) {
                return &parent;
            }
        }
    }
    return nullptr;
}

RequestId Engine::submit(std::uint64_t offset, std::uint64_t length,
                         StageCallback callback, void* context) {
    SubblockSplitter cursor(offset, length, config_.chunk_size);
    if (!callback && length != 0) {
        throw std::invalid_argument("nonempty requests need a callback");
    }
    if (!memory_ && length != 0 &&
        offset + length > static_cast<std::uint64_t>(std::numeric_limits<std::int64_t>::max())) {
        throw std::overflow_error("file range exceeds signed 64-bit offsets");
    }

    std::lock_guard lock(mutex_);
    if (closing_) {
        return invalid_request;
    }
    for (std::size_t i = 0; i < parents_.size(); ++i) {
        auto& parent = parents_[i];
        if (parent.id != invalid_request) {
            continue;
        }
        do {
            parent.id = next_id_++;
        } while (parent.id == invalid_request);
        parent.cursor = cursor;
        parent.callback = callback;
        parent.context = context;
        parent.outstanding = cursor.count();
        parent.result = {Status::ok, cursor.count(), 0, 0};
        parent.claimed = false;
        if (cursor.remaining() != 0) {
            runnable_.push(i);
            pump();
        }
        return parent.id;
    }
    return invalid_request;
}

bool Engine::ready(RequestId id) {
    std::lock_guard lock(mutex_);
    const auto* parent = find(id);
    return parent && parent->outstanding == 0;
}

RequestResult Engine::wait(RequestId id) {
    std::unique_lock lock(mutex_);
    auto* parent = find(id);
    if (!parent || parent->claimed) {
        return {};
    }
    parent->claimed = true;
    finished_cv_.wait(lock, [parent] { return parent->outstanding == 0; });
    auto result = parent->result;
    parent->id = invalid_request;
    return result;
}

// Round robin among cursors, issuing only as many reads as we can retain
// through staging. Caller owns mutex_ here and in retire(), issue(), publish().
void Engine::pump() noexcept {
    while (!free_.empty() && !runnable_.empty()) {
        const auto index = free_.pop();
        auto& slot = slots_[index];
        slot.parent = runnable_.pop();
        auto& cursor = *parents_[slot.parent].cursor;
        assert(cursor.remaining() != 0);
        cursor.next(slot.block);
        if (cursor.remaining() != 0) {
            runnable_.push(slot.parent);
        }
        slot.generation = ++generation_;
        slot.phase = Phase::reading;
        slot.signaled = false;
        issue(index);
    }
}

void Engine::retire(std::size_t index) noexcept {
    auto& slot = slots_[index];
    auto& parent = parents_[slot.parent];
    if (slot.status == Status::ok) {
        ++parent.result.staged;
    } else if (parent.result.status == Status::ok) {
        parent.result.status = slot.status;
        parent.result.native_error = slot.native_error;
    }
    slot.phase = Phase::free;
    free_.push(index);
    if (--parent.outstanding == 0) {
        finished_cv_.notify_all();
    }
    pump();
}

bool Engine::finish(std::size_t index, std::uint64_t generation, bool success) noexcept {
    std::lock_guard lock(mutex_);
    auto& slot = slots_[index];
    if (slot.generation != generation || slot.signaled ||
        (slot.phase != Phase::invoking && slot.phase != Phase::deferred)) {
        return false;
    }
    // DMA can finish even before its submission callback returns. In that
    // case dispatch() still owns the view and must be the one to retire it.
    slot.signaled = true;
    slot.success = success;
    if (slot.phase == Phase::deferred) {
        if (!success) {
            slot.status = Status::stage_error;
        }
        retire(index);
    }
    return true;
}

void Engine::dispatch() noexcept {
    std::unique_lock lock(mutex_);
    for (;;) {
        dispatcher_cv_.wait(lock, [this] { return stopping_ || !completed_.empty(); });
        if (stopping_) {
            return;
        }
        const auto index = completed_.pop();
        auto& slot = slots_[index];
        if (slot.status != Status::ok) {
            retire(index);
            continue;
        }
        slot.phase = Phase::invoking;
        const auto& parent = parents_[slot.parent];
        const auto& block = slot.block;
        const StageView view{parent.id, block, {buffer(index) + block.slice_offset, block.slice_size}};
        const StageCompletion token(this, index, slot.generation);
        lock.unlock();
        StageResult result;
        try {
            result = parent.callback(parent.context, view, token);
        } catch (...) {
            result = StageResult::failed;
        }
        lock.lock();
        if (result == StageResult::deferred && !slot.signaled) {
            slot.phase = Phase::deferred;
            continue;
        }
        if (result == StageResult::failed || (slot.signaled && !slot.success)) {
            slot.status = Status::stage_error;
        }
        retire(index);
    }
}

} // namespace nvme_pipe::detail

namespace nvme_pipe {

bool StageCompletion::finish(bool success) const noexcept {
    return engine_ && engine_->finish(slot_, generation_, success);
}

StreamingOverlapPipeline::StreamingOverlapPipeline(MemorySource source, PipelineConfig config)
    : engine_(std::make_unique<detail::Engine>(config, source, nullptr)) {}

StreamingOverlapPipeline::StreamingOverlapPipeline(const std::filesystem::path& file,
                                                   PipelineConfig config)
    : engine_(std::make_unique<detail::Engine>(config, MemorySource{}, &file)) {}

StreamingOverlapPipeline::~StreamingOverlapPipeline() = default;

RequestId StreamingOverlapPipeline::try_submit(std::uint64_t offset, std::uint64_t length,
                                               StageCallback callback, void* context) {
    return engine_->submit(offset, length, callback, context);
}

bool StreamingOverlapPipeline::ready(RequestId id) const {
    return engine_->ready(id);
}

RequestResult StreamingOverlapPipeline::wait_request(RequestId id) {
    return engine_->wait(id);
}

} // namespace nvme_pipe
