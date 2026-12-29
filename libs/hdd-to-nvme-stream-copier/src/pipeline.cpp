#include "pipeline.hpp"

#include <algorithm>
#include <condition_variable>
#include <exception>
#include <mutex>
#include <new>
#include <thread>

namespace streamcopy::detail {

void validate(const Options& options) {
    if (options.buffer_count < 2 || options.buffer_count > max_slots ||
        options.buffer_size == 0 || options.buffer_size > (1u << 30) ||
        options.checkpoint_bytes == 0 || options.checkpoint_bytes > Sha256::max_bytes) {
        throw std::invalid_argument("invalid buffer count, size or checkpoint interval");
    }
    const auto stride = (options.buffer_size + alignment - 1) / alignment * alignment;
    if (stride > SIZE_MAX / options.buffer_count) throw std::length_error("pool too large");
}

Pool::Pool(const Options& options) : size_(options.buffer_size), count_(options.buffer_count) {
    validate(options);
    stride_ = (size_ + alignment - 1) / alignment * alignment;
    memory_.reset(static_cast<std::byte*>(::operator new(
        stride_ * count_, std::align_val_t{alignment})));
}

void Pool::Free::operator()(std::byte* p) const noexcept {
    ::operator delete(p, std::align_val_t{alignment});
}

std::span<std::byte> Pool::buffer(std::size_t i) const noexcept {
    return {memory_.get() + i * stride_, size_};
}

namespace {
enum class Stage { reader, hasher, writer };

struct Slot {
    Stage owner = Stage::reader;
    std::size_t length = 0;
    bool boundary = false;
    Digest expected{};
};

// Each stage visits the ring in the same order. Only the owner accesses
// the payload. The mutex protects handoff and cancellation, never I/O.
class Ring {
public:
    Slot* acquire(std::size_t index, Stage stage) {
        std::unique_lock lock(mutex_);
        changed_.wait(lock, [&] { return stopped_ || slots_[index].owner == stage; });
        return stopped_ ? nullptr : &slots_[index];
    }

    void pass(Slot& slot, Stage next) {
        {
            std::lock_guard lock(mutex_);
            slot.owner = next;
        }
        changed_.notify_all();
    }

    void stop(std::exception_ptr error = {}) {
        {
            std::lock_guard lock(mutex_);
            if (!stopped_) failure_ = error;
            stopped_ = true;
        }
        changed_.notify_all();
    }

    void check() const {
        if (failure_) std::rethrow_exception(failure_);
    }

private:
    std::array<Slot, max_slots> slots_{};
    std::mutex mutex_;
    std::condition_variable changed_;
    bool stopped_ = false;
    std::exception_ptr failure_;
};
} // namespace

Outcome pump(Transfer& io, Pool& pool, std::uint64_t total,
             std::uint64_t interval, Sha256 prefix) {
    if (!interval || total > Sha256::max_bytes || total < prefix.size()) {
        throw std::invalid_argument("invalid stream range");
    }
    const auto start = prefix.size();
    if (start == total) return {prefix.digest(), start, false};

    Ring ring;
    auto reader = [&] {
        try {
            std::uint64_t offset = start;
            for (std::size_t i = 0; offset < total; i = (i + 1) % pool.count()) {
                auto* slot = ring.acquire(i, Stage::reader);
                if (!slot) return;
                auto bytes = pool.buffer(i);
                // Never straddle a checkpoint, even with an odd buffer size.
                slot->length = static_cast<std::size_t>(std::min<std::uint64_t>(
                    {bytes.size(), total - offset, interval - offset % interval}));
                read_fully(io, bytes.first(slot->length));
                offset += slot->length;
                slot->boundary = offset == total || offset % interval == 0;
                ring.pass(*slot, Stage::hasher);
            }
        } catch (...) {
            ring.stop(std::current_exception());
        }
    };
    auto hasher = [&, hash = prefix]() mutable {
        try {
            for (std::size_t i = 0; hash.size() < total; i = (i + 1) % pool.count()) {
                auto* slot = ring.acquire(i, Stage::hasher);
                if (!slot) return;
                hash.update(pool.buffer(i).first(slot->length));
                if (slot->boundary) slot->expected = hash.digest();
                ring.pass(*slot, Stage::writer);
            }
        } catch (...) {
            ring.stop(std::current_exception());
        }
    };

    bool paused = false;
    std::thread hash_thread(hasher);
    std::thread read_thread;
    try {
        read_thread = std::thread(reader);
        for (std::size_t i = 0; prefix.size() < total; i = (i + 1) % pool.count()) {
            auto* slot = ring.acquire(i, Stage::writer);
            if (!slot) break;
            const auto data = pool.buffer(i).first(slot->length);
            write_fully(io, data);
            prefix.update(data);
            if (slot->boundary) {
                const auto observed = prefix.digest();
                if (observed != slot->expected) throw std::runtime_error("stream hash mismatch");
                if (!io.checkpoint(prefix.size(), observed)) {
                    paused = true;
                    ring.stop();
                    break;
                }
            }
            ring.pass(*slot, Stage::reader);
        }
    } catch (...) {
        ring.stop(std::current_exception());
    }
    if (read_thread.joinable()) read_thread.join();
    hash_thread.join();
    ring.check();
    return {prefix.digest(), prefix.size(), paused};
}

} // namespace streamcopy::detail
