// SPDX-License-Identifier: MIT
#include "engine.hpp"

#ifdef _WIN32
#include <windows.h>
#endif

#include <algorithm>
#include <limits>
#include <mutex>
#include <new>
#include <numeric>
#include <stdexcept>

namespace slab_io {
namespace {

constexpr std::size_t round_up(std::size_t n, std::size_t alignment) noexcept {
    return (n + alignment - 1) / alignment * alignment;
}

std::size_t checked_stride(const ReaderOptions& o, std::size_t alignment) {
    // Allow for the largest head and rounded tail, even on 32-bit platforms.
    constexpr std::size_t limit = 0x7ffff000U;
    if (alignment > limit || o.max_read_size > limit - (alignment - 1))
        throw std::invalid_argument("max_read_size is too large for one read");
    const auto stride = round_up(o.max_read_size + alignment - 1, alignment);
    if (stride > limit || o.buffer_count > std::numeric_limits<std::size_t>::max() / stride)
        throw std::length_error("buffer pool size overflow");
    return stride;
}

void normalize(ReaderOptions& o) {
    o.queue_depth = o.max_qd.value_or(o.queue_depth);
    if (!o.buffer_count) o.buffer_count = o.queue_depth;
    if (!o.queue_depth || o.queue_depth > max_queue_depth ||
        o.buffer_count < o.queue_depth || !o.max_read_size)
        throw std::invalid_argument("require QD in [1,32], buffer_count >= QD and max_read_size > 0");
    if (o.sub_split != 1 && o.sub_split != 2 && o.sub_split != 4)
        throw std::invalid_argument("sub_split must be 1, 2 or 4");
    // Also bounds buffer_count * sub_split before constructing engine queues.
    checked_stride(o, sector_size);
}

std::error_code validate(const ReadReq& req, std::size_t maximum) noexcept {
    if (req.length == 0 || req.length > maximum)
        return std::make_error_code(std::errc::invalid_argument);
    constexpr auto limit = static_cast<std::uint64_t>(std::numeric_limits<std::int64_t>::max());
    if (req.offset > limit || req.length > limit - req.offset)
        return std::make_error_code(std::errc::value_too_large);
    return {};
}

} // namespace

namespace detail {
class Pool {
public:
    Pool(const ReaderOptions& o, std::size_t alignment)
        : stride_(checked_stride(o, alignment)), free_(o.buffer_count), remaining_(o.buffer_count) {
        std::iota(free_.begin(), free_.end(), std::size_t{0});
        const auto bytes = stride_ * o.buffer_count;
        if (!o.pinned_buffer.empty()) {
            storage_ = o.pinned_buffer.data();
            if (o.pinned_buffer.size() < bytes ||
                reinterpret_cast<std::uintptr_t>(storage_) % alignment != 0)
                throw std::invalid_argument("pinned_buffer too small or misaligned");
            return;
        }
#ifdef _WIN32
        // Keep the reservation base for MEM_RELEASE, even for large sectors.
        if (bytes > std::numeric_limits<std::size_t>::max() - (alignment - 1))
            throw std::length_error("VirtualAlloc size overflow");
        auto space = bytes + alignment - 1;
        owned_ = ::VirtualAlloc(nullptr, space, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE);
        if (!owned_) throw std::system_error(static_cast<int>(::GetLastError()),
                                             std::system_category(), "VirtualAlloc");
        void* aligned = owned_;
        storage_ = static_cast<std::byte*>(std::align(alignment, bytes, aligned, space));
#else
        owned_ = ::operator new(bytes, std::align_val_t{sector_size});
        storage_ = static_cast<std::byte*>(owned_);
#endif
    }
    ~Pool() {
        if (!owned_) return;
#ifdef _WIN32
        ::VirtualFree(owned_, 0, MEM_RELEASE);
#else
        ::operator delete(owned_, std::align_val_t{sector_size});
#endif
    }
    Pool(const Pool&) = delete;
    Pool& operator=(const Pool&) = delete;

    std::size_t available() const noexcept {
        std::lock_guard lock(mutex_);
        return remaining_;
    }
    std::optional<std::size_t> acquire() noexcept {
        std::lock_guard lock(mutex_);
        if (!remaining_) return std::nullopt;
        return free_[--remaining_];
    }
    void release(std::size_t i) noexcept {
        std::lock_guard lock(mutex_);
        assert(remaining_ < free_.size());
        free_[remaining_++] = i;
    }
    std::byte* buffer(std::size_t i) const noexcept { return storage_ + i * stride_; }

private:
    mutable std::mutex mutex_;
    const std::size_t stride_;
    std::vector<std::size_t> free_;
    std::size_t remaining_;
    void* owned_{};
    std::byte* storage_{};
};
} // namespace detail

Completion::Completion(std::shared_ptr<detail::Pool> pool, std::size_t index, ReadReq request,
                       std::error_code error, std::span<const std::byte> bytes) noexcept
    : pool_(std::move(pool)), index_(index), request_(request), error_(error), bytes_(bytes) {}

Completion::Completion(Completion&& other) noexcept
    : pool_(std::move(other.pool_)), index_(other.index_), request_(other.request_),
      error_(other.error_), bytes_(std::exchange(other.bytes_, {})) {}

Completion& Completion::operator=(Completion&& other) noexcept {
    if (this != &other) {
        release();
        pool_ = std::move(other.pool_);
        index_ = other.index_;
        request_ = other.request_;
        error_ = other.error_;
        bytes_ = std::exchange(other.bytes_, {});
    }
    return *this;
}

Completion::~Completion() { release(); }

void Completion::release() noexcept {
    if (pool_) {
        bytes_ = {};
        pool_->release(index_);
        pool_.reset();
    }
}

struct SlabReader::Impl {
    Impl(ReaderOptions opts, std::unique_ptr<detail::Engine> backend)
        : options(opts), alignment(backend->alignment()),
          pool(std::make_shared<detail::Pool>(options, alignment)),
          slabs(options.buffer_count), parts(detail::task_capacity(options)),
          batch(parts.size()), ready(options.buffer_count), engine(std::move(backend)) {}

    void split(std::size_t index, std::size_t& queued) noexcept {
        auto& slab = slabs[index];
        slab.buffer = pool->buffer(index);
        slab.head = static_cast<std::size_t>(slab.request.offset % alignment);
        const auto sectors = round_up(slab.head + slab.request.length, alignment) / alignment;
        const auto count = std::min(options.sub_split, sectors);
        slab.remaining = count;
        std::size_t pos = 0;
        for (std::size_t i = 0; i < count; ++i) {
            const auto n = (sectors / count + (i < sectors % count ? 1U : 0U)) * alignment;
            auto& part = parts[index * options.sub_split + i];
            part = {&slab, slab.request.offset - slab.head + pos, slab.buffer + pos, n};
            batch[queued++] = &part;
            pos += n;
        }
    }

    detail::Slab* reap(bool wait) {
        while (auto* part = engine->reap(wait)) {
            auto* slab = part->parent;
            // Validate each range separately. Extra tail bytes cannot fill an
            // earlier hole. Even on error the other reads still own the slot.
            const auto pos = static_cast<std::size_t>(part->buffer - slab->buffer);
            const auto required = std::min(part->padded, slab->head + slab->request.length - pos);
            if (part->error) slab->error = part->error;
            else if (!slab->error && part->transferred < required)
                slab->error = std::make_error_code(std::errc::result_out_of_range);
            if (--slab->remaining == 0) return slab;
        }
        return nullptr;
    }

    ReaderOptions options;
    const std::size_t alignment;
    std::shared_ptr<detail::Pool> pool;
    std::vector<detail::Slab> slabs;
    std::vector<detail::Task> parts;
    std::vector<detail::Task*> batch;
    detail::Queue<detail::Slab> ready;
    std::size_t outstanding = 0;
    // Destroy the engine first, before any buffers and descriptors it uses.
    std::unique_ptr<detail::Engine> engine;
};

SlabReader::SlabReader(const std::filesystem::path& file, ReaderOptions options) {
    normalize(options);
#ifdef _WIN32
    impl_ = std::make_unique<Impl>(options, detail::make_iocp(file, options));
#elif defined(__linux__)
    impl_ = std::make_unique<Impl>(options, detail::make_linux(file, options));
#else
    (void)file;
    throw std::system_error(std::make_error_code(std::errc::not_supported), "file backend");
#endif
}

SlabReader::SlabReader(MockBackend mock, ReaderOptions options) {
    normalize(options);
    if (options.backend != Backend::automatic && options.backend != Backend::mock)
        throw std::invalid_argument("file backend selected for MockBackend");
    impl_ = std::make_unique<Impl>(options, detail::make_mock(mock, options));
}

SlabReader::~SlabReader() = default;

std::size_t SlabReader::submit_batch(std::span<const ReadReq> requests) {
    auto& s = *impl_;
    std::size_t accepted = 0;
    std::size_t queued = 0;
    for (const auto& req : requests) {
        auto index = s.pool->acquire();
        if (!index) break;
        auto& task = s.slabs[*index];
        task = {};
        task.request = req;
        task.pending = true;
        ++accepted;
        ++s.outstanding;
        task.error = validate(req, s.options.max_read_size);
        if (task.error) {
            s.ready.push(&task);
            continue;
        }
        s.split(*index, queued);
    }
    if (queued) s.engine->submit({s.batch.data(), queued});
    return accepted;
}

std::optional<Completion> SlabReader::take(bool wait, std::optional<std::uint64_t> id) {
    auto& s = *impl_;
    if (!s.outstanding) return std::nullopt;
    auto* task = id ? s.ready.remove(*id) : s.ready.pop();
    if (!task && id && std::none_of(s.slabs.begin(), s.slabs.end(), [id](const auto& t) {
            return t.pending && t.request.id == *id;
        })) return std::nullopt;
    while (!task) {
        task = s.reap(wait);
        if (!task) return std::nullopt;
        if (id && task->request.id != *id) {
            s.ready.push(task);
            task = nullptr;
        }
    }
    task->pending = false;
    --s.outstanding;
    std::span<const std::byte> bytes;
    if (!task->error) bytes = {task->buffer + task->head, task->request.length};
    return Completion(s.pool, static_cast<std::size_t>(task - s.slabs.data()),
                      task->request, task->error, bytes);
}

std::optional<Completion> SlabReader::poll_completed() { return take(false, {}); }
std::optional<Completion> SlabReader::wait_one() { return take(true, {}); }
std::optional<Completion> SlabReader::wait_one(std::uint64_t id) { return take(true, id); }

void SlabReader::wait_all() {
    auto& s = *impl_;
    while (s.ready.size() < s.outstanding) s.ready.push(s.reap(true));
}

Backend SlabReader::backend() const noexcept { return impl_->engine->kind(); }
std::size_t SlabReader::alignment() const noexcept { return impl_->alignment; }
std::size_t SlabReader::available() const noexcept { return impl_->pool->available(); }
std::size_t SlabReader::outstanding() const noexcept { return impl_->outstanding; }
std::uint64_t SlabReader::mock_ticks() const noexcept { return impl_->engine->ticks(); }

} // namespace slab_io
